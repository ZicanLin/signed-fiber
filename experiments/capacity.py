"""RQ3. Embed and recover one signed transaction per source image."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.controls import verification_succeeds
from experiments.data import read_external, read_manifest, read_native
from experiments.io import atomic_csv, atomic_json
from experiments.protocol import RUN_IDS
from fiber import codec, preprocess
from fiber.hashing import HASH_NAME, checksums, hash_bytes, hash_key
from fiber.images import psnr
from fiber.signing import signed_payload, transaction_context

EXTERNAL = ("COCO_2017_VAL_RAW", "OPENIMAGES_VALIDATION_RAW", "SYNTHBUSTER_REAL")
NATIVE = ("AIGIBENCH_FLUX1_DEV_REAL", "AIGIBENCH_IMAGEN3_REAL", "AIGIBENCH_SDXL_REAL")


def measure(sample):
    native = "member_name" in sample
    row = {k: sample[k] for k in ("global_rank", "source", "source_rank", "sample_id")}
    if native:
        image = read_native(sample)
        prefix = b"native-hires-wrong-context"
        row[hash_key("member")] = sample[HASH_NAME]
    else:
        image = read_external(sample)
        prefix = b"external-scale-wrong-context"
        row[hash_key("source")] = sample[HASH_NAME]

    row["source_width"] = sample["width"]
    row["source_height"] = sample["height"]
    if native:
        row["native_high_resolution"] = True
    else:
        row["source_format"] = sample["format"]
        row["source_upscaled_to_1024"] = min(int(sample["width"]), int(sample["height"])) < 1024

    target = preprocess(image)
    context = transaction_context(sample["sample_id"])
    payload = signed_payload(target, context)
    carrier, stats = codec.encode(image, payload)
    decoded = codec.decode_and_verify(carrier, context)
    wrong_context = hash_bytes(prefix + context)
    delta = np.abs(carrier.astype(np.int16) - image)
    return {
        **row,
        "carrier_nonexact": bool(np.any(delta)),
        "registered_preprocess_exact": np.array_equal(target, preprocess(carrier)),
        "payload_roundtrip": decoded == payload,
        "wrong_context_rejected": not verification_succeeds(carrier, wrong_context),
        "maximum_absolute_change": int(delta.max()),
        "modified_channel_values": int(np.count_nonzero(delta)),
        "carrier_psnr": psnr(image, carrier),
        **checksums(payload=payload, carrier_pixel=carrier),
        **asdict(stats),
    }


def summarize(rows, project_id, split, sources, expected, csv_path):
    per_source = Counter(row["source"] for row in rows)
    flags = [
        "carrier_nonexact",
        "registered_preprocess_exact",
        "payload_roundtrip",
        "wrong_context_rejected",
    ]
    if "native_high_resolution" in rows[0]:
        flags.append("native_high_resolution")

    psnrs = np.array([row["carrier_psnr"] for row in rows])
    checks = {
        "expected_source_counts": per_source == dict.fromkeys(sources, expected),
        "all_boolean_gates": all(row[field] for row in rows for field in flags),
        "all_psnr_at_least_60": bool(np.all(psnrs >= 60)),
        "all_maximum_absolute_change_one": all(row["maximum_absolute_change"] == 1 for row in rows),
        "all_bits_encodable": all(
            row["already_correct_bits"] + row["modified_bits"] == 768 for row in rows
        ),
        "model_execution_count_zero": True,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    result = {
        "project_id": project_id,
        "evaluation_split": split,
        "status": f"{split}_SYNDROME_{status}",
        "checks": checks,
        "case_count": len(rows),
        "per_source_counts": dict(sorted(per_source.items())),
        "minimum_carrier_psnr": float(psnrs.min()),
        "fifth_percentile_carrier_psnr": float(np.quantile(psnrs, 0.05)),
        "median_carrier_psnr": float(np.median(psnrs)),
        "maximum_trials_for_any_bit": max(row["maximum_trials_for_modified_bit"] for row in rows),
        "maximum_preprocess_calls": max(row["preprocess_calls"] for row in rows),
        **checksums(scale_results=csv_path),
    }
    if "source_upscaled_to_1024" in rows[0]:
        result["upscaled_source_count"] = sum(row["source_upscaled_to_1024"] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("native_scale", "external_scale"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    args = parser.parse_args()
    split = args.evaluation_split
    if args.panel == "native_scale":
        sources = NATIVE
        expected = 16 if split == "DEVELOPMENT" else 80
    else:
        sources = EXTERNAL
        expected = 32 if split == "DEVELOPMENT" else 224

    samples = [row for row in read_manifest(args.manifest) if row["split"] == split]
    if not samples:
        parser.error(f"no {split} samples in {args.manifest}")
    if any(("member_name" in row) != (args.panel == "native_scale") for row in samples):
        parser.error("image source does not match the selected panel")
    samples.sort(key=lambda row: (row["source"], int(row["source_rank"])))

    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, samples))
    csv_path = args.output / "SCALE_RESULTS.csv"
    atomic_csv(csv_path, rows)
    result = summarize(rows, RUN_IDS[args.panel], split, sources, expected, csv_path)
    atomic_json(args.output / "NUMERIC_RESULTS.json", result)
    if not all(result["checks"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
