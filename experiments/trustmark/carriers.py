from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from experiments.io import atomic_csv, read_json, write_metrics
from experiments.metrics import quality
from experiments.prompts import FAMILIES
from experiments.protocol import RUN_IDS
from experiments.trustmark.common import (
    PAYLOAD_BITS,
    TRUSTMARK_COMMIT,
    TRUSTMARK_ECC,
    TRUSTMARK_MODEL,
    TRUSTMARK_STRENGTH,
    bit_accuracy,
    payload_for,
)
from fiber.hashing import checksums, hash_bytes, hash_file, hash_key

RUN_ID = RUN_IDS["trustmark"]
MODEL_NAMES = ("trustmark_Q.yaml", "decoder_Q.ckpt", "encoder_Q.ckpt")


def md5_file(path: Path) -> str:
    # The upstream checkpoint list uses MD5.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def load_events(source: Path) -> list[tuple[Path, dict[str, Any]]]:
    values = []
    for path in sorted((source / "events").glob("*/EVENT.json")):
        record = read_json(path)
        if record["family"] in FAMILIES:
            values.append((path, record))
    counts = {
        family: sum(record["family"] == family for _, record in values) for family in FAMILIES
    }
    if counts != dict.fromkeys(FAMILIES, 64):
        raise RuntimeError(f"unexpected frozen event counts: {counts}")
    return values


def instantiate(trustmark_python: Path, device: str) -> tuple[Any, dict[str, str]]:
    sys.path.insert(0, str(trustmark_python))
    from trustmark import TrustMark
    from trustmark.trustmark import MODEL_CHECKSUMS

    model_dir = trustmark_python / "trustmark" / "models"
    hashes: dict[str, str] = {}
    for name in MODEL_NAMES:
        path = model_dir / name
        if md5_file(path) != MODEL_CHECKSUMS[name]:
            raise RuntimeError(f"official TrustMark MD5 mismatch: {name}")
        hashes[name] = hash_file(path)

    model = TrustMark(
        verbose=True,
        model_type=TRUSTMARK_MODEL,
        encoding_type=TrustMark.Encoding.BCH_5,
        device=device,
        loadRemover=False,
        loadBBoxDetector=False,
    )
    if int(model.schemaCapacity()) != PAYLOAD_BITS:
        raise RuntimeError(f"unexpected TrustMark capacity: {model.schemaCapacity()}")
    return model, hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-events", type=Path, required=True)
    parser.add_argument("--trustmark-python", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    repository = args.trustmark_python.parent
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != TRUSTMARK_COMMIT:
        raise RuntimeError(f"unexpected TrustMark commit: {commit}")

    events = load_events(args.source_events)
    model, model_hashes = instantiate(args.trustmark_python, args.device)
    started = time.time()
    rows: list[dict[str, Any]] = []
    event_hashes: list[str] = []
    try:
        for source_json, record in events:
            control_path = Path(record["control_path"])
            if not control_path.is_file():
                raise RuntimeError(f"missing control: {control_path}")
            with Image.open(control_path) as stream:
                control = stream.convert("RGB")
            payload = payload_for(record["event_id"])
            marked = model.encode(
                control, payload, MODE="binary", WM_STRENGTH=TRUSTMARK_STRENGTH
            ).convert("RGB")
            repeated = model.encode(
                control, payload, MODE="binary", WM_STRENGTH=TRUSTMARK_STRENGTH
            ).convert("RGB")
            marked_array = np.asarray(marked, dtype=np.uint8)
            repeated_array = np.asarray(repeated, dtype=np.uint8)
            if not np.array_equal(marked_array, repeated_array):
                raise RuntimeError(f"nondeterministic TrustMark encode: {record['event_id']}")
            decoded, present, _ = model.decode(marked, MODE="binary")
            clean_accuracy = bit_accuracy(payload, decoded)
            control_array = np.asarray(control, dtype=np.uint8)
            psnr, ssim, mae, maximum, exact = quality(control_array, marked_array)
            event_dir = args.output / "events" / record["event_id"]
            event_dir.mkdir(parents=True, exist_ok=False)
            marked_path = event_dir / "trustmark_q.png"
            marked.save(marked_path, format="PNG", optimize=True, compress_level=9)
            extended = dict(record)
            extended.update(
                {
                    "trustmark_q_path": str(marked_path),
                    "trustmark_payload": payload,
                    "trustmark_model": TRUSTMARK_MODEL,
                    "trustmark_ecc": TRUSTMARK_ECC,
                    "trustmark_strength": TRUSTMARK_STRENGTH,
                }
            )
            event_path = event_dir / "EVENT.json"
            write_metrics(event_path, extended)
            event_hashes.append(f"{record['event_id']}:{hash_file(source_json)}")
            rows.append(
                {
                    "event_id": record["event_id"],
                    "family": record["family"],
                    "rank": record["rank"],
                    "sample_id": record["sample_id"],
                    "source": record["source"],
                    "input_psnr": psnr,
                    "input_ssim": ssim,
                    "input_mae": mae,
                    "input_max_abs": maximum,
                    "input_exact": exact,
                    "clean_payload_present": bool(present),
                    "clean_payload_exact": bool(present) and str(decoded) == payload,
                    "clean_bit_accuracy": clean_accuracy,
                    "encode_repeat_exact": True,
                    **checksums(carrier=marked_path),
                }
            )
    finally:
        del model

    atomic_csv(args.output / "CARRIER_RESULTS.csv", rows)
    source_manifest_sha = hash_bytes("\n".join(event_hashes).encode("utf-8")).hex()
    checks = {
        "event_count_192": len(rows) == 192,
        "balanced_64_per_family": all(
            sum(row["family"] == family for row in rows) == 64 for family in FAMILIES
        ),
        "all_encodes_repeat_exact": all(row["encode_repeat_exact"] for row in rows),
        "all_inputs_nonexact": all(not row["input_exact"] for row in rows),
    }
    write_metrics(
        args.output / "CARRIER_AUDIT.json",
        {
            "project_id": RUN_ID,
            "trustmark_commit": commit,
            "trustmark_model": TRUSTMARK_MODEL,
            "trustmark_ecc": TRUSTMARK_ECC,
            "trustmark_strength": TRUSTMARK_STRENGTH,
            "payload_bits": PAYLOAD_BITS,
            hash_key("model"): model_hashes,
            **checksums(preregistration=args.preregistration),
            hash_key("source_manifest"): source_manifest_sha,
            "runtime_seconds": time.time() - started,
            "checks": checks,
            "status": ("CARRIERS_PASS" if all(checks.values()) else "CARRIERS_FAIL"),
        },
    )
    if not all(checks.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
