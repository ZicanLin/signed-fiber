from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from experiments.data import ranked_population, read_control
from experiments.io import atomic_csv, atomic_json, read_json
from experiments.protocol import RUN_IDS
from fiber.contracts import CONTRACTS, decode_and_verify, encode, signed_payload
from fiber.hashing import HASH_NAME, checksums, hash_key
from fiber.images import presentation_image, psnr

RUN_ID = RUN_IDS["contracts"]
SPLIT_RANKS = {"DEVELOPMENT": [40, 41, 42, 43], "TEST": [180, 181, 182, 183]}


def evaluate_contracts(args):
    frozen = read_json(args.frozen_contracts)
    patterns = frozen["frozen_patterns"]
    if set(patterns) != set(CONTRACTS):
        raise RuntimeError("frozen contract set mismatch")
    population = ranked_population(args.population, f"{RUN_ID}:population-rank")
    contract_ids = list(CONTRACTS)
    rows: list[dict[str, Any]] = []

    for rank in SPLIT_RANKS[args.evaluation_split]:
        sample = population[rank]
        control = presentation_image(read_control(sample))
        for contract_index, contract_id in enumerate(contract_ids):
            preprocess = CONTRACTS[contract_id]
            pattern_id = patterns[contract_id]
            target = preprocess(control)
            payload = signed_payload(contract_id, target)
            carrier, stats = encode(control, payload, contract_id, pattern_id)
            decoded, counts = decode_and_verify(carrier, contract_id, pattern_id)
            wrong_contract = contract_ids[(contract_index + 1) % len(contract_ids)]
            wrong_contract_rejected = False
            try:
                decode_and_verify(carrier, wrong_contract, pattern_id)
            except ValueError:
                wrong_contract_rejected = True

            case_dir = args.output / f"rank{rank:04d}" / contract_id.lower()
            case_dir.mkdir(parents=True, exist_ok=False)
            carrier_path = case_dir / "certificate.png"
            Image.fromarray(carrier).save(
                carrier_path, format="PNG", optimize=True, compress_level=9
            )
            with Image.open(carrier_path) as stream:
                canonical = np.asarray(stream.convert("RGB"), dtype=np.uint8)
            decode_and_verify(canonical, contract_id, pattern_id)
            row = {
                "evaluation_split": args.evaluation_split,
                "rank": rank,
                "sample_id": sample["sample_id"],
                "source": sample["source"],
                hash_key("source"): sample[HASH_NAME],
                "contract_id": contract_id,
                "pattern_id": pattern_id,
                "carrier_nonexact": not bool(np.array_equal(control, carrier)),
                "preprocess_exact": bool(np.array_equal(target, preprocess(carrier))),
                "payload_roundtrip": decoded == payload,
                "wrong_contract_rejected": wrong_contract_rejected,
                "png_pixels_exact": bool(np.array_equal(canonical, carrier)),
                "carrier_psnr": psnr(control, carrier),
                "accepted_slots": stats.accepted_slots,
                "attempted_slots": stats.attempted_slots,
                "minimum_repetitions": stats.minimum_repetitions,
                "mean_repetitions": stats.mean_repetitions,
                "decoded_minimum_repetitions": int(counts.min()),
                "compile_mode": stats.compile_mode,
                "preprocess_calls": stats.preprocess_calls,
                **checksums(carrier_pixel=carrier, carrier_png=carrier_path, payload=payload),
            }
            rows.append(row)

    return rows


def write_results(args, rows):
    boolean_fields = [
        "carrier_nonexact",
        "preprocess_exact",
        "payload_roundtrip",
        "wrong_contract_rejected",
        "png_pixels_exact",
    ]
    checks = {
        "expected_case_count": len(rows) == 36,
        "all_boolean_gates": all(all(bool(row[field]) for field in boolean_fields) for row in rows),
        "all_psnr_at_least_55": all(float(row["carrier_psnr"]) >= 55.0 for row in rows),
        "all_bits_recoverable": all(
            int(row["minimum_repetitions"]) >= 1 and int(row["decoded_minimum_repetitions"]) >= 1
            for row in rows
        ),
        "all_contracts_covered": ({row["contract_id"] for row in rows} == set(CONTRACTS)),
    }
    status = (
        f"{args.evaluation_split}_FIBER_PASS"
        if all(checks.values())
        else f"{args.evaluation_split}_FIBER_FAIL"
    )
    result = {
        "project_id": RUN_ID,
        "evaluation_split": args.evaluation_split,
        "status": status,
        "cases": len(rows),
        "images": len(SPLIT_RANKS[args.evaluation_split]),
        "contracts": len(CONTRACTS),
        "checks": checks,
        "minimum_carrier_psnr": min(float(row["carrier_psnr"]) for row in rows),
        "minimum_repetitions": min(int(row["minimum_repetitions"]) for row in rows),
        "minimum_decoded_repetitions": min(int(row["decoded_minimum_repetitions"]) for row in rows),
        "maximum_preprocess_calls": max(int(row["preprocess_calls"]) for row in rows),
        "compile_modes": sorted({str(row["compile_mode"]) for row in rows}),
        **checksums(frozen_contracts=args.frozen_contracts),
    }
    atomic_csv(args.output / "CASE_RESULTS.csv", rows)
    result.update(checksums(case_results=args.output / "CASE_RESULTS.csv"))
    atomic_json(args.output / "NUMERIC_RESULTS.json", result)
    if not all(checks.values()):
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--frozen-contracts", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=sorted(SPLIT_RANKS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    rows = evaluate_contracts(args)
    write_results(args, rows)


if __name__ == "__main__":
    main()
