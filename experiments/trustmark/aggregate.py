from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any

from experiments.io import write_metrics
from experiments.prompts import FAMILIES
from experiments.protocol import RUN_IDS
from fiber.hashing import checksums, hash_file, hash_key

RUN_ID = RUN_IDS["trustmark"]


def parse(value: str) -> Any:
    if value == "True":
        return True
    if value == "False":
        return False
    try:
        return float(value)
    except ValueError:
        return value


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [{key: parse(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    finite_output_psnr = [row["output_psnr"] for row in rows if math.isfinite(row["output_psnr"])]
    return {
        "events": len(rows),
        "input_psnr_mean": statistics.fmean(row["input_psnr"] for row in rows),
        "input_psnr_median": statistics.median(row["input_psnr"] for row in rows),
        "input_psnr_min": min(row["input_psnr"] for row in rows),
        "clean_payload_exact_rate": statistics.fmean(row["clean_payload_exact"] for row in rows),
        "clean_bit_accuracy_mean": statistics.fmean(row["clean_bit_accuracy"] for row in rows),
        "edited_payload_detection_rate": statistics.fmean(
            row["edited_payload_present"] for row in rows
        ),
        "edited_payload_exact_rate": statistics.fmean(row["edited_payload_exact"] for row in rows),
        "edited_bit_accuracy_mean": statistics.fmean(row["edited_bit_accuracy"] for row in rows),
        "output_exact_count": sum(row["output_exact"] for row in rows),
        "output_exact_rate": statistics.fmean(row["output_exact"] for row in rows),
        "output_psnr_mean_nonexact": (
            statistics.fmean(finite_output_psnr) if finite_output_psnr else None
        ),
        "output_mae_mean": statistics.fmean(row["output_mae"] for row in rows),
        "output_mae_median": statistics.median(row["output_mae"] for row in rows),
        "output_max_abs_max": max(row["output_max_abs"] for row in rows),
        "control_reference_exact_rate": statistics.fmean(
            row["control_reference_exact"] for row in rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carriers", type=Path, required=True)
    parser.add_argument("--family-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    with (args.carriers / "CARRIER_RESULTS.csv").open(newline="", encoding="utf-8") as stream:
        carrier_by_event = {row["event_id"]: row for row in csv.DictReader(stream)}
    all_rows: list[dict[str, Any]] = []
    by_family: dict[str, Any] = {}
    for family in FAMILIES:
        rows = load_rows(args.family_root / family / "RESULTS.csv")
        for row in rows:
            carrier = carrier_by_event[row["event_id"]]
            row["clean_payload_exact"] = parse(carrier["clean_payload_exact"])
            row["clean_bit_accuracy"] = parse(carrier["clean_bit_accuracy"])
        by_family[family] = summarize(rows)
        all_rows.extend(rows)
    if len(all_rows) != 192:
        raise RuntimeError(f"expected 192 rows, found {len(all_rows)}")

    aggregate = summarize(all_rows)
    checks = {
        "event_count_192": len(all_rows) == 192,
        "balanced_families": all(by_family[family]["events"] == 64 for family in FAMILIES),
        "all_controls_match_frozen": (aggregate["control_reference_exact_rate"] == 1.0),
        "all_inputs_nonexact": all(not row["input_exact"] for row in all_rows),
    }
    result = {
        "project_id": RUN_ID,
        "by_family": by_family,
        "aggregate": aggregate,
        "checks": checks,
        **checksums(
            preregistration=args.preregistration, carrier_audit=args.carriers / "CARRIER_AUDIT.json"
        ),
        hash_key("family_results"): {
            family: hash_file(args.family_root / family / "RESULTS.csv") for family in FAMILIES
        },
        "status": (
            "TRUSTMARK_CAUSAL_EXTENSION_PASS"
            if all(checks.values())
            else "TRUSTMARK_CAUSAL_EXTENSION_INVALID"
        ),
    }
    report = args.output / "FINAL_RESULTS.json"
    write_metrics(report, result)
    print(result["status"], report)
    if not all(checks.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
