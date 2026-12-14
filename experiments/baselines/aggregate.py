from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.io import read_json, write_metrics
from experiments.protocol import RUN_IDS
from fiber.hashing import checksums

RUN_ID = RUN_IDS["official_carrier"]
PIXEL_ARMS = ("VINE_R", "ROBUST_WIDE")


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    radius = z * np.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return float(center - radius), float(center + radius)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family-dir", type=Path, action="append", required=True)
    parser.add_argument("--carrier-gate", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    carrier_gate = read_json(args.carrier_gate)
    if carrier_gate["status"] != (f"{args.evaluation_split}_CARRIERS_PASS"):
        raise RuntimeError("carrier gate did not pass")
    frames = []
    family_audits = []
    for directory in args.family_dir:
        audit_path = directory / "RUN_AUDIT.json"
        scores_path = directory / "EDITOR_RESULTS.csv"
        audit = read_json(audit_path)
        if audit["status"] != "FAMILY_PASS":
            raise RuntimeError(f"family did not pass: {directory}")
        family_audits.append(audit)
        frames.append(pd.read_csv(scores_path))
    frame = pd.concat(frames, ignore_index=True).sort_values(["family", "rank", "arm"])
    scores_path = args.output / "EDITOR_RESULTS.csv"
    frame.to_csv(scores_path, index=False)

    by_carrier = {}
    for arm in PIXEL_ARMS:
        subset = frame[frame["arm"] == arm]
        divergence_count = int((~subset["output_exact"]).sum())
        divergence_interval = wilson_interval(divergence_count, len(subset))
        by_carrier[arm] = {
            "events": len(subset),
            "output_exact_rate": float(subset["output_exact"].mean()),
            "output_divergence_rate": float((~subset["output_exact"]).mean()),
            "output_divergence_wilson95_low": (divergence_interval[0]),
            "output_divergence_wilson95_high": (divergence_interval[1]),
            "median_input_psnr": float(np.median(subset["input_psnr"])),
            "median_output_psnr": float(np.median(subset["output_psnr"])),
            "median_input_mae": float(np.median(subset["input_mae"])),
            "median_output_mae": float(np.median(subset["output_mae"])),
            "median_mae_amplification": float(np.median(subset["output_input_mae_amplification"])),
            "mean_edited_bit_accuracy": float(subset["edited_bit_accuracy"].mean()),
        }
    per_family_exact = {
        f"{family}:{arm}": float(
            frame[(frame["family"] == family) & (frame["arm"] == arm)]["output_exact"].mean()
        )
        for family in sorted(frame["family"].unique())
        for arm in PIXEL_ARMS
    }
    per_prompt_exact = {
        f"{family}:prompt{int(prompt_id)}:{arm}": float(
            frame[
                (frame["family"] == family)
                & (frame["prompt_id"] == prompt_id)
                & (frame["arm"] == arm)
            ]["output_exact"].mean()
        )
        for family in sorted(frame["family"].unique())
        for prompt_id in sorted(frame[frame["family"] == family]["prompt_id"].unique())
        for arm in PIXEL_ARMS
    }
    expected_events = int(carrier_gate["event_count"])
    checks = {
        "three_families": len(family_audits) == 3,
        "expected_editor_executions": (len(frame) == expected_events * 4),
        "eight_prompts_per_family": all(
            frame[frame["family"] == family]["prompt_id"].nunique() == 8
            for family in frame["family"].unique()
        ),
        "all_controls_nontrivial": bool((frame["control_edit_mean_absolute_change"] >= 1.0).all()),
        "all_decode_null_inputs_exact": bool(
            frame[frame["arm"] == "DECODE_NULL"]["input_exact"].all()
        ),
        "all_decode_null_outputs_exact": bool(
            frame[frame["arm"] == "DECODE_NULL"]["output_exact"].all()
        ),
        "official_exact_rate_at_most_005": all(
            record["output_exact_rate"] <= 0.05 for record in by_carrier.values()
        ),
        "per_family_exact_rate_at_most_005": all(
            value <= 0.05 for value in per_family_exact.values()
        ),
        "per_prompt_exact_rate_at_most_0125": all(
            value <= 0.125 for value in per_prompt_exact.values()
        ),
        "official_median_amplification_at_least_one": all(
            record["median_mae_amplification"] >= 1.0 for record in by_carrier.values()
        ),
    }
    result = {
        "project_id": RUN_ID,
        "status": (
            f"{args.evaluation_split}_EDITOR_CAUSAL_PASS"
            if all(checks.values())
            else f"{args.evaluation_split}_EDITOR_CAUSAL_FAIL"
        ),
        "evaluation_split": args.evaluation_split,
        "checks": checks,
        "by_carrier": by_carrier,
        "per_family_output_exact_rate": per_family_exact,
        "per_prompt_output_exact_rate": per_prompt_exact,
        "family_audits": family_audits,
        **checksums(
            carrier_gate=args.carrier_gate,
            preregistration=args.preregistration,
            scores=scores_path,
            code=Path(__file__).resolve(),
        ),
    }
    report = args.output / "NUMERIC_RESULTS.json"
    write_metrics(report, result)
    print(result["status"], report)
    if result["status"].endswith("_FAIL"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
