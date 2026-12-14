from __future__ import annotations

import argparse
import gc
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.data import read_native, samples_at_rank
from experiments.editing import center_mask, load_replay, mean_abs_error, render
from experiments.io import atomic_csv, atomic_json
from experiments.prompts import FAMILIES
from experiments.protocol import RUN_IDS
from fiber.codec import decode_and_verify, encode
from fiber.hashing import checksums, seed_from
from fiber.images import preprocess, psnr
from fiber.signing import signed_payload, transaction_context

RUN_ID = RUN_IDS["native_editor"]
SOURCE_RANK = {"DEVELOPMENT": 0, "TEST": 16}

PROMPTS = {
    "instruct_pix2pix": (
        "Give the central subject a polished blue ceramic texture.",
        "MATERIAL_OR_TEXTURE_CHANGE",
    ),
    "ledits_pp": ("dramatic warm sunset illumination", "RELIGHT_OR_RECOLOR"),
    "sdxl_inpaint": ("a realistic bright red bicycle", "REPLACE_OBJECT"),
}


def deterministic_seed(sample_id: str, family: str) -> int:
    return seed_from(f"{RUN_ID}:seed:{sample_id}:{family}")


def prepare_carriers(samples, split):
    states = []
    carrier_rows = []
    for sample in samples:
        control = read_native(sample)
        control_pre = preprocess(control)
        context = transaction_context(sample["sample_id"])
        payload = signed_payload(control_pre, context)
        fiber, stats = encode(control, payload)
        decoded = decode_and_verify(fiber, context)
        fiber_pre = preprocess(fiber)
        states.append(
            {
                "sample": sample,
                "control": control,
                "fiber": fiber,
                "control_pre": control_pre,
                "fiber_pre": fiber_pre,
            }
        )
        carrier_rows.append(
            {
                "evaluation_split": split,
                "source": sample["source"],
                "source_rank": sample["source_rank"],
                "sample_id": sample["sample_id"],
                "source_width": sample["width"],
                "source_height": sample["height"],
                "native_high_resolution": (
                    int(sample["width"]) >= 1024 and int(sample["height"]) >= 1024
                ),
                "carrier_psnr": psnr(control, fiber),
                "carrier_nonexact": not np.array_equal(control, fiber),
                "registered_preprocess_exact": np.array_equal(control_pre, fiber_pre),
                "payload_roundtrip": decoded == payload,
                **checksums(carrier_pixel=fiber),
                **asdict(stats),
            }
        )
    return states, carrier_rows


def run_editors(args, states):
    import torch

    editors, ReplayEvent, OperationCategory = load_replay(args.retrace_src)

    editor_rows = []
    mask = center_mask()
    for family in FAMILIES:
        editor = editors.make_editor(family, 512, args.device, args.editor_cache)
        config = editors.PINNED_EDITORS[family]
        try:
            instruction, operation = PROMPTS[family]
            for state in states:
                sample = state["sample"]
                seed = deterministic_seed(sample["sample_id"], family)
                replay = ReplayEvent(
                    event_id=f"{sample['sample_id']}:{family}:{args.evaluation_split}",
                    operation=OperationCategory(operation),
                    editor_family=family,
                    instruction=instruction,
                    seed=seed,
                    mask=mask,
                    model_revision=config.revision,
                    semantic_payload={"project_id": RUN_ID},
                )
                control_output = render(editor, state["control"], replay)
                fiber_output = render(editor, state["fiber"], replay)
                editor_rows.append(
                    {
                        "evaluation_split": args.evaluation_split,
                        "source": sample["source"],
                        "sample_id": sample["sample_id"],
                        "family": family,
                        "model_revision": config.revision,
                        "instruction": instruction,
                        "seed": seed,
                        "registered_inputs_exact": np.array_equal(
                            state["control_pre"], state["fiber_pre"]
                        ),
                        "paired_outputs_exact": np.array_equal(control_output, fiber_output),
                        "control_edit_mae": mean_abs_error(control_output, state["control_pre"]),
                        **checksums(control_output=control_output, fiber_output=fiber_output),
                    }
                )
        finally:
            del editor
            gc.collect()
            torch.cuda.empty_cache()
    return editor_rows


def write_results(args, carrier_rows, editor_rows):
    checks = {
        "expected_three_native_carriers": len(carrier_rows) == 3,
        "all_native_high_resolution": all(
            bool(row["native_high_resolution"]) for row in carrier_rows
        ),
        "all_carriers_nonexact": all(bool(row["carrier_nonexact"]) for row in carrier_rows),
        "all_carrier_psnr_at_least_75": all(
            float(row["carrier_psnr"]) >= 75.0 for row in carrier_rows
        ),
        "all_registered_inputs_exact": all(
            bool(row["registered_preprocess_exact"]) for row in carrier_rows
        )
        and all(bool(row["registered_inputs_exact"]) for row in editor_rows),
        "all_payloads_roundtrip": all(bool(row["payload_roundtrip"]) for row in carrier_rows),
        "expected_nine_editor_events": len(editor_rows) == 9,
        "all_paired_outputs_exact": all(bool(row["paired_outputs_exact"]) for row in editor_rows),
        "all_control_edits_nontrivial": all(
            float(row["control_edit_mae"]) >= 0.5 for row in editor_rows
        ),
    }
    status = (
        f"{args.evaluation_split}_NATIVE_EDITOR_PASS"
        if all(checks.values())
        else f"{args.evaluation_split}_NATIVE_EDITOR_FAIL"
    )
    atomic_csv(args.output / "CARRIER_RESULTS.csv", carrier_rows)
    atomic_csv(args.output / "EDITOR_RESULTS.csv", editor_rows)
    result = {
        "project_id": RUN_ID,
        "evaluation_split": args.evaluation_split,
        "status": status,
        "checks": checks,
        "carrier_cases": len(carrier_rows),
        "editor_events": len(editor_rows),
        "editor_executions": len(editor_rows) * 2,
        "minimum_carrier_psnr": min(float(row["carrier_psnr"]) for row in carrier_rows),
        "minimum_control_edit_mae": min(float(row["control_edit_mae"]) for row in editor_rows),
        **checksums(
            carrier_results=args.output / "CARRIER_RESULTS.csv",
            editor_results=args.output / "EDITOR_RESULTS.csv",
        ),
    }
    atomic_json(args.output / "NUMERIC_RESULTS.json", result)
    if not all(checks.values()):
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--retrace-src", type=Path, required=True)
    parser.add_argument("--editor-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    samples = samples_at_rank(args.manifest, SOURCE_RANK[args.evaluation_split])
    states, carrier_rows = prepare_carriers(samples, args.evaluation_split)
    editor_rows = run_editors(args, states)
    write_results(args, carrier_rows, editor_rows)


if __name__ == "__main__":
    main()
