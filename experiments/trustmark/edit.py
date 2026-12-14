from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from experiments.editing import baseline_replay, load_events, mean_abs_error
from experiments.io import atomic_csv, write_metrics
from experiments.metrics import quality
from experiments.prompts import FAMILIES
from experiments.protocol import RUN_IDS
from experiments.trustmark.common import bit_accuracy
from fiber.hashing import checksums, hash_file, hash_key

RUN_ID = RUN_IDS["trustmark"]


def run_edits(
    events: list[dict[str, Any]],
    family: str,
    device: str,
    retrace_src: Path,
    editor_cache: Path,
    frozen_reference: Path,
    output: Path,
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(retrace_src))
    from retrace.editors import PINNED_EDITORS, make_editor

    editor = make_editor(family, 512, device, editor_cache)
    config = PINNED_EDITORS[family]
    rows: list[dict[str, Any]] = []
    try:
        for record in events:
            event_dir = output / record["event_id"]
            event_dir.mkdir(parents=True, exist_ok=False)
            with Image.open(record["control_path"]) as stream:
                control = stream.convert("RGB")
            with Image.open(record["trustmark_q_path"]) as stream:
                marked = stream.convert("RGB")
            control_input = np.asarray(control, dtype=np.uint8)
            marked_input = np.asarray(marked, dtype=np.uint8)
            replay, seed = baseline_replay(
                record["sample_id"],
                family,
                config.revision,
                record["instruction"],
                record["operation"],
            )
            started = time.perf_counter()
            control_output_image = editor.edit(control, replay).convert("RGB")
            control_seconds = time.perf_counter() - started
            reference_path = (
                frozen_reference / f"test_{family}" / record["event_id"] / "control_edited.png"
            )
            with Image.open(reference_path) as stream:
                reference = np.asarray(stream.convert("RGB"), dtype=np.uint8)
            control_output = np.asarray(control_output_image, dtype=np.uint8)
            if not np.array_equal(control_output, reference):
                raise RuntimeError(f"control runtime drift: {record['event_id']}")
            started = time.perf_counter()
            marked_output_image = editor.edit(marked, replay).convert("RGB")
            marked_seconds = time.perf_counter() - started
            marked_output = np.asarray(marked_output_image, dtype=np.uint8)
            control_path = event_dir / "control_edited.png"
            marked_path = event_dir / "trustmark_q_edited.png"
            control_output_image.save(control_path, format="PNG")
            marked_output_image.save(marked_path, format="PNG")
            control_hash = hash_file(control_path)
            reference_hash = hash_file(reference_path)
            if control_hash != reference_hash:
                raise RuntimeError(f"control PNG drift: {record['event_id']}")
            input_psnr, input_ssim, input_mae, input_max, input_exact = quality(
                control_input, marked_input
            )
            output_psnr, output_ssim, output_mae, output_max, output_exact = quality(
                control_output, marked_output
            )
            control_change = mean_abs_error(control_output, control_input)
            rows.append(
                {
                    "event_id": record["event_id"],
                    "family": family,
                    "rank": record["rank"],
                    "sample_id": record["sample_id"],
                    "source": record["source"],
                    "instruction": record["instruction"],
                    "operation": record["operation"],
                    "event_seed": seed,
                    "input_psnr": input_psnr,
                    "input_ssim": input_ssim,
                    "input_mae": input_mae,
                    "input_max_abs": input_max,
                    "input_exact": input_exact,
                    "output_psnr": output_psnr,
                    "output_ssim": output_ssim,
                    "output_mae": output_mae,
                    "output_max_abs": output_max,
                    "output_exact": output_exact,
                    "output_input_mae_amplification": (output_mae / input_mae),
                    "output_to_control_edit_ratio": (
                        output_mae / control_change if control_change > 0 else float("inf")
                    ),
                    "control_reference_exact": True,
                    "control_seconds": control_seconds,
                    "trustmark_seconds": marked_seconds,
                    hash_key("control_output"): control_hash,
                    hash_key("frozen_control"): reference_hash,
                    "trustmark_output_path": str(marked_path),
                    **checksums(trustmark_output=marked_path),
                    "payload": record["trustmark_payload"],
                    "edited_payload_present": "",
                    "edited_payload_exact": "",
                    "edited_bit_accuracy": "",
                }
            )
    finally:
        editor.close()
        del editor
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    return rows


def decode_outputs(rows: list[dict[str, Any]], trustmark_python: Path, device: str) -> None:
    sys.path.insert(0, str(trustmark_python))
    from trustmark import TrustMark

    model = TrustMark(
        verbose=True,
        model_type="Q",
        encoding_type=TrustMark.Encoding.BCH_5,
        device=device,
        loadRemover=False,
        loadBBoxDetector=False,
    )
    try:
        for row in rows:
            with Image.open(row["trustmark_output_path"]) as stream:
                decoded, present, _ = model.decode(stream.convert("RGB"), MODE="binary")
            row["edited_payload_present"] = bool(present)
            row["edited_payload_exact"] = bool(present) and str(decoded) == row["payload"]
            row["edited_bit_accuracy"] = bit_accuracy(row["payload"], decoded)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carriers", type=Path, required=True)
    parser.add_argument("--retrace-src", type=Path, required=True)
    parser.add_argument("--editor-cache", type=Path, required=True)
    parser.add_argument("--trustmark-python", type=Path, required=True)
    parser.add_argument("--frozen-reference", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    started = time.time()
    events = load_events(args.carriers, args.family, expected=64)
    rows = run_edits(
        events,
        args.family,
        args.device,
        args.retrace_src,
        args.editor_cache,
        args.frozen_reference,
        args.output,
    )
    decode_outputs(rows, args.trustmark_python, args.device)
    atomic_csv(args.output / "RESULTS.csv", rows)
    checks = {
        "event_count_64": len(rows) == 64,
        "all_controls_match_frozen": all(row["control_reference_exact"] for row in rows),
        "all_inputs_nonexact": all(not row["input_exact"] for row in rows),
    }
    audit = {
        "project_id": RUN_ID,
        "family": args.family,
        "event_count": len(rows),
        "editor_executions": 2 * len(rows),
        "runtime_seconds": time.time() - started,
        **checksums(preregistration=args.preregistration, results=args.output / "RESULTS.csv"),
        "checks": checks,
        "status": "FAMILY_PASS" if all(checks.values()) else "FAMILY_FAIL",
    }
    write_metrics(args.output / "RUN_AUDIT.json", audit)
    if not all(checks.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
