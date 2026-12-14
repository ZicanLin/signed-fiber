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

from experiments.baselines.models import (
    load_robust_wide,
    load_vine_decoder,
    release_model,
    robust_decode,
    vine_decode,
)
from experiments.editing import baseline_replay, load_events, mean_abs_error
from experiments.io import atomic_csv, write_metrics
from experiments.metrics import quality
from experiments.prompts import FAMILIES, PROMPT_BANKS
from experiments.protocol import RUN_IDS
from fiber.hashing import checksums

RUN_ID = RUN_IDS["official_carrier"]
ARMS = {
    "CONTROL": "control_path",
    "DECODE_NULL": "decode_null_path",
    "VINE_R": "vine_r_path",
    "ROBUST_WIDE": "robust_wide_path",
}


def run_edits(
    events: list[dict[str, Any]],
    family: str,
    device: str,
    retrace_src: Path,
    editor_cache: Path,
    output: Path,
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(retrace_src))
    from retrace.editors import PINNED_EDITORS, make_editor

    editor = make_editor(family, 512, device, editor_cache)
    config = PINNED_EDITORS[family]
    default_instruction, default_operation = PROMPT_BANKS[family][0]
    rows: list[dict[str, Any]] = []
    try:
        for record in events:
            event_dir = output / record["event_id"]
            event_dir.mkdir(parents=True, exist_ok=False)
            images = {}
            for arm, path_key in ARMS.items():
                with Image.open(record[path_key]) as image:
                    images[arm] = image.convert("RGB")
            arrays = {arm: np.asarray(image, dtype=np.uint8) for arm, image in images.items()}
            if not np.array_equal(arrays["CONTROL"], arrays["DECODE_NULL"]):
                raise RuntimeError("decode-null input is not exact")
            instruction = record.get("instruction", default_instruction)
            operation = record.get("operation", default_operation)
            replay, seed = baseline_replay(
                record["sample_id"],
                family,
                config.revision,
                instruction,
                operation,
            )
            edited = {}
            timings = {}
            for arm in ARMS:
                started = time.perf_counter()
                result = editor.edit(images[arm], replay).convert("RGB")
                timings[arm] = time.perf_counter() - started
                path = event_dir / f"{arm.lower()}_edited.png"
                result.save(path, format="PNG")
                edited[arm] = {"path": path, "array": np.asarray(result, dtype=np.uint8)}
            control_output = edited["CONTROL"]["array"]
            control_input = arrays["CONTROL"]
            control_edit_mae = mean_abs_error(control_output, control_input)
            for arm in ARMS:
                psnr, ssim, mae, maximum, exact = quality(control_output, edited[arm]["array"])
                input_psnr, input_ssim, input_mae, _, input_exact = quality(
                    control_input, arrays[arm]
                )
                rows.append(
                    {
                        "event_id": record["event_id"],
                        "family": family,
                        "rank": record["rank"],
                        "sample_id": record["sample_id"],
                        "source": record["source"],
                        "prompt_id": record.get("prompt_id", 0),
                        "instruction": instruction,
                        "operation": operation,
                        "arm": arm,
                        "event_seed": seed,
                        "input_psnr": input_psnr,
                        "input_ssim": input_ssim,
                        "input_mae": input_mae,
                        "input_exact": input_exact,
                        "output_psnr": psnr,
                        "output_ssim": ssim,
                        "output_mae": mae,
                        "output_max_abs": maximum,
                        "output_exact": exact,
                        "output_input_mae_amplification": (
                            mae / input_mae
                            if input_mae > 0
                            else (0.0 if mae == 0 else float("inf"))
                        ),
                        "output_to_control_edit_ratio": (
                            mae / control_edit_mae if control_edit_mae > 0 else float("inf")
                        ),
                        "control_edit_mean_absolute_change": control_edit_mae,
                        "editor_seconds": timings[arm],
                        **checksums(input=Path(record[ARMS[arm]])),
                        "output_path": str(edited[arm]["path"]),
                        **checksums(output=edited[arm]["path"]),
                        "edited_bit_accuracy": "",
                    }
                )
            for image in images.values():
                image.close()
    finally:
        editor.close()
        del editor
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    return rows


def decode_edited(
    rows: list[dict[str, Any]],
    events: list[dict[str, Any]],
    vine_repository: Path,
    vine_decoder: Path,
    robust_repository: Path,
    robust_checkpoint: Path,
    device: torch.device,
) -> None:
    by_event = {record["event_id"]: record for record in events}
    vine_model = load_vine_decoder(vine_repository, vine_decoder, device)
    try:
        for row in rows:
            if row["arm"] != "VINE_R":
                continue
            event = by_event[row["event_id"]]
            message = torch.tensor(event["vine_message_bits"], dtype=torch.float32).unsqueeze(0)
            with Image.open(row["output_path"]) as stream:
                accuracy, _ = vine_decode(vine_model, stream.convert("RGB"), message, device)
            row["edited_bit_accuracy"] = accuracy
    finally:
        release_model(vine_model)
    del vine_model
    gc.collect()
    torch.cuda.empty_cache()

    robust_model = load_robust_wide(robust_repository, robust_checkpoint, device)
    try:
        for row in rows:
            if row["arm"] != "ROBUST_WIDE":
                continue
            event = by_event[row["event_id"]]
            message = torch.tensor(event["robust_message_bits"], dtype=torch.float32).unsqueeze(0)
            with Image.open(row["output_path"]) as stream:
                accuracy, _ = robust_decode(robust_model, stream.convert("RGB"), message, device)
            row["edited_bit_accuracy"] = accuracy
    finally:
        release_model(robust_model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carriers", type=Path, required=True)
    parser.add_argument("--retrace-src", type=Path, required=True)
    parser.add_argument("--editor-cache", type=Path, required=True)
    parser.add_argument("--vine-repository", type=Path, required=True)
    parser.add_argument("--vine-decoder", type=Path, required=True)
    parser.add_argument("--robust-repository", type=Path, required=True)
    parser.add_argument("--robust-checkpoint", type=Path, required=True)
    parser.add_argument("--acquisition-manifest", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    events = load_events(args.carriers, args.family)
    started = time.time()
    rows = run_edits(
        events, args.family, args.device, args.retrace_src, args.editor_cache, args.output
    )
    decode_edited(
        rows,
        events,
        args.vine_repository,
        args.vine_decoder,
        args.robust_repository,
        args.robust_checkpoint,
        torch.device(args.device),
    )
    scores_path = args.output / "EDITOR_RESULTS.csv"
    atomic_csv(scores_path, rows)
    checks = {
        "expected_editor_executions": (len(rows) == len(events) * len(ARMS)),
        "two_control_edits_nontrivial": all(
            row["control_edit_mean_absolute_change"] >= 1.0 for row in rows
        ),
        "decode_null_inputs_exact": all(
            row["input_exact"] for row in rows if row["arm"] == "DECODE_NULL"
        ),
        "decode_null_outputs_exact": all(
            row["output_exact"] for row in rows if row["arm"] == "DECODE_NULL"
        ),
        "official_carrier_outputs_nonexact": all(
            not row["output_exact"] for row in rows if row["arm"] in ("VINE_R", "ROBUST_WIDE")
        ),
    }
    result = {
        "project_id": RUN_ID,
        "status": ("FAMILY_PASS" if all(checks.values()) else "FAMILY_FAIL"),
        "evaluation_split": args.evaluation_split,
        "family": args.family,
        "checks": checks,
        "editor_executions": len(rows),
        "runtime_seconds": time.time() - started,
        **checksums(
            scores=scores_path,
            acquisition_manifest=args.acquisition_manifest,
            preregistration=args.preregistration,
            code=Path(__file__).resolve(),
            adapter_code=Path(__file__).with_name("models.py"),
        ),
    }
    report = args.output / "RUN_AUDIT.json"
    write_metrics(report, result)
    print(result["status"], report)
    if result["status"] == "FAMILY_FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
