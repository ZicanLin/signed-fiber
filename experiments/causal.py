from __future__ import annotations

import argparse
import gc
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.controls import LOSSLESS, LOSSY, matched_nonfiber, roundtrip, verification_succeeds
from experiments.data import read_external, samples_at_rank
from experiments.editing import center_mask, load_replay, mean_abs_error, render
from experiments.io import atomic_csv, atomic_json
from experiments.prompts import FAMILIES
from experiments.protocol import RUN_IDS
from fiber.codec import decode_and_verify, encode
from fiber.hashing import HASH_NAME, checksums, hash_key, seed_from
from fiber.images import preprocess, psnr, resize
from fiber.signing import signed_payload, transaction_context

RUN_ID = RUN_IDS["causal_stress"]
SOURCE_RANK = {"DEVELOPMENT": 0, "TEST": 32}

PROFILES = ("LOW", "DEFAULT", "HIGH")

PROMPTS = {
    "instruct_pix2pix": (
        "Turn the central subject into polished blue ceramic.",
        "MATERIAL_OR_TEXTURE_CHANGE",
    ),
    "ledits_pp": ("dramatic warm sunset illumination", "RELIGHT_OR_RECOLOR"),
    "sdxl_inpaint": ("a realistic bright red bicycle", "REPLACE_OBJECT"),
}
PROFILE_OVERRIDES = {
    "instruct_pix2pix": {
        "LOW": {"steps": 10, "guidance_scale": 5.0, "image_guidance_scale": 1.0},
        "DEFAULT": {},
        "HIGH": {"steps": 30, "guidance_scale": 10.0, "image_guidance_scale": 2.0},
    },
    "ledits_pp": {
        "LOW": {"steps": 10, "guidance_scale": 3.0, "inversion_steps": 10},
        "DEFAULT": {},
        "HIGH": {"steps": 30, "guidance_scale": 7.5, "inversion_steps": 30},
    },
    "sdxl_inpaint": {
        "LOW": {"steps": 10, "guidance_scale": 5.0},
        "DEFAULT": {},
        "HIGH": {"steps": 30, "guidance_scale": 10.0},
    },
}


def profile_mask(profile: str) -> np.ndarray:
    if profile == "DEFAULT":
        return center_mask()
    mask = np.zeros((512, 512), dtype=np.uint8)
    if profile == "LOW":
        mask[160:352, 160:352] = 255
    elif profile == "HIGH":
        yy, xx = np.ogrid[:512, :512]
        mask[((yy - 256) ** 2 + (xx - 256) ** 2) <= 160**2] = 255
    else:
        raise KeyError(profile)
    return mask


def deterministic_seed(sample_id: str, family: str, profile: str) -> int:
    return seed_from(f"{RUN_ID}:seed:{sample_id}:{family}:{profile}")


def check_transports(sample, split, fiber, fiber_pre, context):
    for transport in (*LOSSLESS, *LOSSY):
        transported = roundtrip(fiber, transport)
        yield {
            "evaluation_split": split,
            "source": sample["source"],
            "sample_id": sample["sample_id"],
            "transport": transport,
            "lossless_expected": transport in LOSSLESS,
            "pixels_exact": np.array_equal(transported, fiber),
            "registered_preprocess_exact": np.array_equal(preprocess(transported), fiber_pre),
            "verification_succeeds": verification_succeeds(transported, context),
            **checksums(transported_pixel=transported),
        }


def compare_kernels(sample, split, control, fiber):
    for kernel in (
        Image.Resampling.NEAREST,
        Image.Resampling.BOX,
        Image.Resampling.BILINEAR,
        Image.Resampling.BICUBIC,
        Image.Resampling.LANCZOS,
    ):
        a = resize(control, kernel)
        b = resize(fiber, kernel)
        yield {
            "evaluation_split": split,
            "source": sample["source"],
            "sample_id": sample["sample_id"],
            "resampling": kernel.name,
            "paired_inputs_exact": np.array_equal(a, b),
            "paired_input_mae": mean_abs_error(a, b),
        }


def prepare_carriers(samples, split):
    states = []
    carrier_rows = []
    transport_rows = []
    preprocessor_rows = []
    for sample in samples:
        control = read_external(sample)
        control_pre = preprocess(control)
        context = transaction_context(sample["sample_id"])
        payload = signed_payload(control_pre, context)
        fiber, stats = encode(control, payload)
        decoded = decode_and_verify(fiber, context)
        nonfiber = matched_nonfiber(control, stats.modified_bits, sample["sample_id"])
        fiber_pre = preprocess(fiber)
        nonfiber_pre = preprocess(nonfiber)
        states.append(
            {
                "sample": sample,
                "control": control,
                "fiber": fiber,
                "nonfiber": nonfiber,
                "control_pre": control_pre,
                "fiber_pre": fiber_pre,
                "nonfiber_pre": nonfiber_pre,
            }
        )
        carrier_rows.append(
            {
                "evaluation_split": split,
                "source": sample["source"],
                "source_rank": sample["source_rank"],
                "sample_id": sample["sample_id"],
                hash_key("source"): sample[HASH_NAME],
                "fiber_psnr": psnr(control, fiber),
                "nonfiber_psnr": psnr(control, nonfiber),
                "fiber_modified_values": int(np.count_nonzero(fiber != control)),
                "nonfiber_modified_values": int(np.count_nonzero(nonfiber != control)),
                "fiber_registered_exact": np.array_equal(control_pre, fiber_pre),
                "nonfiber_registered_differs": not np.array_equal(control_pre, nonfiber_pre),
                "fiber_verifies": decoded == payload,
                "nonfiber_verification_rejected": not verification_succeeds(nonfiber, context),
                **checksums(fiber_pixel=fiber, nonfiber_pixel=nonfiber),
                **asdict(stats),
            }
        )
        transport_rows.extend(check_transports(sample, split, fiber, fiber_pre, context))
        preprocessor_rows.extend(compare_kernels(sample, split, control, fiber))
    return states, carrier_rows, transport_rows, preprocessor_rows


def run_editors(args, states):
    import torch

    editors, ReplayEvent, OperationCategory = load_replay(args.retrace_src)

    editor_rows = []
    for family in FAMILIES:
        editor = editors.make_editor(family, 512, args.device, args.editor_cache)
        base_config = editors.PINNED_EDITORS[family]
        try:
            for profile in PROFILES:
                editor.config = replace(base_config, **PROFILE_OVERRIDES[family][profile])
                instruction, operation = PROMPTS[family]
                for state in states:
                    sample = state["sample"]
                    seed = deterministic_seed(sample["sample_id"], family, profile)
                    replay = ReplayEvent(
                        event_id=(
                            f"{sample['sample_id']}:{family}:{profile}:{args.evaluation_split}"
                        ),
                        operation=OperationCategory(operation),
                        editor_family=family,
                        instruction=instruction,
                        seed=seed,
                        mask=profile_mask(profile),
                        model_revision=base_config.revision,
                        semantic_payload={"project_id": RUN_ID},
                    )
                    control_output = render(editor, state["control"], replay)
                    fiber_output = render(editor, state["fiber"], replay)
                    nonfiber_output = render(editor, state["nonfiber"], replay)
                    editor_rows.append(
                        {
                            "evaluation_split": args.evaluation_split,
                            "source": sample["source"],
                            "sample_id": sample["sample_id"],
                            "family": family,
                            "profile": profile,
                            "steps": editor.config.steps,
                            "guidance_scale": editor.config.guidance_scale,
                            "image_guidance_scale": editor.config.image_guidance_scale,
                            "inversion_steps": editor.config.inversion_steps,
                            "instruction": instruction,
                            "seed": seed,
                            "fiber_registered_input_exact": np.array_equal(
                                state["control_pre"], state["fiber_pre"]
                            ),
                            "nonfiber_registered_input_differs": not (
                                np.array_equal(state["control_pre"], state["nonfiber_pre"])
                            ),
                            "fiber_output_exact": np.array_equal(control_output, fiber_output),
                            "nonfiber_output_differs": not np.array_equal(
                                control_output, nonfiber_output
                            ),
                            "nonfiber_output_mae": mean_abs_error(control_output, nonfiber_output),
                            "control_edit_mae": mean_abs_error(
                                control_output, state["control_pre"]
                            ),
                            **checksums(
                                control_output=control_output,
                                fiber_output=fiber_output,
                                nonfiber_output=nonfiber_output,
                            ),
                        }
                    )
        finally:
            del editor
            gc.collect()
            torch.cuda.empty_cache()
    return editor_rows


def write_results(args, carrier_rows, transport_rows, preprocessor_rows, editor_rows):
    def divergence(rows):
        return float(np.mean([row["nonfiber_output_differs"] for row in rows]))

    overall = divergence(editor_rows)
    family_divergence = {
        family: divergence(row for row in editor_rows if row["family"] == family)
        for family in FAMILIES
    }
    transport_lossless = [row for row in transport_rows if row["lossless_expected"]]
    transport_lossy = [row for row in transport_rows if not row["lossless_expected"]]
    checks = {
        "expected_three_carriers": len(carrier_rows) == 3,
        "all_fiber_registered_exact": all(
            bool(row["fiber_registered_exact"]) for row in carrier_rows
        ),
        "all_fiber_verify": all(bool(row["fiber_verifies"]) for row in carrier_rows),
        "all_nonfiber_registered_different": all(
            bool(row["nonfiber_registered_differs"]) for row in carrier_rows
        ),
        "all_nonfiber_rejected": all(
            bool(row["nonfiber_verification_rejected"]) for row in carrier_rows
        ),
        "all_pixel_budgets_matched": all(
            int(row["fiber_modified_values"]) == int(row["nonfiber_modified_values"])
            for row in carrier_rows
        ),
        "expected_27_editor_events": len(editor_rows) == 27,
        "all_fiber_outputs_exact": all(bool(row["fiber_output_exact"]) for row in editor_rows),
        "overall_nonfiber_divergence_at_least_0_90": overall >= 0.90,
        "each_family_nonfiber_divergence_at_least_0_80": all(
            rate >= 0.80 for rate in family_divergence.values()
        ),
        "all_control_edits_nontrivial": all(
            float(row["control_edit_mae"]) >= 0.5 for row in editor_rows
        ),
        "all_lossless_transports_exact_and_verified": all(
            bool(row["pixels_exact"])
            and bool(row["registered_preprocess_exact"])
            and bool(row["verification_succeeds"])
            for row in transport_lossless
        ),
        "all_lossy_transports_changed_and_rejected": all(
            not bool(row["pixels_exact"]) and not bool(row["verification_succeeds"])
            for row in transport_lossy
        ),
    }
    status = (
        f"{args.evaluation_split}_CAUSAL_STRESS_PASS"
        if all(checks.values())
        else f"{args.evaluation_split}_CAUSAL_STRESS_FAIL"
    )
    atomic_csv(args.output / "CARRIER_RESULTS.csv", carrier_rows)
    atomic_csv(args.output / "TRANSPORT_RESULTS.csv", transport_rows)
    atomic_csv(args.output / "PREPROCESSOR_RESULTS.csv", preprocessor_rows)
    atomic_csv(args.output / "EDITOR_RESULTS.csv", editor_rows)
    result = {
        "project_id": RUN_ID,
        "evaluation_split": args.evaluation_split,
        "status": status,
        "checks": checks,
        "carrier_cases": len(carrier_rows),
        "editor_events": len(editor_rows),
        "editor_executions": len(editor_rows) * 3,
        "overall_nonfiber_divergence_rate": overall,
        "family_nonfiber_divergence_rate": family_divergence,
        "minimum_fiber_psnr": min(float(row["fiber_psnr"]) for row in carrier_rows),
        "minimum_control_edit_mae": min(float(row["control_edit_mae"]) for row in editor_rows),
        **checksums(
            carrier_results=args.output / "CARRIER_RESULTS.csv",
            transport_results=args.output / "TRANSPORT_RESULTS.csv",
            preprocessor_results=args.output / "PREPROCESSOR_RESULTS.csv",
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
    states, carrier_rows, transport_rows, preprocessor_rows = prepare_carriers(
        samples, args.evaluation_split
    )
    editor_rows = run_editors(args, states)
    write_results(args, carrier_rows, transport_rows, preprocessor_rows, editor_rows)


if __name__ == "__main__":
    main()
