from __future__ import annotations

import argparse
import copy
import gc
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio

from experiments.data import ranked_population, read_control
from experiments.editing import center_mask, load_replay, mean_abs_error, render
from experiments.io import atomic_csv, atomic_json
from experiments.prompts import FAMILIES, PROMPT_BANKS
from experiments.protocol import RUN_IDS
from fiber.hashing import HASH_NAME, checksums, hash_bytes, hash_file, hash_key, seed_from
from fiber.history import decode_and_verify, encode, signed_payload
from fiber.images import preprocess, presentation_image
from fiber.signing import content_root

RUN_ID = RUN_IDS["history"]
BODY_KEYS = (
    "version",
    "step",
    "family",
    "model_revision",
    "prompt_id",
    "instruction",
    "operation",
    "seed",
    "input_content_root",
    "output_content_root",
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )


def genesis_root(sample_id: str, initial_content_root: str) -> bytes:
    return hash_bytes(
        b"causally-inert-history-genesis-v1"
        + sample_id.encode("utf-8")
        + bytes.fromhex(initial_content_root)
    )


def advance_history(parent: bytes, body: dict[str, Any]) -> bytes:
    return hash_bytes(
        b"causally-inert-history-step-v1" + parent + hash_bytes(canonical_bytes(body))
    )


def deterministic_seed(sample_id: str, family: str, step: int) -> int:
    return seed_from(f"{RUN_ID}:{sample_id}:{step}:{family}")


def compile_carrier(task: tuple[np.ndarray, str]) -> tuple[np.ndarray, dict[str, Any]]:
    control, history_hex = task
    history = bytes.fromhex(history_hex)
    preprocessed = preprocess(control)
    payload = signed_payload(preprocessed, history)
    carrier, stats = encode(control, payload)
    decoded, _ = decode_and_verify(carrier, history)
    if decoded != payload:
        raise RuntimeError("certificate round trip mismatch")
    if not np.array_equal(preprocessed, preprocess(carrier)):
        raise RuntimeError("registered preprocessor mismatch")
    return carrier, {
        "carrier_psnr": float(peak_signal_noise_ratio(control, carrier, data_range=255)),
        "minimum_repetitions": stats.minimum_repetitions,
    }


def compile_states(states: list[dict[str, Any]], workers: int) -> None:
    tasks = [(state["control_high"], state["history_root"]) for state in states]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        values = list(executor.map(compile_carrier, tasks))
    for state, (carrier, stats) in zip(states, values, strict=True):
        state["carrier_high"] = carrier
        state["minimum_carrier_psnr"] = min(
            state.get("minimum_carrier_psnr", float("inf")), stats["carrier_psnr"]
        )
        state["minimum_repetitions"] = min(
            state.get("minimum_repetitions", 10**9), stats["minimum_repetitions"]
        )


def verify_ledger(ledger: dict[str, Any]) -> bytes:
    sample_id = ledger["sample_id"]
    initial_content_root = ledger["genesis"]["content_root"]
    current = genesis_root(sample_id, initial_content_root)
    if current.hex() != ledger["genesis"]["history_root"]:
        raise ValueError("invalid genesis root")
    for action in ledger["actions"]:
        if action["parent_history_root"] != current.hex():
            raise ValueError("parent history root mismatch")
        body = action["body"]
        if set(body) != set(BODY_KEYS):
            raise ValueError("action body schema mismatch")
        current = advance_history(current, body)
        if action["history_root"] != current.hex():
            raise ValueError("history step root mismatch")
    return current


def endpoint_accepts(carrier: np.ndarray, ledger: dict[str, Any]) -> bool:
    try:
        history = verify_ledger(ledger)
        decode_and_verify(carrier, history)
    except (ValueError, RuntimeError):
        return False
    return True


def negative_tests(state: dict[str, Any]) -> dict[str, bool]:
    ledger = state["ledger"]
    carrier = state["carrier_high"]

    dropped = copy.deepcopy(ledger)
    dropped["actions"] = dropped["actions"][:-1]

    modified_instruction = copy.deepcopy(ledger)
    modified_instruction["actions"][0]["body"]["instruction"] += " altered"

    modified_output = copy.deepcopy(ledger)
    modified_output["actions"][-1]["body"]["output_content_root"] = "00" * 32

    values = {
        "deleted_step_rejected": not endpoint_accepts(carrier, dropped),
        "modified_instruction_rejected": not endpoint_accepts(carrier, modified_instruction),
        "modified_output_root_rejected": not endpoint_accepts(carrier, modified_output),
    }
    if len(ledger["actions"]) >= 2:
        reordered = copy.deepcopy(ledger)
        reordered["actions"][0], reordered["actions"][1] = (
            reordered["actions"][1],
            reordered["actions"][0],
        )
        values["reordered_steps_rejected"] = not endpoint_accepts(carrier, reordered)
    else:
        values["reordered_steps_rejected"] = True

    semantic = preprocess(carrier).copy()
    value = int(semantic[256, 256, 0])
    semantic[256, 256, 0] = 0 if value > 127 else 255
    semantic_replacement = presentation_image(semantic)
    values["semantic_endpoint_replacement_rejected"] = not endpoint_accepts(
        semantic_replacement, ledger
    )
    return values


def initial_states(args):
    population = ranked_population(args.population, "causally-inert-history-chain")
    states: list[dict[str, Any]] = []
    for rank in range(args.rank_start, args.rank_stop):
        sample = population[rank]
        control = presentation_image(read_control(sample))
        initial_pre = preprocess(control)
        initial_content_root = content_root(initial_pre).hex()
        history = genesis_root(sample["sample_id"], initial_content_root)
        states.append(
            {
                "rank": rank,
                "sample_id": sample["sample_id"],
                "source": sample["source"],
                hash_key("source"): sample[HASH_NAME],
                "chain_length": 1 + rank % 3,
                "control_high": control,
                "history_root": history.hex(),
                "ledger": {
                    "version": 1,
                    "sample_id": sample["sample_id"],
                    "genesis": {
                        "content_root": initial_content_root,
                        "history_root": history.hex(),
                    },
                    "actions": [],
                },
            }
        )
    compile_states(states, args.workers)

    return states


def run_history(args, states):
    import torch

    editors, ReplayEvent, OperationCategory = load_replay(args.retrace_src, disable_tf32=False)

    step_rows: list[dict[str, Any]] = []
    for step, family in enumerate(FAMILIES, start=1):
        active = [state for state in states if state["chain_length"] >= step]
        editor = editors.make_editor(family, 512, args.device, args.editor_cache)
        config = editors.PINNED_EDITORS[family]
        try:
            for state in active:
                control_pre = preprocess(state["control_high"])
                carrier_pre = preprocess(state["carrier_high"])
                preprocess_exact = bool(np.array_equal(control_pre, carrier_pre))
                if not preprocess_exact:
                    raise RuntimeError("registered preprocessor mismatch")
                prompt_id = (state["rank"] + step - 1) % 8
                instruction, operation = PROMPT_BANKS[family][prompt_id]
                seed = deterministic_seed(state["sample_id"], family, step)
                mask = center_mask()
                replay = ReplayEvent(
                    event_id=(f"{state['sample_id']}:{step}:{family}"),
                    operation=OperationCategory(operation),
                    editor_family=family,
                    instruction=instruction,
                    seed=seed,
                    mask=mask,
                    model_revision=config.revision,
                    semantic_payload={"project_id": RUN_ID},
                )
                control_output = render(editor, state["control_high"], replay)
                carrier_output = render(editor, state["carrier_high"], replay)
                outputs_exact = bool(np.array_equal(control_output, carrier_output))
                control_edit_mae = mean_abs_error(control_output, control_pre)
                input_root = content_root(control_pre).hex()
                output_root = content_root(control_output).hex()
                body = {
                    "version": 1,
                    "step": step,
                    "family": family,
                    "model_revision": config.revision,
                    "prompt_id": prompt_id,
                    "instruction": instruction,
                    "operation": operation,
                    "seed": seed,
                    "input_content_root": input_root,
                    "output_content_root": output_root,
                }
                parent = bytes.fromhex(state["history_root"])
                history = advance_history(parent, body)
                state["ledger"]["actions"].append(
                    {
                        "parent_history_root": parent.hex(),
                        "body": body,
                        "history_root": history.hex(),
                    }
                )
                state["history_root"] = history.hex()
                state["control_high"] = presentation_image(control_output)
                step_rows.append(
                    {
                        "evaluation_split": args.evaluation_split,
                        "rank": state["rank"],
                        "sample_id": state["sample_id"],
                        "chain_length": state["chain_length"],
                        "step": step,
                        "family": family,
                        "prompt_id": prompt_id,
                        "seed": seed,
                        "registered_preprocess_exact": preprocess_exact,
                        "paired_outputs_exact": outputs_exact,
                        "control_edit_mae": control_edit_mae,
                        "input_content_root": input_root,
                        "output_content_root": output_root,
                        "history_root": history.hex(),
                    }
                )
        finally:
            del editor
            gc.collect()
            torch.cuda.empty_cache()
        compile_states(active, args.workers)

    return step_rows


def save_chains(states, output, split):
    chain_rows: list[dict[str, Any]] = []
    for state in states:
        chain_dir = output / f"rank{state['rank']:04d}"
        chain_dir.mkdir(parents=True, exist_ok=False)
        final_path = chain_dir / "final_certificate.png"
        Image.fromarray(state["carrier_high"]).save(
            final_path, format="PNG", optimize=True, compress_level=9
        )
        with Image.open(final_path) as stream:
            canonical = np.asarray(stream.convert("RGB"), dtype=np.uint8)
        canonical_pixels_exact = bool(np.array_equal(canonical, state["carrier_high"]))
        history = verify_ledger(state["ledger"])
        decode_and_verify(canonical, history)
        state["ledger"]["final"] = {
            "history_root": history.hex(),
            "content_root": content_root(preprocess(canonical)).hex(),
        }
        ledger_path = chain_dir / "LEDGER.json"
        atomic_json(ledger_path, state["ledger"])
        negatives = negative_tests(state)
        row = {
            "evaluation_split": split,
            "rank": state["rank"],
            "sample_id": state["sample_id"],
            "source": state["source"],
            hash_key("source"): state[hash_key("source")],
            "chain_length": state["chain_length"],
            "minimum_carrier_psnr": state["minimum_carrier_psnr"],
            "minimum_repetitions": state["minimum_repetitions"],
            "canonical_pixels_exact": canonical_pixels_exact,
            "genuine_ledger_verified": endpoint_accepts(canonical, state["ledger"]),
            **checksums(endpoint_pixel=canonical, endpoint_png=final_path, ledger=ledger_path),
            **negatives,
        }
        chain_rows.append(row)

    return chain_rows


def write_results(args, step_rows, chain_rows):
    step_rows.sort(key=lambda row: (row["rank"], row["step"]))
    chain_rows.sort(key=lambda row: row["rank"])
    step_path = args.output / "STEP_RESULTS.csv"
    chain_path = args.output / "CHAIN_RESULTS.csv"
    atomic_csv(step_path, step_rows)
    atomic_csv(chain_path, chain_rows)

    length_counts = {
        str(length): sum(row["chain_length"] == length for row in chain_rows)
        for length in (1, 2, 3)
    }
    checks = {
        "expected_chains": len(chain_rows) == 6,
        "balanced_lengths": length_counts == {"1": 2, "2": 2, "3": 2},
        "expected_editor_executions": len(step_rows) * 2 == 24,
        "all_preprocess_exact": all(row["registered_preprocess_exact"] for row in step_rows),
        "all_outputs_exact": all(row["paired_outputs_exact"] for row in step_rows),
        "all_controls_nontrivial": min(row["control_edit_mae"] for row in step_rows) >= 1.0,
        "minimum_psnr_at_least_65": min(row["minimum_carrier_psnr"] for row in chain_rows) >= 65.0,
        "all_canonical_pixels_exact": all(row["canonical_pixels_exact"] for row in chain_rows),
        "all_genuine_ledgers_verified": all(row["genuine_ledger_verified"] for row in chain_rows),
        "all_negative_tests_rejected": all(
            row[key]
            for row in chain_rows
            for key in (
                "deleted_step_rejected",
                "reordered_steps_rejected",
                "modified_instruction_rejected",
                "modified_output_root_rejected",
                "semantic_endpoint_replacement_rejected",
            )
        ),
    }
    step_hash = hash_file(step_path)
    chain_hash = hash_file(chain_path)
    combined_scores = hash_bytes(bytes.fromhex(step_hash + chain_hash)).hex()
    result = {
        "project_id": RUN_ID,
        "evaluation_split": args.evaluation_split,
        "status": (
            f"{args.evaluation_split}_CHAIN_RUN_PASS"
            if all(checks.values())
            else f"{args.evaluation_split}_CHAIN_RUN_FAIL"
        ),
        "checks": checks,
        "chains": len(chain_rows),
        "length_counts": length_counts,
        "editor_executions": len(step_rows) * 2,
        "minimum_control_edit_mae": min(row["control_edit_mae"] for row in step_rows),
        "minimum_carrier_psnr": min(row["minimum_carrier_psnr"] for row in chain_rows),
        "minimum_repetitions": min(row["minimum_repetitions"] for row in chain_rows),
        hash_key("scores"): combined_scores,
        hash_key("step_scores"): step_hash,
        hash_key("chain_scores"): chain_hash,
        **checksums(code=Path(__file__).resolve()),
    }
    report = args.output / "RUN_AUDIT.json"
    atomic_json(report, result)
    print(result["status"], report)
    if result["status"].endswith("_FAIL"):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--retrace-src", type=Path, required=True)
    parser.add_argument("--editor-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--rank-start", type=int, required=True)
    parser.add_argument("--rank-stop", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    states = initial_states(args)
    step_rows = run_history(args, states)
    chain_rows = save_chains(states, args.output, args.evaluation_split)
    write_results(args, step_rows, chain_rows)


if __name__ == "__main__":
    main()
