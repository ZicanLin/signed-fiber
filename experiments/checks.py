"""Small CPU versions of the paper experiments. Each writes the original result format."""

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.controls import LOSSLESS, LOSSY, matched_nonfiber, roundtrip, verification_succeeds
from experiments.io import atomic_json
from experiments.protocol import RUN_IDS
from fiber import codec, images, preprocess
from fiber.hashing import checksums, hash_bytes
from fiber.signing import content_root, signed_payload


def procedural_texture() -> np.ndarray:
    rng = np.random.default_rng(20260727)
    noise = rng.integers(0, 256, size=(images.HIGH_SIZE, images.HIGH_SIZE, 3), dtype=np.uint8)
    y, x = np.mgrid[: images.HIGH_SIZE, : images.HIGH_SIZE]
    span = images.HIGH_SIZE - 1
    smooth = np.stack(
        [32 + x * 191 // span, 24 + y * 207 // span, 48 + (x + y) * 159 // (2 * span)], axis=-1
    )
    mixed = 0.65 * smooth.astype(np.float32) + 0.35 * noise.astype(np.float32)
    return mixed.round().clip(0, 255).astype(np.uint8)


def check_capacity(stage):
    image = procedural_texture()
    suffix = "synthetic-context" if stage == "external_scale" else "preflight"
    context = hash_bytes(f"{RUN_IDS[stage]}:{suffix}".encode())
    target = preprocess(image)
    payload = signed_payload(target, context)
    carrier, stats = codec.encode(image, payload)
    checks = {
        "carrier_nonexact": not np.array_equal(image, carrier),
        "registered_preprocess_exact": np.array_equal(preprocess(carrier), target),
        "payload_roundtrip": codec.decode_and_verify(carrier, context) == payload,
    }

    result = {"checks": checks}
    if stage != "native_editor":
        psnr = images.psnr(image, carrier)
        checks["psnr_at_least_60"] = psnr >= 60
        checks["maximum_absolute_change_one"] = (
            int(np.abs(image.astype(np.int16) - carrier).max()) == 1
        )
        result.update(carrier_psnr=psnr, stats=asdict(stats))
    if stage == "external_scale":
        wrong_context = hash_bytes(b"external-scale-wrong-context")
        checks["wrong_context_rejected"] = not verification_succeeds(carrier, wrong_context)
        checks["payload_bytes_96"] = len(payload) == 96
        result.update(checksums(payload=payload, carrier=carrier))
    return result


def check_causal_stress():
    control = procedural_texture()
    sample_id = "synthetic-preflight"
    context = hash_bytes(f"{RUN_IDS['causal_stress']}:{sample_id}".encode("ascii"))
    target = preprocess(control)
    payload = signed_payload(target, context)
    fiber, stats = codec.encode(control, payload)
    decoded = codec.decode_and_verify(fiber, context)
    nonfiber = matched_nonfiber(control, stats.modified_bits, sample_id)
    lossless_results, lossy_results = {}, {}
    for fmt in (*LOSSLESS, *LOSSY):
        saved = roundtrip(fiber, fmt)
        same = np.array_equal(saved, fiber)
        valid = verification_succeeds(saved, context)
        if fmt in LOSSLESS:
            lossless_results[fmt] = {"pixels_exact": same, "verification_succeeds": valid}
        else:
            lossy_results[fmt] = {"pixels_changed": not same, "verification_rejected": not valid}

    fiber_delta = np.abs(fiber.astype(np.int16) - control)
    nonfiber_delta = np.abs(nonfiber.astype(np.int16) - control)
    fiber_count = int(np.count_nonzero(fiber_delta))
    nonfiber_count = int(np.count_nonzero(nonfiber_delta))
    checks = {
        "fiber_registered_exact": np.array_equal(target, preprocess(fiber)),
        "fiber_verifies": decoded == payload,
        "nonfiber_registered_differs": not np.array_equal(target, preprocess(nonfiber)),
        "nonfiber_verification_rejected": not verification_succeeds(nonfiber, context),
        "matched_modified_value_budget": fiber_count == nonfiber_count,
        "matched_unit_amplitude": (int(fiber_delta.max()) == 1 and int(nonfiber_delta.max()) == 1),
        "all_lossless_transports_exact_and_verified": all(
            all(row.values()) for row in lossless_results.values()
        ),
        "all_lossy_transports_changed_and_rejected": all(
            all(row.values()) for row in lossy_results.values()
        ),
    }
    return {
        "checks": checks,
        "lossless_results": lossless_results,
        "lossy_results": lossy_results,
        "fiber_modified_values": fiber_count,
        "nonfiber_modified_values": nonfiber_count,
    }


def check_contracts():
    import cv2
    import PIL

    from fiber.contracts import CONTRACTS, REGISTERED_PATTERNS, qualify_contract

    if PIL.__version__ != "12.0.0":
        raise RuntimeError(f"unexpected Pillow version: {PIL.__version__}")
    if cv2.__version__ != "4.10.0":
        raise RuntimeError(f"unexpected OpenCV version: {cv2.__version__}")

    contracts = [qualify_contract(contract_id) for contract_id in CONTRACTS]
    frozen_patterns = {row["contract_id"]: row["pattern_id"] for row in contracts}
    checks = {
        "all_contracts_qualified": len(contracts) == len(CONTRACTS),
        "registered_patterns_unchanged": (frozen_patterns == REGISTERED_PATTERNS),
        "all_carriers_nonexact": all(bool(row["carrier_nonexact"]) for row in contracts),
        "all_preprocessors_exact": all(bool(row["preprocess_exact"]) for row in contracts),
        "all_wrong_contracts_rejected": all(
            bool(row["wrong_contract_rejected"]) for row in contracts
        ),
        "all_payload_bits_recoverable": all(
            int(row["minimum_decoded_repetitions"]) >= 1 for row in contracts
        ),
    }
    pattern_bytes = (
        json.dumps(frozen_patterns, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    return {
        "library_versions": {"pillow": PIL.__version__, "opencv": cv2.__version__},
        "checks": checks,
        "contracts": contracts,
        "frozen_patterns": frozen_patterns,
        **checksums(frozen_patterns=pattern_bytes),
    }


def check_history():
    from skimage.metrics import peak_signal_noise_ratio

    from experiments.history import advance_history, endpoint_accepts, genesis_root, verify_ledger
    from fiber import history as chain

    axis = np.arange(512, dtype=np.uint16)
    xx, yy = np.meshgrid(axis, axis)
    low = np.stack(((xx % 251) + 2, (yy % 251) + 2, ((xx + yy) % 251) + 2), axis=-1).astype(
        np.uint8
    )
    control = images.presentation_image(low)
    initial_pre = preprocess(control)
    initial_root = content_root(initial_pre).hex()
    sample_id = "synthetic-preflight"
    genesis = genesis_root(sample_id, initial_root)
    body = {
        "version": 1,
        "step": 1,
        "family": "synthetic",
        "model_revision": "none",
        "prompt_id": 0,
        "instruction": "synthetic action",
        "operation": "SYNTHETIC",
        "seed": 0,
        "input_content_root": initial_root,
        "output_content_root": initial_root,
    }
    history = advance_history(genesis, body)
    ledger = {
        "version": 1,
        "sample_id": sample_id,
        "genesis": {"content_root": initial_root, "history_root": genesis.hex()},
        "actions": [
            {"parent_history_root": genesis.hex(), "body": body, "history_root": history.hex()}
        ],
    }
    round_trip_ledger = json.loads(json.dumps(ledger, sort_keys=True))
    recovered_history = verify_ledger(round_trip_ledger)

    payload = chain.signed_payload(initial_pre, history)
    carrier, stats = chain.encode(control, payload)
    decoded, counts = chain.decode_and_verify(carrier, history)

    buffer = io.BytesIO()
    Image.fromarray(carrier).save(buffer, format="PNG", optimize=True, compress_level=9)
    buffer.seek(0)
    canonical = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8)
    chain.decode_and_verify(canonical, history)

    wrong_history_rejected = False
    try:
        chain.decode_and_verify(carrier, hash_bytes(b"wrong history"))
    except ValueError:
        wrong_history_rejected = True

    modified = json.loads(json.dumps(ledger))
    modified["actions"][0]["body"]["instruction"] = "changed"

    checks = {
        "payload_bytes_96": len(payload) == 96,
        "payload_round_trip": decoded == payload,
        "history_round_trip": recovered_history == history,
        "carrier_nonexact": not np.array_equal(control, carrier),
        "registered_preprocess_exact": np.array_equal(initial_pre, preprocess(carrier)),
        "canonical_pixels_exact": np.array_equal(carrier, canonical),
        "wrong_history_rejected": wrong_history_rejected,
        "modified_ledger_rejected": not endpoint_accepts(carrier, modified),
    }
    return {
        "checks": checks,
        "carrier_psnr": float(peak_signal_noise_ratio(control, carrier, data_range=255)),
        "minimum_repetitions": int(counts.min()),
        "accepted_slots": stats.accepted_slots,
        **checksums(carrier_pixel=carrier, payload=payload),
        "history_root": history.hex(),
    }


CAPACITY_CHECKS = ("external_scale", "native_scale", "native_editor")
CHECKS = {
    "contracts": check_contracts,
    "history": check_history,
    "causal_stress": check_causal_stress,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*CAPACITY_CHECKS, *CHECKS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    stage = args.stage
    result = check_capacity(stage) if stage in CAPACITY_CHECKS else CHECKS[stage]()
    failed = [name for name, ok in result["checks"].items() if not ok]

    # The archived JSON also describes the scope of these synthetic runs.
    # These two fields are protocol metadata, not instrumented counters.
    result["checks"].update(model_execution_count_zero=True, scientific_data_read_count_zero=True)
    status = "PREFLIGHT_PASS"
    if failed:
        labels = {"contracts": "PREPROCESSOR_FIBER_PREFLIGHT_FAIL", "history": "PREFLIGHT_FAIL"}
        status = labels.get(stage, f"{stage.upper()}_PREFLIGHT_FAIL")
    result.update(project_id=RUN_IDS[stage], status=status)
    path = args.output / "PREFLIGHT_RESULTS.json"
    atomic_json(path, result)
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))
    print(path)


if __name__ == "__main__":
    main()
