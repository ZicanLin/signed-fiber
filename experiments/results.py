"""Compare independent runs and combine the two splits in the paper's result format."""

from pathlib import Path

from experiments.io import atomic_json, read_json
from experiments.protocol import RUN_IDS
from fiber.hashing import checksums, hash_key

# The stored labels are also read by downstream experiments.
OUTCOMES = {
    "external_scale": ("SYNDROME_FIBER_EXTERNAL_SCALE_CONFIRMED", "EXTERNAL_SCALE_TEST_FAIL"),
    "native_scale": ("SYNDROME_FIBER_NATIVE_HIRES_CONFIRMED", "NATIVE_HIRES_TEST_FAIL"),
    "native_editor": ("SYNDROME_FIBER_NATIVE_EDITOR_CONFIRMED", "NATIVE_EDITOR_TEST_FAIL"),
    "causal_stress": ("SYNDROME_FIBER_CAUSAL_STRESS_CONFIRMED", "CAUSAL_STRESS_TEST_FAIL"),
    "contracts": ("PREPROCESSOR_FIBER_GENERALITY_CONFIRMED", "PREPROCESSOR_FIBER_TEST_FAIL"),
    "history": (
        "CAUSALLY_INERT_HISTORY_CHAIN_CONFIRMED",
        "CAUSALLY_INERT_HISTORY_CHAIN_NOT_CONFIRMED",
    ),
    "official_carrier": (
        "DECODER_FIBER_EDITOR_SCALE_CONFIRMED",
        "DECODER_FIBER_EDITOR_SCALE_NOT_CONFIRMED",
    ),
}


def split_status(stage, split, passed=True):
    label = {
        "contracts": "GENERALITY",
        "history": "CHAIN",
        "official_carrier": "EDITOR_CAUSAL",
    }.get(stage, "INDEPENDENT")
    return f"{split}_{label}_{'PASS' if passed else 'FAIL'}"


def compare_histories(first, second, split):
    # Worker paths differ, so compare the recorded step and chain scores.
    a = read_json(first / "RUN_AUDIT.json")
    b = read_json(second / "RUN_AUDIT.json")
    expected = f"{split}_CHAIN_RUN_PASS"
    checks = {
        "first_process_passed": a["status"] == expected,
        "second_process_passed": b["status"] == expected,
        "scores_exact": a[hash_key("scores")] == b[hash_key("scores")],
        "step_scores_exact": a[hash_key("step_scores")] == b[hash_key("step_scores")],
        "chain_scores_exact": a[hash_key("chain_scores")] == b[hash_key("chain_scores")],
        "all_checks_exact": a["checks"] == b["checks"],
    }
    return {
        "project_id": RUN_IDS["history"],
        "evaluation_split": split,
        "status": split_status("history", split, all(checks.values())),
        "checks": checks,
        "chains": a["chains"],
        "length_counts": a["length_counts"],
        "editor_executions_per_process": a["editor_executions"],
        "minimum_control_edit_mae": a["minimum_control_edit_mae"],
        "minimum_carrier_psnr": a["minimum_carrier_psnr"],
        "minimum_repetitions": a["minimum_repetitions"],
        hash_key("scores"): a[hash_key("scores")],
        **checksums(
            first_audit=first / "RUN_AUDIT.json",
            second_audit=second / "RUN_AUDIT.json",
            code=Path(__file__),
        ),
    }


def compare_tables(stage, first, second, split):
    if stage in ("external_scale", "native_scale"):
        label = "SYNDROME"
        files = {
            "numeric_results_exact": "NUMERIC_RESULTS.json",
            "scale_rows_exact": "SCALE_RESULTS.csv",
        }
    elif stage == "contracts":
        label = "FIBER"
        files = {
            "numeric_results_exact": "NUMERIC_RESULTS.json",
            "case_results_exact": "CASE_RESULTS.csv",
        }
    else:
        label = stage.upper()
        names = ["NUMERIC_RESULTS.json", "CARRIER_RESULTS.csv", "EDITOR_RESULTS.csv"]
        if stage == "causal_stress":
            names.extend(["TRANSPORT_RESULTS.csv", "PREPROCESSOR_RESULTS.csv"])
        files = {f"{name}_exact": name for name in names}

    result = read_json(first / "NUMERIC_RESULTS.json")
    checks = {"first_process_passed": result["status"] == f"{split}_{label}_PASS"}
    for field, name in files.items():
        checks[field] = (first / name).read_bytes() == (second / name).read_bytes()
    result.update(
        status=split_status(stage, split, all(checks.values())),
        cross_process_checks=checks,
        **checksums(
            first_numeric=first / "NUMERIC_RESULTS.json",
            second_numeric=second / "NUMERIC_RESULTS.json",
        ),
    )
    if stage == "contracts":
        result.update(
            project_id=RUN_IDS[stage],
            **checksums(
                first_cases=first / "CASE_RESULTS.csv", second_cases=second / "CASE_RESULTS.csv"
            ),
        )
    return result


def compare_runs(stage, split, first, second, output):
    if stage == "history":
        result = compare_histories(first, second, split)
    else:
        result = compare_tables(stage, first, second, split)
    output.mkdir()
    atomic_json(output / "NUMERIC_RESULTS.json", result)
    if result["status"] != split_status(stage, split):
        raise SystemExit(f"Independent runs disagree. See {output / 'NUMERIC_RESULTS.json'}")


def combine_splits(stage, root, preregistration, manifest=None):
    development = root / "development_aggregate/NUMERIC_RESULTS.json"
    test = root / "test_aggregate/NUMERIC_RESULTS.json"
    dev, held_out = read_json(development), read_json(test)
    passed = dev["status"] == split_status(stage, "DEVELOPMENT") and held_out[
        "status"
    ] == split_status(stage, "TEST")
    success, failure = OUTCOMES[stage]
    result = {
        "project_id": RUN_IDS[stage],
        "status": success if passed else failure,
        "development": dev,
        "test": held_out,
        **checksums(development=development, test=test, preregistration=preregistration),
    }
    if stage in ("external_scale", "native_scale"):
        count = (
            "total_unique_images"
            if stage == "external_scale"
            else "total_native_high_resolution_images"
        )
        result[count] = dev["case_count"] + held_out["case_count"]
        result.update(checksums(manifest=manifest))
    if stage in ("history", "official_carrier"):
        result.update(checksums(code=Path(__file__)))

    output = root / "final"
    output.mkdir()
    atomic_json(output / "FINAL_RESULTS.json", result, allow_nan=stage != "official_carrier")
    if not passed:
        raise SystemExit(f"See {output / 'FINAL_RESULTS.json'}")
