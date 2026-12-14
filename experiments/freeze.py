"""Record the source, input hashes and two independent CPU checks before a run."""

import argparse
import tempfile
from pathlib import Path

from experiments.capacity import EXTERNAL
from experiments.io import atomic_json, read_json
from experiments.protocol import RUN_IDS
from experiments.results import OUTCOMES
from fiber.hashing import HASH_NAME, checksums, hash_file


def fingerprint(path):
    return {"path": str(path), HASH_NAME: hash_file(path)}


def compare_checks(root, stage):
    first = root / "preflight_first/PREFLIGHT_RESULTS.json"
    second = root / "preflight_second/PREFLIGHT_RESULTS.json"
    result = read_json(first)
    if result["project_id"] != RUN_IDS[stage] or result["status"] != "PREFLIGHT_PASS":
        raise ValueError(f"missing successful {stage} check in {first}")
    if first.read_bytes() != second.read_bytes():
        raise ValueError("the two CPU checks produced different results")
    return {
        "status": result["status"],
        "independent_process_results_exact": True,
        **checksums(results=first),
        "model_execution_count": 0,
        "scientific_data_read_count": 0,
    }


def population(stage, root, codec):
    execution = {"independent_processes": 2, "workers_per_process": 12}
    if stage == "native_scale":
        summary = read_json(root / "NATIVE_HIRES_POPULATION_SUMMARY.json")
        if summary["total_images"] != 288 or not summary["all_width_height_at_least_1024"]:
            raise ValueError("expected 288 native images at least 1024 pixels on each side")
        if summary["prior_panel_exact_hash_overlap_count"]:
            raise ValueError("the native panel overlaps an earlier one")
        dependency = {"codec": fingerprint(codec)}
    else:
        summary = read_json(root / "EXTERNAL_POPULATION_SUMMARY.json")
        if summary["total_images"] != 768 or summary["old_240_population_exact_hash_overlap_count"]:
            raise ValueError("expected 768 images disjoint from the original population")
        execution.update(PYTHONHASHSEED="0", TMPDIR=tempfile.gettempdir())
        dependency = {"frozen_dependency": fingerprint(codec)}
    return {**dependency, "population": summary, "execution": execution}


def editor_inputs(stage, codec, manifest, final):
    native = stage == "native_editor"
    upstream = "native_scale" if native else "external_scale"
    status = read_json(final)["status"]
    if status != OUTCOMES[upstream][0]:
        raise ValueError(f"the {upstream} run did not pass")
    split = {"development_source_rank": 0, "test_source_rank": 16 if native else 32}
    if native:
        deps = {
            **checksums(codec=codec, native_manifest=manifest, native_final=final),
            "native_status": status,
        }
    else:
        split["sources"] = list(EXTERNAL)
        deps = {
            "codec": fingerprint(codec),
            "external_manifest": fingerprint(manifest),
            "external_scale_final": {**fingerprint(final), "status": status},
        }
    return {
        "dependencies": deps,
        "split": split,
        "gpu_assignment": {"first_process": 0, "second_process": 1},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("native_scale", "external_scale", "native_editor", "causal_stress")
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--codec", type=Path, default=Path("fiber/codec.py"))
    parser.add_argument("--manifest", type=Path, help="upstream panel manifest for editor runs")
    parser.add_argument("--final", type=Path, help="upstream FINAL_RESULTS.json for editor runs")
    args = parser.parse_args()
    check = compare_checks(args.root, args.stage)
    if args.stage in ("native_editor", "causal_stress"):
        if not args.manifest or not args.final:
            parser.error("editor runs need --manifest and --final")
        inputs = editor_inputs(args.stage, args.codec, args.manifest, args.final)
    else:
        inputs = population(args.stage, args.root, args.codec)

    repo = Path(__file__).resolve().parents[1]
    sources = [
        path for folder in ("fiber", "experiments") for path in (repo / folder).rglob("*.py")
    ]
    result = {
        "project_id": RUN_IDS[args.stage],
        "status": "FROZEN_BEFORE_SCIENTIFIC_EXECUTION",
        "runtime_root": str(args.root),
        "preflight": check,
        "frozen_files": {p.relative_to(repo).as_posix(): hash_file(p) for p in sources},
        "changes_after_freeze_allowed": False,
        **inputs,
    }
    atomic_json(args.root / "FROZEN_EXECUTION_MANIFEST.json", result)


if __name__ == "__main__":
    main()
