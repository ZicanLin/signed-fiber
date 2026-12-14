"""Run the paper splits with independent workers on a prepared dataset."""

import argparse
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.io import read_json
from experiments.prompts import FAMILIES
from experiments.results import combine_splits, compare_runs, split_status

PANELS = {
    "external_scale": "EXTERNAL_POPULATION.jsonl",
    "native_scale": "NATIVE_HIRES_POPULATION.jsonl",
}
EDITORS = ("native_editor", "causal_stress", "history", "official_carrier")
WORKERS = {
    "external_scale": "capacity",
    "native_scale": "capacity",
    "contracts": "contracts",
    "native_editor": "native",
    "causal_stress": "causal",
    "history": "history",
}


def run(module, output, *args, gpu=None, env=None, **options):
    if output.exists():
        raise FileExistsError(output)
    variables = {**os.environ, **(env or {})}
    if gpu is not None:
        variables["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [sys.executable, "-m", f"experiments.{module}", "--output", output, *args]
    for key, value in options.items():
        # The baseline aggregator takes one --family-dir per editor.
        values = value if isinstance(value, list) else [value]
        for item in values:
            cmd.extend(["--" + key.replace("_", "-"), str(item)])
    log = output.with_suffix(".log")
    with log.open("w") as stream:
        result = subprocess.run(
            cmd, stdout=stream, stderr=subprocess.STDOUT, env=variables, check=False
        )
    if result.returncode:
        raise SystemExit(f"{module} exited with {result.returncode}. See {log}")


def run_pair(args, split):
    stage = args.stage
    options = dict(evaluation_split=split)
    if stage in PANELS:
        options.update(manifest=args.manifest, workers=12)
    elif stage == "contracts":
        options.update(population=args.population, frozen_contracts=args.frozen_contracts)
    elif stage == "history":
        start = 0 if split == "DEVELOPMENT" else 6
        options.update(population=args.population, workers=4, rank_start=start, rank_stop=start + 6)
    else:
        options.update(manifest=args.manifest)

    if stage in EDITORS:
        options.update(
            retrace_src=args.retrace_src, editor_cache=args.editor_cache, device="cuda:0"
        )

    prefix = split.lower()
    first = args.root / f"{prefix}_first"
    second = args.root / f"{prefix}_second"
    # Both processes use the same data, prompts and seeds.
    positional = [stage] if stage in PANELS else []
    with ThreadPoolExecutor(2) as pool:
        jobs = []
        for i, path in enumerate((first, second)):
            gpu = i if stage in EDITORS else None
            jobs.append(pool.submit(run, WORKERS[stage], path, *positional, gpu=gpu, **options))
        for job in jobs:
            job.result()
    compare_runs(stage, split, first, second, args.root / f"{prefix}_aggregate")


def run_baselines(args, split):
    prefix = split.lower()
    carriers = args.root / f"{prefix}_carriers"
    gate = carriers / "CARRIER_GATE.json"
    vine = args.source / "vendor/VINE"
    models = args.cache / "resolved_models"
    common = dict(
        vine_repository=vine,
        vine_decoder=models / "vine_r_decoder",
        robust_repository=args.source / "vendor/Robust-Wide",
        robust_checkpoint=args.cache / "robust_wide_checkpoint",
        acquisition_manifest=args.source / "ACQUISITION_MANIFEST.json",
        preregistration=args.preregistration,
        evaluation_split=split,
        device="cuda:0",
    )
    env = {
        "HF_HOME": str(args.cache / "hf_home"),
        "HF_HUB_CACHE": str(args.cache / "huggingface_hub"),
        "HUGGINGFACE_HUB_CACHE": str(args.cache / "huggingface_hub"),
    }
    if not carriers.exists():
        start = 16 if split == "DEVELOPMENT" else 160
        # Only the encoder needs VINE's fork of diffusers.
        paths = (vine / "diffusers/src", args.cache / "vine_runtime", vine)
        run(
            "baselines.carriers",
            carriers,
            gpu=0,
            env={**env, "PYTHONPATH": os.pathsep.join(map(str, paths))},
            population=args.population,
            vine_encoder=models / "vine_r_encoder",
            rank_start=start,
            rank_stop=start + 64,
            **common,
        )

    if read_json(gate)["status"] != f"{split}_CARRIERS_PASS":
        raise SystemExit(f"Carrier verification failed. See {gate}")

    def edit(family, gpu):
        run(
            "baselines.edit",
            args.root / f"{prefix}_{family}",
            gpu=gpu,
            env=env,
            carriers=carriers,
            family=family,
            retrace_src=args.retrace_src,
            editor_cache=args.editor_cache,
            **common,
        )

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(edit, "instruct_pix2pix", 0)
        second = pool.submit(edit, "ledits_pp", 1)
        first.result()
        second.result()
    edit("sdxl_inpaint", 0)

    run(
        "baselines.aggregate",
        args.root / f"{prefix}_aggregate",
        family_dir=[args.root / f"{prefix}_{family}" for family in FAMILIES],
        carrier_gate=gate,
        preregistration=args.preregistration,
        evaluation_split=split,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*WORKERS, "official_carrier"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=["DEVELOPMENT", "TEST"], help="omit to run both splits")
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--frozen-contracts", type=Path)
    parser.add_argument("--retrace-src", type=Path)
    parser.add_argument("--editor-cache", type=Path)
    parser.add_argument(
        "--source", type=Path, help="directory containing vendor/ and ACQUISITION_MANIFEST.json"
    )
    parser.add_argument("--cache", type=Path, help="VINE and Robust-Wide model cache")
    args = parser.parse_args()
    args.preregistration = args.preregistration or args.root / "PREREGISTRATION.md"
    if args.stage in PANELS and not args.manifest:
        args.manifest = args.root / PANELS[args.stage]
    if args.stage == "contracts" and not args.frozen_contracts:
        args.frozen_contracts = args.root / "FROZEN_CONTRACTS.json"

    def require(*names):
        for name in names:
            path = getattr(args, name)
            if not path or not path.exists():
                parser.error(f"{args.stage} needs an existing path for --{name.replace('_', '-')}")

    if not args.split or args.stage == "official_carrier":
        require("preregistration")
    if args.stage in PANELS or args.stage in ("native_editor", "causal_stress"):
        require("manifest")
    else:
        require("population")
    if args.stage == "contracts":
        require("frozen_contracts")
    if args.stage in EDITORS:
        require("retrace_src", "editor_cache")
    if args.stage == "official_carrier":
        require("source", "cache")
    return args


def main():
    args = parse_args()
    os.environ.update(
        PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    if args.stage in EDITORS:
        os.environ.update(
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )

    run_split = run_baselines if args.stage == "official_carrier" else run_pair
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another run is using {args.root}") from None

        if args.split != "TEST":
            run_split(args, "DEVELOPMENT")
        if args.split != "DEVELOPMENT":
            development = args.root / "development_aggregate/NUMERIC_RESULTS.json"
            if not development.exists() or read_json(development)["status"] != split_status(
                args.stage, "DEVELOPMENT"
            ):
                raise SystemExit("Run the development split successfully before testing.")
            run_split(args, "TEST")
        if args.split:
            print(args.root / f"{args.split.lower()}_aggregate/NUMERIC_RESULTS.json")
        else:
            combine_splits(args.stage, args.root, args.preregistration, args.manifest)
            print(args.root / "final/FINAL_RESULTS.json")


if __name__ == "__main__":
    main()
