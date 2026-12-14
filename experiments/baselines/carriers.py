from __future__ import annotations

import argparse
import subprocess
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
    load_vine_encoder,
    release_model,
    robust_decode,
    robust_encode,
    robust_message_bits,
    vine_decode,
    vine_encode,
    vine_message_bits,
)
from experiments.data import ranked_population, read_control
from experiments.io import atomic_csv, read_json, write_metrics
from experiments.metrics import quality
from experiments.prompts import FAMILIES, PROMPT_BANKS
from experiments.protocol import RUN_IDS
from fiber import png
from fiber.hashing import HASH_NAME, checksums, hash_bytes, hash_file, hash_key

RUN_ID = RUN_IDS["official_carrier"]
COMMITS = {
    "VINE": "d72f11a93f8de9bc45ef61202b9c8dda2a70cc77",
    "Robust-Wide": "6a2ee6c991b27f36f2980a7de5c6d7b064c9fa11",
}


def verify_acquisition(
    manifest_path: Path, vine_repository: Path, robust_repository: Path, robust_checkpoint: Path
) -> None:
    manifest = read_json(manifest_path)
    if manifest.get("status") != "ACQUISITION_COMPLETE":
        raise RuntimeError("acquisition is incomplete")
    for name, repository in (("VINE", vine_repository), ("Robust-Wide", robust_repository)):
        commit = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != COMMITS[name]:
            raise RuntimeError(f"unexpected {name} commit")
    for model in manifest["models"].values():
        snapshot = Path(model["snapshot"])
        for record in model["files"]:
            path = snapshot / record["path"]
            if path.stat().st_size != int(record["bytes"]) or hash_file(path) != record[HASH_NAME]:
                raise RuntimeError(f"model hash mismatch: {path}")
    for record in manifest["robust_wide"]["files"]:
        path = robust_checkpoint / record["path"]
        if path.stat().st_size != int(record["bytes"]) or hash_file(path) != record[HASH_NAME]:
            raise RuntimeError(f"Robust-Wide checkpoint hash mismatch: {path}")


def ranks_for(start: int, stop: int) -> range:
    if start < 0 or stop <= start:
        raise ValueError("rank interval must satisfy 0 <= start < stop")
    return range(start, stop)


def event_records(population: Path, rank_start: int, rank_stop: int) -> list[dict[str, Any]]:
    output = []
    for family in FAMILIES:
        samples = ranked_population(population, f"real-editor:{family}")
        if rank_stop > len(samples):
            raise RuntimeError(f"rank stop {rank_stop} exceeds {len(samples)} for {family}")
        for rank in ranks_for(rank_start, rank_stop):
            sample = samples[rank]
            prompt_index = rank % len(PROMPT_BANKS[family])
            instruction, operation = PROMPT_BANKS[family][prompt_index]
            output.append(
                {
                    "event_id": f"{family}_rank{rank:04d}",
                    "family": family,
                    "rank": rank,
                    "sample": sample,
                    "prompt_id": prompt_index,
                    "instruction": instruction,
                    "operation": operation,
                }
            )
    return output


def create_base_artifacts(
    events: list[dict[str, Any]], output: Path, split: str
) -> list[dict[str, Any]]:
    private, public = png.key_pair()
    manifests = []
    for event in events:
        sample = event["sample"]
        source_path = Path(sample["path"])
        control = read_control(sample)
        event_dir = output / "events" / event["event_id"]
        event_dir.mkdir(parents=True, exist_ok=False)
        control_path = event_dir / "control.png"
        fiber_path = event_dir / "decode_null.png"
        Image.fromarray(control).save(control_path, format="PNG", optimize=True, compress_level=9)
        root = hash_bytes((f"{RUN_ID}:{event['family']}:{sample['sample_id']}").encode())
        certificate = png.signed_certificate(control, root, private)
        fiber_bytes = png.write_signed_png(control, certificate)
        fiber_path.write_bytes(fiber_bytes)
        decoded_fiber = png.pil_decode(fiber_bytes)
        if not np.array_equal(control, decoded_fiber):
            raise RuntimeError("decoder-fiber pixels changed")
        recovered = png.recover_certificate(fiber_bytes)
        if recovered != certificate or not png.verify_certificate(control, recovered, public):
            raise RuntimeError(f"invalid PNG certificate for {event['event_id']}")
        robust_bits = robust_message_bits(RUN_ID, split, event["family"], sample["sample_id"])
        metadata = {
            "event_id": event["event_id"],
            "family": event["family"],
            "rank": event["rank"],
            "sample_id": sample["sample_id"],
            "source": sample["source"],
            "prompt_id": event["prompt_id"],
            "instruction": event["instruction"],
            "operation": event["operation"],
            "source_path": str(source_path),
            hash_key("source"): sample[HASH_NAME],
            "control_path": str(control_path),
            "decode_null_path": str(fiber_path),
            "vine_r_path": str(event_dir / "vine_r.png"),
            "robust_wide_path": str(event_dir / "robust_wide.png"),
            "vine_message_bits": (vine_message_bits()[0].to(torch.int64).tolist()),
            "robust_message_bits": (robust_bits[0].to(torch.int64).tolist()),
        }
        write_metrics(event_dir / "EVENT.json", metadata)
        manifests.append(metadata)
    return manifests


def load_manifests(output: Path) -> list[dict[str, Any]]:
    return [read_json(path) for path in sorted((output / "events").glob("*/EVENT.json"))]


def generate_vine(
    manifests: list[dict[str, Any]], repository: Path, encoder_path: Path, device: torch.device
) -> dict[str, float]:
    torch.manual_seed(0)
    model = load_vine_encoder(repository, encoder_path, device)
    timings = {}
    message = vine_message_bits()
    try:
        for record in manifests:
            source = Image.open(record["control_path"]).convert("RGB")
            started = time.perf_counter()
            encoded = vine_encode(model, source, message, device)
            timings[record["event_id"]] = time.perf_counter() - started
            encoded.save(record["vine_r_path"], format="PNG")
    finally:
        release_model(model)
    return timings


def generate_robust_wide(
    manifests: list[dict[str, Any]], repository: Path, checkpoint: Path, device: torch.device
) -> dict[str, float]:
    torch.manual_seed(0)
    model = load_robust_wide(repository, checkpoint, device)
    timings = {}
    try:
        for record in manifests:
            source = Image.open(record["control_path"]).convert("RGB")
            message = torch.tensor(record["robust_message_bits"], dtype=torch.float32).unsqueeze(0)
            started = time.perf_counter()
            encoded = robust_encode(model, source, message, device)
            timings[record["event_id"]] = time.perf_counter() - started
            encoded.save(record["robust_wide_path"], format="PNG")
    finally:
        release_model(model)
    return timings


def verify_carriers(
    manifests: list[dict[str, Any]],
    vine_repository: Path,
    vine_decoder_path: Path,
    robust_repository: Path,
    robust_checkpoint: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    vine_model = load_vine_decoder(vine_repository, vine_decoder_path, device)
    vine_scores = {}
    try:
        for record in manifests:
            with Image.open(record["vine_r_path"]) as stream:
                score, predicted = vine_decode(
                    vine_model,
                    stream.convert("RGB"),
                    torch.tensor(record["vine_message_bits"], dtype=torch.float32).unsqueeze(0),
                    device,
                )
            vine_scores[record["event_id"]] = (score, predicted)
    finally:
        release_model(vine_model)

    robust_model = load_robust_wide(robust_repository, robust_checkpoint, device)
    robust_scores = {}
    try:
        for record in manifests:
            with Image.open(record["robust_wide_path"]) as stream:
                score, predicted = robust_decode(
                    robust_model,
                    stream.convert("RGB"),
                    torch.tensor(record["robust_message_bits"], dtype=torch.float32).unsqueeze(0),
                    device,
                )
            robust_scores[record["event_id"]] = (score, predicted)
    finally:
        release_model(robust_model)

    rows = []
    for record in manifests:
        control = np.asarray(Image.open(record["control_path"]).convert("RGB"), dtype=np.uint8)
        for carrier_name, path_key, score_map in (
            ("VINE_R", "vine_r_path", vine_scores),
            ("ROBUST_WIDE", "robust_wide_path", robust_scores),
        ):
            target = np.asarray(Image.open(record[path_key]).convert("RGB"), dtype=np.uint8)
            psnr, ssim, mae, maximum, exact = quality(control, target)
            score, predicted = score_map[record["event_id"]]
            rows.append(
                {
                    "event_id": record["event_id"],
                    "family": record["family"],
                    "rank": record["rank"],
                    "sample_id": record["sample_id"],
                    "source": record["source"],
                    "carrier": carrier_name,
                    "clean_bit_accuracy": score,
                    "input_psnr": psnr,
                    "input_ssim": ssim,
                    "input_mae": mae,
                    "input_max_abs": maximum,
                    "input_exact": exact,
                    **checksums(carrier=Path(record[path_key]), predicted_bits=bytes(predicted)),
                }
            )
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stable = [{k: v for k, v in row.items() if k != "encoding_seconds"} for row in rows]
    return {"project_id": RUN_ID, "rows": stable}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--vine-repository", type=Path, required=True)
    parser.add_argument("--vine-encoder", type=Path, required=True)
    parser.add_argument("--vine-decoder", type=Path, required=True)
    parser.add_argument("--robust-repository", type=Path, required=True)
    parser.add_argument("--robust-checkpoint", type=Path, required=True)
    parser.add_argument("--acquisition-manifest", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=("DEVELOPMENT", "TEST"), required=True)
    parser.add_argument("--rank-start", type=int, required=True)
    parser.add_argument("--rank-stop", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--summary-out", type=Path)
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    device = torch.device(args.device)
    verify_acquisition(
        args.acquisition_manifest,
        args.vine_repository,
        args.robust_repository,
        args.robust_checkpoint,
    )

    if args.verify_existing:
        if args.summary_out is None:
            parser.error("--summary-out is required")
        manifests = load_manifests(args.output)
        rows = verify_carriers(
            manifests,
            args.vine_repository,
            args.vine_decoder,
            args.robust_repository,
            args.robust_checkpoint,
            device,
        )
        write_metrics(args.summary_out, summary(rows))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    events = event_records(args.population, args.rank_start, args.rank_stop)
    manifests = create_base_artifacts(events, args.output, args.evaluation_split)
    started = time.time()
    vine_timings = generate_vine(manifests, args.vine_repository, args.vine_encoder, device)
    robust_timings = generate_robust_wide(
        manifests, args.robust_repository, args.robust_checkpoint, device
    )
    rows = verify_carriers(
        manifests,
        args.vine_repository,
        args.vine_decoder,
        args.robust_repository,
        args.robust_checkpoint,
        device,
    )
    for row in rows:
        timings = vine_timings if row["carrier"] == "VINE_R" else robust_timings
        row["encoding_seconds"] = timings[row["event_id"]]
    scores_path = args.output / "CARRIER_RESULTS.csv"
    first_path = args.output / "REPRODUCTION_SUMMARY_FIRST.json"
    second_path = args.output / "REPRODUCTION_SUMMARY_SECOND.json"
    atomic_csv(scores_path, rows)
    # Timings go to CSV but vary between processes.
    write_metrics(first_path, summary(rows))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.baselines.carriers",
            *sys.argv[1:],
            "--verify-existing",
            "--summary-out",
            str(second_path),
        ],
        check=True,
    )
    cross_process_exact = first_path.read_bytes() == second_path.read_bytes()
    by_carrier = {}
    for carrier_name in ("VINE_R", "ROBUST_WIDE"):
        subset = [row for row in rows if row["carrier"] == carrier_name]
        by_carrier[carrier_name] = {
            "minimum_clean_bit_accuracy": min(row["clean_bit_accuracy"] for row in subset),
            "median_input_psnr": float(np.median([row["input_psnr"] for row in subset])),
            "all_inputs_nonexact": all(not row["input_exact"] for row in subset),
        }
    expected_events = len(FAMILIES) * (args.rank_stop - args.rank_start)
    checks = {
        "expected_event_count": len(manifests) == expected_events,
        "expected_carrier_row_count": len(rows) == 2 * expected_events,
        "all_clean_accuracy_at_least_095": all(row["clean_bit_accuracy"] >= 0.95 for row in rows),
        "all_pixel_inputs_nonexact": all(
            record["all_inputs_nonexact"] for record in by_carrier.values()
        ),
        "second_process_exact": cross_process_exact,
    }
    result = {
        "project_id": RUN_ID,
        "status": (
            f"{args.evaluation_split}_CARRIERS_PASS"
            if all(checks.values())
            else f"{args.evaluation_split}_CARRIERS_FAIL"
        ),
        "evaluation_split": args.evaluation_split,
        "rank_start": args.rank_start,
        "rank_stop": args.rank_stop,
        "event_count": len(manifests),
        "checks": checks,
        "by_carrier": by_carrier,
        "runtime_seconds": time.time() - started,
        **checksums(
            population=args.population,
            acquisition_manifest=args.acquisition_manifest,
            preregistration=args.preregistration,
            scores=scores_path,
            reproduction=first_path,
            code=Path(__file__).resolve(),
            adapter_code=Path(__file__).with_name("models.py"),
        ),
    }
    report = args.output / "CARRIER_GATE.json"
    write_metrics(report, result)
    print(result["status"], report)
    if result["status"].endswith("_FAIL"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
