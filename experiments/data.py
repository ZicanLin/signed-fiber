"""Image loading and sampling for the paired comparisons."""

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.io import atomic_jsonl
from fiber.hashing import HASH_NAME, hash_bytes, hash_file
from fiber.images import LOW_SIZE, center_crop


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def ranked_population(path: Path, seed: str) -> list[dict]:
    samples = read_manifest(path)
    if len(samples) != 240:
        raise RuntimeError(f"registered population mismatch: {len(samples)}")

    def rank(sample):
        return hash_bytes(f"{seed}:{sample['sample_id']}".encode())

    return sorted(samples, key=rank)


def write_manifest(path: Path, rows: list[dict]) -> dict:
    """Assign ranks in file order and return the split counts for the summary."""
    rows = sorted(rows, key=lambda row: (row["split"], row["source"], row["source_rank"]))
    for rank, row in enumerate(rows):
        row["global_rank"] = rank
    atomic_jsonl(path, rows)

    counts = Counter((row["split"], row["source"]) for row in rows)
    sources = sorted({row["source"] for row in rows})
    return {
        split: {source: counts[split, source] for source in sources}
        for split in ("DEVELOPMENT", "TEST")
    }


def samples_at_rank(manifest: Path, rank: int) -> list[dict]:
    samples = [row for row in read_manifest(manifest) if int(row["source_rank"]) == rank]
    if len(samples) != 3:
        raise ValueError(f"expected three samples at rank {rank}, found {len(samples)}")
    return sorted(samples, key=lambda row: row["source"])


def read_control(sample: dict) -> np.ndarray:
    """Resize the full frame for the 512px editor, without cropping."""
    path = Path(sample["path"])
    if hash_file(path) != sample[HASH_NAME]:
        raise RuntimeError(f"source hash mismatch: {path}")
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((LOW_SIZE, LOW_SIZE), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def read_external(sample: dict) -> np.ndarray:
    path = Path(sample["path"])
    if path.is_symlink():
        raise RuntimeError(f"symlink source rejected: {path}")
    if hash_file(path) != sample[HASH_NAME]:
        raise RuntimeError(f"source hash mismatch: {path}")
    with Image.open(path) as image:
        return center_crop(image)


def read_native(sample: dict) -> np.ndarray:
    with ZipFile(sample["archive_path"]) as archive:
        data = archive.read(sample["member_name"])
    if hash_bytes(data).hex() != sample[HASH_NAME]:
        raise RuntimeError(f"member hash mismatch: {sample['member_name']}")
    if min(int(sample["width"]), int(sample["height"])) < 1024:
        raise RuntimeError("source is not native high resolution")
    with Image.open(BytesIO(data)) as image:
        return center_crop(image)
