from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

from experiments.data import read_manifest, write_manifest
from experiments.io import atomic_json
from experiments.protocol import RUN_IDS
from fiber.hashing import HASH_NAME, checksums, hash_bytes, hash_file

RUN_ID = RUN_IDS["external_scale"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
PER_SOURCE = 256
DEVELOPMENT_PER_SOURCE = 32


def deterministic_paths(source: str, root: Path) -> list[Path]:
    root = root.resolve(strict=True)
    paths = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.is_symlink():
            raise RuntimeError(f"symlink source rejected: {path}")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise RuntimeError(f"source escaped root: {path}")
        paths.append(resolved)
    paths.sort(
        key=lambda path: hash_bytes(
            (f"{RUN_ID}:source-order:{source}:{path.relative_to(root).as_posix()}").encode()
        )
    )
    if len(paths) < PER_SOURCE:
        raise RuntimeError(f"{source} has only {len(paths)} eligible images")
    return paths[:PER_SOURCE]


def build_row(source: str, root: Path, source_rank: int, path: Path) -> dict[str, Any]:
    digest = hash_file(path)
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
        image_format = image.format
        image.verify()
    relative = path.relative_to(root.resolve(strict=True)).as_posix()
    sample_id = f"{source.lower()}:{hash_bytes(relative.encode('utf-8')).hex()[:20]}"
    return {
        "source": source,
        "source_rank": source_rank,
        "split": ("DEVELOPMENT" if source_rank < DEVELOPMENT_PER_SOURCE else "TEST"),
        "sample_id": sample_id,
        "path": str(path),
        "relative_path": relative,
        HASH_NAME: digest,
        "width": width,
        "height": height,
        "mode": mode,
        "format": image_format,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--old-population", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--openimages", type=Path, required=True)
    parser.add_argument("--synthbuster", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        "COCO_2017_VAL_RAW": args.coco,
        "OPENIMAGES_VALIDATION_RAW": args.openimages,
        "SYNTHBUSTER_REAL": args.synthbuster,
    }

    rows: list[dict[str, Any]] = []
    for source, root in sorted(sources.items()):
        for source_rank, path in enumerate(deterministic_paths(source, root)):
            rows.append(build_row(source, root, source_rank, path))

    if len({row["path"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate source path")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate sample id")
    old_hashes = {row[HASH_NAME] for row in read_manifest(args.old_population)}
    overlap = sorted(row[HASH_NAME] for row in rows if row[HASH_NAME] in old_hashes)
    counts = write_manifest(args.output, rows)
    summary = {
        "project_id": RUN_ID,
        "status": "EXTERNAL_MANIFEST_REGISTERED",
        "total_images": len(rows),
        "counts": counts,
        "old_240_population_exact_hash_overlap_count": len(overlap),
        "old_240_population_exact_hash_overlaps": overlap,
        **checksums(manifest=args.output),
    }
    atomic_json(args.summary, summary)


if __name__ == "__main__":
    main()
