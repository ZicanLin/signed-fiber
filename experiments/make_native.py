from __future__ import annotations

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from experiments.data import read_manifest, write_manifest
from experiments.io import atomic_json
from experiments.protocol import RUN_IDS
from fiber.hashing import HASH_NAME, checksums, hash_bytes

RUN_ID = RUN_IDS["native_scale"]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
PER_SOURCE = 96
DEVELOPMENT_PER_SOURCE = 16


def source_rows(
    source: str, archive_path: Path, forbidden_hashes: set[str], global_hashes: set[str]
) -> list[dict[str, object]]:
    archive_path = archive_path.resolve(strict=True)
    with ZipFile(archive_path) as archive:
        names = [
            name
            for name in archive.namelist()
            if "/0_real/" in name
            and name.lower().endswith(IMAGE_SUFFIXES)
            and not name.endswith("/")
        ]
        names.sort(key=lambda name: hash_bytes((f"{RUN_ID}:member-order:{source}:{name}").encode()))
        rows = []
        for name in names:
            value = archive.read(name)
            digest = hash_bytes(value).hex()
            if digest in forbidden_hashes or digest in global_hashes:
                continue
            with Image.open(io.BytesIO(value)) as image:
                width, height = image.size
                mode = image.mode
                image_format = image.format
                image.verify()
            if width < 1024 or height < 1024:
                continue
            source_rank = len(rows)
            rows.append(
                {
                    "source": source,
                    "source_rank": source_rank,
                    "split": ("DEVELOPMENT" if source_rank < DEVELOPMENT_PER_SOURCE else "TEST"),
                    "sample_id": (
                        f"{source.lower()}:{hash_bytes(name.encode('utf-8')).hex()[:20]}"
                    ),
                    "archive_path": str(archive_path),
                    "member_name": name,
                    HASH_NAME: digest,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": image_format,
                }
            )
            global_hashes.add(digest)
            if len(rows) == PER_SOURCE:
                break
    if len(rows) != PER_SOURCE:
        raise RuntimeError(f"{source} supplied only {len(rows)} unique native images")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--old-population", type=Path, required=True)
    parser.add_argument("--external-population", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True, help="AIGIBench ZIP directory")
    args = parser.parse_args()
    archives = {
        "AIGIBENCH_FLUX1_DEV_REAL": args.archives / "FLUX1-dev.zip",
        "AIGIBENCH_IMAGEN3_REAL": args.archives / "Imagen3.zip",
        "AIGIBENCH_SDXL_REAL": args.archives / "SDXL.zip",
    }

    old_hashes = {row[HASH_NAME] for row in read_manifest(args.old_population)}
    external_hashes = {row[HASH_NAME] for row in read_manifest(args.external_population)}
    forbidden = old_hashes | external_hashes
    selected_hashes: set[str] = set()
    rows = []
    for source, archive_path in sorted(archives.items()):
        rows.extend(source_rows(source, archive_path, forbidden, selected_hashes))

    counts = write_manifest(args.output, rows)
    summary = {
        "project_id": RUN_ID,
        "status": "NATIVE_HIRES_MANIFEST_REGISTERED",
        "total_images": len(rows),
        "counts": counts,
        "all_width_height_at_least_1024": all(
            int(row["width"]) >= 1024 and int(row["height"]) >= 1024 for row in rows
        ),
        "unique_member_hashes": len(selected_hashes),
        "prior_panel_exact_hash_overlap_count": sum(row[HASH_NAME] in forbidden for row in rows),
        **checksums(manifest=args.output),
    }
    atomic_json(args.summary, summary)


if __name__ == "__main__":
    main()
