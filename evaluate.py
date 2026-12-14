"""Compare the signed image and its matched control under three resize kernels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL.Image import Resampling

from experiments.controls import signed_pair
from fiber import read_photo, verify
from fiber.images import psnr, resize

KERNELS = (Resampling.LANCZOS, Resampling.BICUBIC, Resampling.BILINEAR)


def measure(image, edit_id):
    signed, matched = signed_pair(image, edit_id)
    delta = np.abs(signed.astype(np.int16) - image)
    row = {
        "verified": verify(signed, edit_id),
        "psnr_db": round(psnr(image, signed), 4),
        "changed_values": np.count_nonzero(delta),
        "max_change": delta.max(),
    }

    # Both arms use the same resized reference for each kernel.
    for kernel in KERNELS:
        name = kernel.name.lower()
        reference = resize(image, kernel)
        row[name] = np.count_nonzero(resize(signed, kernel) != reference)
        row[f"matched_{name}"] = np.count_nonzero(resize(matched, kernel) != reference)
    return row


def evaluate(photos, output, edit_id=None):
    fields = ["image", "verified", "psnr_db", "changed_values", "max_change"]
    for kernel in KERNELS:
        name = kernel.name.lower()
        fields.extend([name, f"matched_{name}"])

    output.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, "error"])
        writer.writeheader()
        for path in photos:
            try:
                row = measure(read_photo(path), path.name if edit_id is None else edit_id)
            except (OSError, RuntimeError) as exc:
                # Keep unreadable files and failed embeddings in the denominator.
                row = {"error": str(exc)}
            writer.writerow({"image": path.name, **row})
            if row.get("verified") and row["lanczos"] == 0:
                passed += 1
            else:
                print(f"{path.name}  {row.get('error', 'verification or input mismatch')}")
    print(f"{passed}/{len(photos)} verified with identical Lanczos inputs")
    print(output)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder of JPEG, PNG or WebP images")
    parser.add_argument("--id", help="shared edit ID (default: each filename)")
    parser.add_argument("--output", type=Path, default=Path("runs/resize.csv"))
    args = parser.parse_args()

    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV path")

    suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    photos = sorted(
        p for p in args.directory.iterdir() if p.is_file() and p.suffix.lower() in suffixes
    )
    if not photos:
        parser.error(f"no images in {args.directory}")
    if evaluate(photos, args.output, args.id) != len(photos):
        raise SystemExit(1)
