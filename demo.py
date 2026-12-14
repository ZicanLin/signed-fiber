"""Compare a signed photo with a matched control, or verify saved PNGs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.controls import signed_pair
from fiber import preprocess, read_photo, verify

EXAMPLES = Path(__file__).parent / "examples"
COFFEE = EXAMPLES / "original/coffee.png"


def verify_file(path, edit_id):
    # Cropping or resizing here would destroy the embedded bits.
    try:
        with Image.open(path) as image:
            signed = np.asarray(image)
    except OSError as error:
        raise SystemExit(str(error)) from error
    if not verify(signed, edit_id):
        raise SystemExit(f"Signature verification failed for {path} ({edit_id})")
    return signed


def verify_examples(edit_id):
    print("Signed PNG       Changed RGB values")
    print("                  1024²      512²")
    for name in ("coffee.png", "rocket.jpg", "cat.png"):
        source = EXAMPLES / "original" / name
        path = EXAMPLES / "signed" / f"{source.stem}.png"
        original = read_photo(source)
        signed = verify_file(path, edit_id)
        before = np.count_nonzero(signed != original)
        after = np.count_nonzero(preprocess(signed) != preprocess(original))
        print(f"{path.name:14} {before:8,d} {after:9,d}")
        if after:
            raise SystemExit(f"Editor input changed for {path.name}")
    print(f"All three signatures verified for {edit_id}")


def compare(photo, edit_id, out):
    image = read_photo(photo)
    signed, matched = signed_pair(image, edit_id)
    target = preprocess(image)

    editor = out / "editor"
    files = {out / "input.png": image, editor / "input.png": target}
    print("Changed RGB values       1024²    512²")
    for name, pixels in (("signed", signed), ("matched", matched)):
        resized = preprocess(pixels)
        before = pixels != image
        after = resized != target
        print(f"{name:22} {before.sum():7,d} {after.sum():7,d}")
        files[out / f"{name}.png"] = pixels
        files[editor / f"{name}.png"] = resized
        files[out / f"{name}_diff.png"] = before.astype(np.uint8) * 255
        files[editor / f"{name}_diff.png"] = after.astype(np.uint8) * 255

    if any(path.exists() and path.samefile(photo) for path in files):
        raise SystemExit("Output would overwrite the input. Choose a different --out directory.")
    editor.mkdir(parents=True, exist_ok=True)
    for path, pixels in files.items():
        Image.fromarray(pixels).save(path)
    verify_file(out / "signed.png", edit_id)
    print(f"Verified {out / 'signed.png'} for {edit_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, default=COFFEE, help="photo to center-crop")
    source.add_argument(
        "--verify", type=Path, nargs="*", metavar="PNG", help="verify files or the bundled examples"
    )
    parser.add_argument("--id", default="edit-01", help="transaction ID")
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()

    if args.verify is None:
        try:
            compare(args.input, args.id, args.out)
        except (OSError, RuntimeError) as error:
            raise SystemExit(f"{args.input}: {error}") from error
    elif args.verify:
        for path in args.verify:
            verify_file(path, args.id)
            print(f"Verified {path} for {args.id}")
    else:
        verify_examples(args.id)
