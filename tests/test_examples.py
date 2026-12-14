import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from fiber import preprocess, read_photo, verify

ROOT = Path(__file__).parents[1]


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image)


class SignedExamplesTest(unittest.TestCase):
    def test_signed_examples(self):
        examples = ROOT / "examples"
        for name, count in (("cat.png", 1392), ("coffee.png", 1320), ("rocket.jpg", 1504)):
            with self.subTest(name=name):
                path = examples / "original" / name
                original = read_photo(path)
                signed = read_png(examples / "signed" / f"{path.stem}.png")
                self.assertTrue(verify(signed, "edit-01"))
                self.assertFalse(verify(signed, "edit-02"))
                self.assertEqual(np.count_nonzero(signed != original), count)
                np.testing.assert_array_equal(preprocess(signed), preprocess(original))

    def test_coffee_difference_masks(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            subprocess.run(
                [sys.executable, ROOT / "demo.py", "--out", run],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            reference = read_png(ROOT / "examples/signed/coffee.png")
            np.testing.assert_array_equal(read_png(run / "signed.png"), reference)
            for folder, counts in [(run, (1320, 1320)), (run / "editor", (0, 261))]:
                original = read_png(folder / "input.png")
                for name, expected in zip(("signed", "matched"), counts, strict=True):
                    with self.subTest(folder=folder.name, image=name):
                        changed = read_png(folder / f"{name}.png") != original
                        mask = read_png(folder / f"{name}_diff.png")
                        self.assertEqual(changed.sum(), expected)
                        np.testing.assert_array_equal(mask, changed * 255)
