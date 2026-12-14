import unittest

import numpy as np

from fiber import png


class SignedPNGTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.pixels = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        private, cls.public = png.key_pair()
        cls.certificate = png.signed_certificate(cls.pixels, bytes(range(32)), private)
        cls.data = png.write_signed_png(cls.pixels, cls.certificate)

    def test_decode_preserves_pixels_and_certificate(self):
        pixels = png.pil_decode(self.data)
        np.testing.assert_array_equal(pixels, self.pixels)
        recovered = png.recover_certificate(self.data)
        self.assertEqual(recovered, self.certificate)
        self.assertTrue(png.verify_certificate(pixels, recovered, self.public))

    def test_certificate_binds_the_pixels(self):
        changed = self.pixels.copy()
        changed[0, 0, 0] ^= 1
        self.assertFalse(png.verify_certificate(changed, self.certificate, self.public))

    def test_damaged_chunk(self):
        data = bytearray(self.data)
        data[41] ^= 1
        with self.assertRaisesRegex(ValueError, "CRC"):
            png.recover_certificate(bytes(data))

    def test_truncated_chunk(self):
        with self.assertRaises(ValueError):
            png.recover_certificate(self.data[:-1])
