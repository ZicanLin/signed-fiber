import unittest

import numpy as np

from fiber import history, repetition
from fiber.codec import PATTERN, PAYLOAD_BITS


class RepetitionTest(unittest.TestCase):
    def test_tie_and_erasure(self):
        layout = history.SLOT_LAYOUT_ID
        # Each neutral block casts no vote. Start with one positive vote per bit.
        image = np.full((1024, 1024, 3), 128, dtype=np.uint8)
        slots = repetition.slots(layout)
        for y, x, c in slots[:PAYLOAD_BITS]:
            image[y : y + 2, x : x + 2, c] = 128 + PATTERN

        y, x, c = slots[PAYLOAD_BITS]
        image[y : y + 2, x : x + 2, c] = 128 - PATTERN
        bits, counts = history.extract_bits(image)
        self.assertEqual(counts[0], 2)
        self.assertEqual(bits[0], 1)
        self.assertTrue(np.all(counts[1:] == 1))

        y, x, c = slots[1]
        image[y : y + 2, x : x + 2, c] = 128
        with self.assertRaisesRegex(ValueError, "erasure"):
            history.extract_bits(image)
