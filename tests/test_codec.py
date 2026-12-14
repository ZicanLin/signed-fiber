import unittest
from pathlib import Path

import numpy as np

from experiments.controls import matched_nonfiber, roundtrip
from fiber import codec, embed, read_photo, signing, verify


def synthetic_image() -> np.ndarray:
    y, x = np.mgrid[:1024, :1024]
    red = 31 + x * 193 // 1023
    green = 17 + y * 211 // 1023
    blue = 43 + (x + y) * 157 // 2046
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


class TransactionTest(unittest.TestCase):
    edit_id = "edit-01"

    @classmethod
    def setUpClass(cls):
        cls.image = synthetic_image()
        cls.target = codec.preprocess(cls.image)
        cls.context = signing.transaction_context(cls.edit_id)
        cls.payload = signing.signed_payload(cls.target, cls.context)
        cls.carrier, cls.stats = codec.encode(cls.image, cls.payload)

    def test_signed_roundtrip(self):
        self.assertEqual(codec.decode_and_verify(self.carrier, self.context), self.payload)
        np.testing.assert_array_equal(codec.preprocess(self.carrier), self.target)
        np.testing.assert_array_equal(self.image, synthetic_image())
        changed = np.count_nonzero(self.carrier != self.image)
        self.assertEqual(changed, 4 * self.stats.modified_bits)

    def test_wrong_context(self):
        with self.assertRaisesRegex(ValueError, "binding"):
            codec.decode_and_verify(self.carrier, signing.transaction_context("another edit"))

    def test_corrupt_signature(self):
        damaged = self.payload[:-1] + bytes([self.payload[-1] ^ 1])
        carrier, _ = codec.encode(self.carrier, damaged)
        with self.assertRaisesRegex(ValueError, "signature"):
            codec.decode_and_verify(carrier, self.context)

    def test_existing_payload_needs_no_changes(self):
        carrier, stats = codec.encode(self.carrier, self.payload)
        np.testing.assert_array_equal(carrier, self.carrier)
        self.assertEqual(stats.already_correct_bits, 768)
        self.assertEqual(stats.total_trials, 0)

    def test_no_valid_flip_on_black(self):
        black = np.zeros_like(self.image)
        with self.assertRaisesRegex(RuntimeError, "bit 0"):
            codec.encode(black, b"\x80" + bytes(95))
        self.assertFalse(black.any())

    def test_reordering_a_control_does_not_change_the_layout(self):
        slots = codec.candidate_slots(10)
        first = slots[0]
        slots.reverse()
        self.assertEqual(codec.candidate_slots(1), [first])

    def test_saved_png_verifies_only_for_the_original_edit(self):
        saved = roundtrip(self.carrier, "PNG")
        self.assertTrue(verify(saved, self.edit_id))
        self.assertFalse(verify(saved, "edit-02"))
        np.testing.assert_array_equal(codec.preprocess(saved), self.target)

    def test_control_changes_the_same_number_of_channels(self):
        matched = matched_nonfiber(self.image, self.stats.modified_bits, "test")
        self.assertEqual(
            np.count_nonzero(matched != self.image), np.count_nonzero(self.carrier != self.image)
        )
        self.assertEqual(np.abs(matched.astype(np.int16) - self.image).max(), 1)
        self.assertFalse(np.array_equal(codec.preprocess(matched), self.target))

    def test_change_outside_the_embedding_grid(self):
        edited = self.carrier.copy()
        edited[:8, :8] = 0
        np.testing.assert_array_equal(codec.extract_bits(edited), codec.extract_bits(self.carrier))
        self.assertFalse(verify(edited, self.edit_id))

    def test_input_must_be_full_resolution_uint8(self):
        with self.assertRaises(ValueError):
            embed(self.target, "edit")
        with self.assertRaises(ValueError):
            embed(self.image.astype(np.float32), "edit")


class BlockSearchTest(unittest.TestCase):
    def test_first_red_block_writes_the_bit_but_changes_the_resize(self):
        image = read_photo(Path(__file__).parents[1] / "examples/original/coffee.png")
        target = codec.preprocess(image)
        y, x, channel = codec.layout()[0, 0]
        block = image[y : y + 2, x : x + 2, channel]

        for candidate, changed in zip(codec.checkerboards(block), [2, 1], strict=True):
            trial = image.copy()
            trial[y : y + 2, x : x + 2, channel] = candidate
            self.assertEqual(codec.extract_bits(trial)[0], 1)
            self.assertEqual(np.count_nonzero(codec.preprocess(trial) != target), changed)

        # The first two trials must leave no trace once the next block works.
        signed = image.copy()
        self.assertEqual(codec._flip(signed, 0, target), 3)
        self.assertEqual(np.count_nonzero(signed != image), 4)
        np.testing.assert_array_equal(signed[y : y + 2, x : x + 2, channel], block)
        np.testing.assert_array_equal(codec.preprocess(signed), target)

    def test_only_one_phase_fits_at_the_channel_limits(self):
        block = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        choices = list(codec.checkerboards(block))
        self.assertEqual(len(choices), 1)
        np.testing.assert_array_equal(choices[0], [[1, 254], [254, 1]])
