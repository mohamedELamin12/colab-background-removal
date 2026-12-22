import unittest

import numpy as np

from cutout import (
    alpha_bbox,
    apply_alpha_mask,
    composite,
    contact_sheet,
    cutout_stats,
    make_checkerboard,
    resize_nearest,
    trim_transparent,
)


class AlphaMaskTests(unittest.TestCase):
    def test_float_mask(self):
        rgb = np.full((2, 2, 3), 200, dtype=np.uint8)
        mask = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)
        rgba = apply_alpha_mask(rgb, mask)
        self.assertEqual(rgba.shape, (2, 2, 4))
        self.assertEqual(rgba.dtype, np.uint8)
        np.testing.assert_array_equal(rgba[..., 3], [[0, 128], [255, 64]])
        np.testing.assert_array_equal(rgba[..., :3], rgb)

    def test_uint8_and_bool_masks(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        rgba = apply_alpha_mask(rgb, np.array([[0, 255], [255, 0]], dtype=np.uint8))
        np.testing.assert_array_equal(rgba[..., 3], [[0, 255], [255, 0]])
        rgba_bool = apply_alpha_mask(rgb, np.array([[True, False], [False, True]]))
        np.testing.assert_array_equal(rgba_bool[..., 3], [[255, 0], [0, 255]])

    def test_invalid_inputs(self):
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            apply_alpha_mask(np.zeros((4, 4)), np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            apply_alpha_mask(rgb, np.zeros((3, 3)))


class BboxAndTrimTests(unittest.TestCase):
    def test_alpha_bbox(self):
        alpha = np.zeros((10, 12), dtype=np.float32)
        alpha[3:7, 4:9] = 1.0
        self.assertEqual(alpha_bbox(alpha), (4, 3, 9, 7))  # x2/y2 exclusive

    def test_alpha_bbox_accepts_rgba_and_uint8(self):
        rgba = np.zeros((6, 6, 4), dtype=np.uint8)
        rgba[1:3, 2:5, 3] = 255
        self.assertEqual(alpha_bbox(rgba), (2, 1, 5, 3))

    def test_alpha_bbox_threshold_and_empty(self):
        alpha = np.array([[0.0, 0.02], [0.5, 0.0]], dtype=np.float32)
        self.assertEqual(alpha_bbox(alpha, threshold=0.05), (0, 1, 1, 2))
        self.assertIsNone(alpha_bbox(np.zeros((4, 4))))
        with self.assertRaises(ValueError):
            alpha_bbox(np.zeros((4,)))

    def test_trim_transparent(self):
        rgba = np.zeros((10, 10, 4), dtype=np.uint8)
        rgba[3:6, 4:8] = (255, 0, 0, 255)
        trimmed = trim_transparent(rgba)
        self.assertEqual(trimmed.shape, (3, 4, 4))
        self.assertTrue(np.all(trimmed[..., 3] == 255))
        self.assertTrue(np.all(trimmed[..., 0] == 255))

        padded = trim_transparent(rgba, pad=2)
        self.assertEqual(padded.shape, (7, 8, 4))
        # pad is clamped to the image bounds
        rgba[0:2, 0:2] = (0, 255, 0, 255)
        self.assertEqual(trim_transparent(rgba, pad=5).shape, (10, 10, 4))

    def test_trim_transparent_errors(self):
        with self.assertRaises(ValueError):
            trim_transparent(np.zeros((4, 4, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            trim_transparent(np.zeros((4, 4, 3), dtype=np.uint8))
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[0, 0] = (1, 2, 3, 255)
        with self.assertRaises(ValueError):
            trim_transparent(rgba, pad=-1)

    def test_cutout_stats(self):
        rgba = np.zeros((10, 10, 4), dtype=np.uint8)
        rgba[2:4, 2:7] = (255, 255, 255, 255)  # 10 solid pixels of 100
        stats = cutout_stats(rgba)
        self.assertEqual(stats["width"], 10)
        self.assertEqual(stats["height"], 10)
        self.assertAlmostEqual(stats["coverage"], 0.1, places=6)
        self.assertAlmostEqual(stats["solid_fraction"], 0.1, places=6)
        self.assertEqual(stats["bbox"], (2, 2, 7, 4))
        with self.assertRaises(ValueError):
            cutout_stats(np.zeros((10, 10, 3), dtype=np.uint8))


class CompositeTests(unittest.TestCase):
    def test_transparent_and_opaque_pixels(self):
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        rgba[0, 0] = (255, 0, 0, 255)    # opaque red
        rgba[0, 1] = (255, 0, 0, 0)      # transparent
        rgba[1, 0] = (255, 0, 0, 128)    # half red
        rgba[1, 1] = (0, 0, 255, 255)    # opaque blue

        on_white = composite(rgba, (255, 255, 255))
        np.testing.assert_array_equal(on_white[0, 0], (255, 0, 0))
        np.testing.assert_array_equal(on_white[0, 1], (255, 255, 255))
        np.testing.assert_array_equal(on_white[1, 1], (0, 0, 255))
        # 255*0.50196 + 255*0.49804 = 255 red; green/blue = 127
        np.testing.assert_array_equal(on_white[1, 0], (255, 127, 127))

        on_black = composite(rgba, (0, 0, 0))
        np.testing.assert_array_equal(on_black[0, 1], (0, 0, 0))
        np.testing.assert_array_equal(on_black[1, 0], (128, 0, 0))

    def test_background_image_and_rgba_colour(self):
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        rgba[..., 3] = 0  # fully transparent -> shows background
        background = np.full((2, 2, 3), (10, 20, 30), dtype=np.uint8)
        np.testing.assert_array_equal(composite(rgba, background), background)
        np.testing.assert_array_equal(composite(rgba, (1, 2, 3, 4)), np.full((2, 2, 3), (1, 2, 3)))

    def test_invalid_backgrounds(self):
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            composite(rgba, (1, 2))
        with self.assertRaises(ValueError):
            composite(rgba, np.zeros((3, 3, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            composite(np.zeros((2, 2, 3), dtype=np.uint8))


class CheckerboardTests(unittest.TestCase):
    def test_pattern(self):
        board = make_checkerboard(4, 6, cell=2, c1=(0, 0, 0), c2=(255, 255, 255))
        self.assertEqual(board.shape, (4, 6, 3))
        np.testing.assert_array_equal(board[0, 0], (0, 0, 0))
        np.testing.assert_array_equal(board[0, 2], (255, 255, 255))
        np.testing.assert_array_equal(board[2, 0], (255, 255, 255))
        np.testing.assert_array_equal(board[2, 2], (0, 0, 0))
        np.testing.assert_array_equal(board[3, 5], (255, 255, 255))  # cell (1, 2) -> odd

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            make_checkerboard(0, 4)
        with self.assertRaises(ValueError):
            make_checkerboard(4, 4, cell=0)


class ResizeTests(unittest.TestCase):
    def test_upscale_and_downscale_use_nearest(self):
        image = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        up = resize_nearest(image, (4, 4))
        self.assertEqual(up.shape, (4, 4))
        np.testing.assert_array_equal(up[:2, :2], np.full((2, 2), 1))
        np.testing.assert_array_equal(up[2:, 2:], np.full((2, 2), 4))
        down = resize_nearest(up, (2, 2))
        np.testing.assert_array_equal(down, image)

    def test_colour_image_and_errors(self):
        image = np.zeros((3, 5, 3), dtype=np.uint8)
        out = resize_nearest(image, (2, 4))
        self.assertEqual(out.shape, (4, 2, 3))
        with self.assertRaises(ValueError):
            resize_nearest(image, (0, 4))
        with self.assertRaises(ValueError):
            resize_nearest(np.zeros((4,)), (2, 2))
        with self.assertRaises(ValueError):
            resize_nearest(np.zeros((0, 4, 3)), (2, 2))


class ContactSheetTests(unittest.TestCase):
    def test_grid_shape_letterboxing_and_rgba(self):
        wide = np.full((10, 20, 3), (255, 0, 0), dtype=np.uint8)
        rgba = np.zeros((20, 10, 4), dtype=np.uint8)
        rgba[..., 3] = 0  # transparent -> background
        rgba[5:15, 2:8] = (0, 255, 0, 255)

        sheet = contact_sheet([wide, rgba], cols=2, cell=(20, 20), pad=4, background=(10, 10, 10))
        self.assertEqual(sheet.shape, (20 + 2 * 4, 2 * 20 + 3 * 4, 3))
        # padding pixel
        np.testing.assert_array_equal(sheet[0, 0], (10, 10, 10))
        # wide image is 20x10, letterboxed vertically in the first cell (rows 4..24)
        np.testing.assert_array_equal(sheet[4, 4], (10, 10, 10))       # top bar
        np.testing.assert_array_equal(sheet[9, 4], (255, 0, 0))        # image starts at row 4+5
        np.testing.assert_array_equal(sheet[18, 23], (255, 0, 0))      # bottom-right of image
        np.testing.assert_array_equal(sheet[19, 4], (10, 10, 10))      # bottom bar
        # rgba image is 10x20, letterboxed horizontally in the second cell (cols 28..48)
        np.testing.assert_array_equal(sheet[14, 28], (10, 10, 10))     # left bar (transparent)
        np.testing.assert_array_equal(sheet[14, 38], (0, 255, 0))      # green centre
        np.testing.assert_array_equal(sheet[4, 28], (10, 10, 10))      # top-left corner of second cell

    def test_single_row_wrap(self):
        images = [np.zeros((5, 5, 3), dtype=np.uint8) for _ in range(5)]
        sheet = contact_sheet(images, cols=3, cell=(10, 10), pad=0)
        self.assertEqual(sheet.shape, (2 * 10, 3 * 10, 3))

    def test_grayscale_and_errors(self):
        sheet = contact_sheet([np.full((4, 4), 7, dtype=np.uint8)], cols=1, cell=(4, 4), pad=0)
        np.testing.assert_array_equal(sheet[0, 0], (7, 7, 7))
        with self.assertRaises(ValueError):
            contact_sheet([])
        with self.assertRaises(ValueError):
            contact_sheet([np.zeros((4, 4, 3))], cols=0)
        with self.assertRaises(ValueError):
            contact_sheet([np.zeros((4, 4, 3))], cell=(0, 4))
        with self.assertRaises(ValueError):
            contact_sheet([np.zeros((4, 4, 2))])
        with self.assertRaises(ValueError):
            contact_sheet([np.zeros((4, 4, 3))], pad=-1)


if __name__ == "__main__":
    unittest.main()
