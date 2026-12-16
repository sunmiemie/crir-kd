import unittest
from crir_kd.boxes import Box
from crir_kd.feature_loss import feature_mse, local_feature_losses
from crir_kd.sampling import sample_box


class FeatureLossTests(unittest.TestCase):
    def test_mse_and_normalization_control(self):
        self.assertEqual(feature_mse([[[1, 2]]], [[[2, 4]]]), 2.5)
        self.assertAlmostEqual(feature_mse([[[1, 2]]], [[[2, 4]]], True), 0)
        self.assertEqual(feature_mse([[[0]]], [[[0]]], True), 0)

    def test_cross_resolution_constant_features_and_empty_gt(self):
        self.assertEqual(local_feature_losses([[[1]]], [[[1, 1], [1, 1]]], [Box(0, 0, 1, 1)], [Box(0, 0, 2, 2)]), [0])
        self.assertEqual(local_feature_losses([], [], [], []), [])

    def test_many_boxes_do_not_rescan_entire_input_rows(self):
        class CountedRow(list):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        low = CountedRow([1, 2, 3])
        high = CountedRow([2, 2, 4, 4, 8, 8])
        left = [Box(x, 0, x + 1, 1) for x in (2, 0, 1)] * 12
        right = [Box(2 * b.x1, 0, 2 * b.x2, 1) for b in left]
        losses = local_feature_losses([[low]], [[high]], left, right, output_size=(1, 1))
        self.assertEqual(losses, [25, 1, 4] * 12)
        self.assertEqual((low.scans, high.scans), (1, 1))

    def test_batch_matches_individual_samples_including_fractional_edges(self):
        student = [[[1, 3], [5, 7]], [[2, 1], [4, 8]]]
        teacher = [[[4, 7, 2]], [[2, 5, 3]]]
        left = [Box(0, 0, .25, .5), Box(.2, .5, 2, 2)]
        right = [Box(.5, 0, 2, 1), Box(2.5, .25, 3, 1)]
        for normalize in (False, True):
            expected = [feature_mse(sample_box(student, a, (2, 3)), sample_box(teacher, b, (2, 3)), normalize)
                        for a, b in zip(left, right)]
            self.assertEqual(local_feature_losses(student, teacher, left, right, (2, 3), normalize), expected)

    def test_each_call_checks_unsampled_values_and_later_boxes(self):
        grid = [[[1, 2, 3]]]
        boxes = [Box(0, 0, 1, 1)] * 2
        self.assertEqual(local_feature_losses(grid, grid, boxes, boxes), [0, 0])
        with self.assertRaisesRegex(ValueError, "inside"):
            local_feature_losses(grid, grid, boxes, [boxes[0], Box(0, 0, 4, 1)])
        grid[0][0][-1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            local_feature_losses(grid, grid, boxes, boxes)

    def test_invalid_channels_and_overflow(self):
        with self.assertRaises(ValueError):
            feature_mse([[[1]]], [[[1]], [[2]]])
        with self.assertRaises(ValueError):
            feature_mse([1], [1])
        with self.assertRaises(ValueError):
            feature_mse([[[1e308]]], [[[-1e308]]])
