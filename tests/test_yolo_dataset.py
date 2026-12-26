import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from test_image_headers import png_header
from crir_kd.box_svg import box_svg
from crir_kd.conversion import coco_to_yolo
from crir_kd.yolo_dataset import inspect_yolo_dataset


class YoloDatasetTests(unittest.TestCase):
    def test_converted_edge_boxes_can_be_previewed_without_rewriting_labels(self):
        width, height = 1920, 1080
        expected = [
            [0, 40, 2, 9], [1918, 40, 2, 9], [50, 0, 7, 5], [50, 1066, 7, 14],
            # Normalized endpoints are exactly 1, but scaling each extent rounds up.
            [1.152, 0.756, 1918.848, 1079.244],
        ]
        converted = coco_to_yolo({
            "images": [{"id": 1, "file_name": "a.png", "width": width, "height": height}],
            "categories": [{"id": 1}],
            "annotations": [{"id": i, "image_id": 1, "category_id": 1, "bbox": box}
                            for i, box in enumerate(expected, 1)],
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.png").write_bytes(png_header(width, height))
            source = converted["images"][0]["label_text"].encode("utf-8")
            (root / "a.txt").write_bytes(source)
            report = inspect_yolo_dataset(root, [{"image": "a.png", "label": "a.txt"}], 1)
            self.assertEqual((root / "a.txt").read_bytes(), source)
        self.assertTrue(report["valid"], report["issues"])
        self.assertEqual(report["class_counts"], {0: len(expected)})
        boxes = report["images"][0]["boxes"]
        self.assertEqual(len(boxes), len(expected))
        svg = ET.fromstring(box_svg(width, height, boxes))
        rectangles = svg.findall("{http://www.w3.org/2000/svg}rect")[1:]  # Skip the background.
        self.assertEqual(len(rectangles), len(boxes))
        for rect in rectangles:
            x, y, w, h = (float(rect.attrib[key]) for key in ("x", "y", "width", "height"))
            self.assertLessEqual(x + w, width)
            self.assertLessEqual(y + h, height)
        for row, original in zip(boxes, expected):
            for value, target in zip(row["xywh"], original):
                self.assertAlmostEqual(value, target)

    def test_outside_labels_do_not_become_valid_previews_or_negative_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.png").write_bytes(png_header(100, 50))
            pairs = [{"image": "a.png", "label": "a.txt"}]
            for row in ("0 .01 .5 .1 .2", "0 -4e-10 .5 2e-10 .2"):
                with self.subTest(row=row):
                    (root / "a.txt").write_text(row, encoding="utf-8")
                    report = inspect_yolo_dataset(root, pairs, 1)
                    self.assertFalse(report["valid"])
                    self.assertEqual(report["class_counts"], {})
                    self.assertEqual(report["images"][0]["boxes"], [])
                    self.assertFalse(report["images"][0]["negative_image"])

    def test_audit_maps_boxes_to_pixels_and_distinguishes_missing_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.png").write_bytes(png_header(100, 50))
            (root / "a.txt").write_text("0 .5 .5 .2 .4", encoding="utf-8")
            report = inspect_yolo_dataset(root, [{"image": "a.png", "label": "a.txt"}], 1)
            self.assertTrue(report["valid"])
            self.assertAlmostEqual(report["images"][0]["boxes"][0]["xywh"][2], 20)
            (root / "a.txt").write_text("", encoding="utf-8")
            self.assertTrue(inspect_yolo_dataset(root, [{"image": "a.png", "label": "a.txt"}], 1)["images"][0]["negative_image"])
            self.assertFalse(inspect_yolo_dataset(root, [{"image": "a.png", "label": "missing.txt"}], 1)["valid"])
