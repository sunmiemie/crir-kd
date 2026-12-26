import unittest
import xml.etree.ElementTree as ET
from crir_kd.box_svg import box_svg


class BoxSvgTests(unittest.TestCase):
    def test_escapes_labels_and_preserves_pixel_geometry(self):
        svg = box_svg(100, 50, [{"xywh": [10, 20, 4, 5], "label": "<script>&test"}])
        root = ET.fromstring(svg)
        self.assertEqual(root.attrib["viewBox"], "0 0 100 50")
        self.assertNotIn("<script>", svg)
        self.assertIn('width="4" height="5"', svg)

    def test_fractional_edge_box_and_label_keep_their_coordinates(self):
        xywh = [3838.4375, 2157.96875, 1.5625, 2.03125]
        root = ET.fromstring(box_svg(3840, 2160, [{"xywh": xywh}]))
        rect = root.findall("{http://www.w3.org/2000/svg}rect")[1]
        label = root.find("{http://www.w3.org/2000/svg}text")
        self.assertEqual([float(rect.attrib[key]) for key in ("x", "y", "width", "height")], xywh)
        self.assertEqual(float(label.attrib["x"]), xywh[0])
        self.assertEqual(float(label.attrib["y"]), xywh[1] - 2)

    def test_outside_boxes_are_reported(self):
        with self.assertRaises(ValueError):
            box_svg(10, 10, [{"xywh": [9, 9, 2, 2]}])

    def test_annotations_require_an_array_including_empty_containers(self):
        for annotations in (None, False, True, 0, 1, 1.5, "", "label", {}, {"xywh": [1, 2, 3, 4]}):
            with self.subTest(annotations=annotations):
                with self.assertRaisesRegex(ValueError, "annotations must be an array of objects"):
                    box_svg(10, 10, annotations)

    def test_empty_and_populated_tuples_match_list_output(self):
        for annotations in ([], [{"xywh": [1, 2, 3, 4], "label": "target"}]):
            with self.subTest(annotations=annotations):
                self.assertEqual(box_svg(10, 10, annotations), box_svg(10, 10, tuple(annotations)))
