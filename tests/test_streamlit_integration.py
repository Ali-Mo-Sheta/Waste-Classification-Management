"""Unit and Streamlit UI smoke tests; no real or simulated detector is served."""
import importlib.util
from pathlib import Path
import unittest

from PIL import Image
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
SPEC = importlib.util.spec_from_file_location("waste_vision", APP_PATH)
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class XY(list):
    def tolist(self):
        return list(self)


class Box:
    cls = [5]
    conf = [0.87]
    xyxy = [XY([-5, 2, 45, 60])]


class Result:
    boxes = [Box()]


class TestIntegration(unittest.TestCase):
    def test_decode_rgb_and_png(self):
        image = Image.new("RGB", (64, 64), "red")
        self.assertEqual(app.decode_image(app.png_bytes(image)).getpixel((0, 0)), (255, 0, 0))

    def test_validate_names(self):
        app.validate_model_names(dict(enumerate(app.CLASSES)))
        with self.assertRaises(ValueError):
            app.validate_model_names({0: "person"})

    def test_annotate_and_clip(self):
        image = Image.new("RGB", (128, 128), "white")
        annotated, rows = app.annotate(image, Result())
        self.assertEqual(rows[0]["Class"], "PLASTIC")
        self.assertEqual(rows[0]["x1"], 0)
        self.assertAlmostEqual(rows[0]["Confidence"], 0.87)
        self.assertNotEqual(annotated.tobytes(), image.tobytes())

    def test_empty_detections(self):
        _, rows = app.annotate(Image.new("RGB", (64, 64)), type("Empty", (), {"boxes": []})())
        self.assertEqual(rows, [])

    def test_ui_and_model_selection(self):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.tabs), 3)
        checkbox = next(c for c in at.checkbox if c.label == "Suppress overlapping class conflicts")
        self.assertTrue(checkbox.value)
        checkbox.set_value(False).run()
        self.assertFalse(at.exception)
        if at.multiselect and len(at.multiselect[0].options) == 2:
            at.multiselect[0].set_value(at.multiselect[0].options).run()
            self.assertFalse(at.exception)
            self.assertIn("Compare", [m.value for m in at.metric])
        next(radio for radio in at.radio if radio.label == "Image source").set_value("Camera").run()
        self.assertFalse(at.exception)

    def test_result_renderer(self):
        # Synthetic box for UI rendering only - not a detector output.
        code = f'''
import importlib.util
from PIL import Image
spec = importlib.util.spec_from_file_location("waste_vision", {str(APP_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.show_results({{"image": Image.new("RGB", (128, 128), "white"),
    "rows": [{{"Class": "PLASTIC", "Confidence": 0.87, "x1": 2, "y1": 2, "x2": 40, "y2": 80}}],
    "elapsed_ms": 50.0}}, "Unit-test rendering", "test", "test")
'''
        at = AppTest.from_string(code, default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
