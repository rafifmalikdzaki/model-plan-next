import json
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from model_plan.artifacts import detect_format, inspect_model_file, select_metadata
from model_plan.file_viewer import report_html, viewer_server


class ModelFileViewerTests(unittest.TestCase):
    def test_keras_file_picker_matches_inspector(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "network.keras"
            with ZipFile(path, "w") as archive:
                archive.writestr("config.json", json.dumps({
                    "class_name": "Sequential", "config": {"name": "net", "layers": [
                        {"class_name": "InputLayer", "config": {"name": "pixels", "batch_shape": [None, 8], "dtype": "float32"}},
                        {"class_name": "Dense", "config": {"name": "head", "units": 2}},
                    ]},
                }))
            model = inspect_model_file(path)
            head = select_metadata(model, node=model["nodes"][1]["id"])
            self.assertEqual(head["node"]["inputs"][0]["source"], model["nodes"][0]["id"])
            self.assertEqual(model["measurements"], "not_recorded")
            self.assertNotIn("nodes", select_metadata(model, summary=True))
            self.assertIn("metadataSha256", report_html(model))

            with viewer_server(0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/inspect/network.keras"
                    req = Request(url, data=path.read_bytes(), headers={"X-Model-Plan-Upload": "1"})
                    with urlopen(req, timeout=5) as response:
                        self.assertEqual(json.load(response), model)
                    req.add_header("Origin", "https://other.example")
                    with self.assertRaises(HTTPError) as denied:
                        urlopen(req, timeout=5)
                    self.assertEqual(denied.exception.code, 403)
                finally:
                    server.shutdown()
                    thread.join()

    def test_directories_need_a_recognized_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                detect_format(root)
            (root / "saved_model.pb").touch()
            self.assertEqual(detect_format(root), "savedmodel")
