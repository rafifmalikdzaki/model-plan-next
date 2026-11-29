import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from model_plan.file_viewer import investigation_report_html, viewer_server, workspace_docs
from model_plan.investigation import plan_ablation
from model_plan.store import evidence_uri, import_capture_file, import_report, load_capture, save_capture


@contextmanager
def local_workspace(store):
    with viewer_server(0, store=store) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class InvestigationViewerTests(unittest.TestCase):
    def test_custom_store_citations_are_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "captures"
            capture = import_report(store, workspace_docs() / "examples/pytorch-unet.html")
            plan = plan_ablation(store, capture["digest"], "concat1", "cross_entropy")
            files = sorted(Path(tmp).rglob("*"))
            edge = capture["uri"] + "/edges/enc1_relu2.concat1.1?loss=cross_entropy"
            with local_workspace(store) as base:
                def fetch(uri):
                    with urlopen(base + "/evidence?" + urlencode({"uri": uri}), timeout=5) as response:
                        return response.read().decode()

                self.assertIn('id="edge-measurements"', fetch(edge))
                self.assertIn("planned", fetch(plan["uri"]))
                with self.assertRaises(HTTPError) as missing:
                    fetch(plan["uri"] + "/arms/baseline")
                self.assertEqual(missing.exception.code, 404)
                missing.exception.close()
                with self.assertRaises(HTTPError) as unknown:
                    fetch(edge.replace("concat1.1", "concat1.4"))
                unknown.exception.close()
            self.assertEqual(files, sorted(Path(tmp).rglob("*")))

    def test_workspace_discovers_only_saved_architectures_from_its_store(self):
        record = {
            "schemaVersion": 1, "kind": "model-plan.runtime-capture", "framework": "Example",
            "model": "Synthetic <canvas> \ud800", "nodes": [{"id": "input", "stage": "stage",
                "operation": "input", "label": "Input", "inputShapes": [], "outputShape": [2]}],
            "edges": [], "losses": [], "provenance": {"view": "architecture"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "captures"
            excluded = save_capture(store, {**record, "model": "Measured fixture", "provenance": {}})
            (store / ("0" * 64 + ".json")).write_text("{}")
            source = Path(tmp) / "architecture.json"
            source.write_text(json.dumps(record), encoding="ascii")
            with local_workspace(store) as base, patch("model_plan.file_viewer.load_capture", wraps=load_capture) as loads:
                def workspace():
                    with urlopen(base, timeout=5) as response:
                        return response.read().decode()

                self.assertNotIn('data-architecture="', workspace())
                self.assertEqual(loads.call_count, 2)
                digest = import_capture_file(store, source)["digest"]
                href = "/evidence?" + urlencode({"uri": evidence_uri(digest)})
                page = workspace()
                self.assertIn(f'<a data-architecture="{digest}" href="{href}">Synthetic &lt;canvas&gt; \ufffd</a>', page)
                self.assertNotIn(excluded, page)
                self.assertEqual(page, workspace())
                self.assertEqual(loads.call_count, 3)
                with urlopen(base + href, timeout=5) as response:
                    self.assertIn(digest, response.read().decode())

                stored_capture = store / f"{digest}.json"
                stored_capture.write_text("{}")
                self.assertNotIn(digest, workspace())
                self.assertNotIn(digest, workspace())
                self.assertEqual(loads.call_count, 4)
                stored_capture.unlink()
                self.assertNotIn(digest, workspace())
                import_capture_file(store, source)
                self.assertIn(digest, workspace())
                self.assertEqual(loads.call_count, 5)
        self.assertNotIn('data-architecture="', (workspace_docs() / "designs/preview.html").read_text())

    def test_replay_arm_has_numeric_metrics_and_citations(self):
        root = "model-plan://investigation/" + "b" * 64
        row = {"uri": root + "/arms/zero_skip", "arm": "zero_skip", "loss": 0.7,
               "lossDelta": -0.003, "logitDeltaRms": 0.1, "changedPixelFraction": 0.125,
               "baselineUri": root + "/arms/baseline", "captureUri": "model-plan://capture/" + "a" * 64,
               "layer": "concat1", "lossId": "cross_entropy"}
        page = investigation_report_html(row["uri"], row)
        self.assertIn("Skip input zeroed", page)
        self.assertIn("12.500%", page)
        self.assertIn(urlencode({"uri": row["baselineUri"]}), page)
