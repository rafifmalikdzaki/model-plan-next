import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from model_plan.file_viewer import investigation_report_html, viewer_server, workspace_docs
from model_plan.investigation import plan_ablation
from model_plan.store import import_report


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
