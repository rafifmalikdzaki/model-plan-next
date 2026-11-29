"""Inspect the shipped U-Net capture using the standard library."""

import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from model_plan.store import save_capture


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "examples" / "pytorch-unet.html"
SAMPLE_DIGEST = "a325f9e2cca1ca319067a7579e1e7cfe6c87cc521ebc1c389a8ed96ca3ca344c"


def cli(store, *args):
    # -S keeps third-party packages, including PyTorch, off the import path.
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "model_plan", "--store", str(store), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


class SavedCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.work = Path(temporary.name)
        cls.store = cls.work / "captures"
        cls.header = cli(cls.store, "import-report", REPORT)
        cls.raw = (cls.store / f"{SAMPLE_DIGEST}.json").read_bytes()
        cls.capture = json.loads(cls.raw)
        cls.nodes = {node["id"]: node for node in cls.capture["nodes"]}

    def test_report_round_trip_and_discovery(self):
        self.assertEqual(self.header["digest"], SAMPLE_DIGEST)
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), SAMPLE_DIGEST)
        self.assertEqual(cli(self.store, "list"), {"captures": [self.header], "errors": []})
        report = self.work / "roundtrip.html"
        exported = cli(self.store, "view", SAMPLE_DIGEST, "--output", report)
        self.assertEqual(Path(exported["path"]), report)
        self.assertEqual(report.read_bytes(), REPORT.read_bytes(), "Refresh the bundled report with the current viewer")
        restored = self.work / "restored"
        self.assertEqual(cli(restored, "import-report", report), self.header)
        self.assertEqual((restored / f"{SAMPLE_DIGEST}.json").read_bytes(), self.raw)

    def test_legacy_report_imports_to_the_same_capture(self):
        envelope = json.dumps({"digest": SAMPLE_DIGEST, "capture": self.capture})
        report = self.work / "legacy.html"
        report.write_text(
            '<script type="application/json" id="capture-data">' + envelope + "</script>",
            encoding="utf-8",
        )
        store = self.work / "legacy"
        self.assertEqual(cli(store, "import-report", report), self.header)
        self.assertEqual((store / f"{SAMPLE_DIGEST}.json").read_bytes(), self.raw)

    def test_external_activation_capture_keeps_source_bytes_and_uri(self):
        record = {
            "schemaVersion": 1, "kind": "model-plan.runtime-capture", "framework": "Example instrumentation",
            "model": "Shape fixture", "nodes": [{"id": "stage/a", "stage": "stage", "operation": "input",
                "label": "Input", "inputShapes": [], "outputShape": [2]}],
            "edges": [], "losses": [], "provenance": {"origin": "test fixture"},
        }
        source = self.work / "instrumented.json"
        raw = json.dumps(record, indent=2).encode()
        source.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        store = self.work / "instrumented"
        self.assertEqual(cli(store, "import-capture", source)["digest"], digest)
        node = cli(store, "inspect", digest, "--layer", "stage/a")
        self.assertEqual(node["framework"], record["framework"])
        self.assertTrue(node["uri"].endswith("/layers/stage%2Fa"))
        report = self.work / "instrumented.html"
        cli(store, "view", digest, "--output", report)
        restored = self.work / "restored-external"
        self.assertEqual(cli(restored, "import-report", report)["digest"], digest)
        self.assertEqual((restored / f"{digest}.json").read_bytes(), raw)

    def test_changed_measurement_fails_digest_check(self):
        loss = next(item for item in self.capture["losses"] if item["id"] == "cross_entropy")
        scalar = str(loss["value"]).encode("ascii")
        original = REPORT.read_bytes()
        self.assertEqual(original.count(scalar), 1)
        report = self.work / "changed.html"
        report.write_bytes(original.replace(scalar, b"9.123456789"))
        store = self.work / "changed"
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            cli(store, "import-report", report)
        self.assertIn("digest", caught.exception.stderr.lower())
        self.assertEqual(cli(store, "list")["captures"], [])

    def test_shapes_properties_and_histograms(self):
        self.assertEqual((len(self.nodes), len(self.capture["edges"])), (28, 29))
        self.assertEqual(self.nodes["input"]["outputShape"], [1, 1, 32, 32])
        self.assertEqual(self.nodes["classifier"]["outputShape"], [1, 2, 32, 32])
        self.assertEqual(self.capture["provenance"]["parameterCount"], 7402)
        self.assertEqual(sum(n["properties"]["parameterCount"] for n in self.nodes.values()), 7402)
        self.assertEqual(self.nodes["enc1_conv1"]["properties"]["config"]["kernelSize"], [3, 3])
        for node in self.nodes.values():
            count = math.prod(node["outputShape"])
            with self.subTest(layer=node["id"]):
                self.assertEqual(node["properties"]["outputBytes"], 4 * count)
                self.assertEqual(node["activation"]["status"], "available")
                self.assert_summary(node["activation"], count)
                for gradient in node["gradients"].values():
                    if gradient["status"] == "available":
                        self.assert_summary(gradient, count)
        for edge in self.capture["edges"]:
            source_shape = self.nodes[edge["source"]]["outputShape"]
            operand_shape = self.nodes[edge["target"]]["inputShapes"][edge["inputIndex"]]
            with self.subTest(edge=edge["id"]):
                self.assertEqual(source_shape, operand_shape)
                for gradient in edge["gradients"].values():
                    if gradient["status"] == "available":
                        self.assert_summary(gradient, math.prod(operand_shape))

    def assert_summary(self, summary, count):
        self.assertEqual(summary["count"], count)
        self.assertEqual(sum(summary["binCounts"]), count)
        edges = summary["binEdges"]
        self.assertEqual(len(edges), len(summary["binCounts"]) + 1)
        self.assertTrue(all(a < b for a, b in zip(edges, edges[1:])))
        self.assertLessEqual(edges[0], summary["min"])
        self.assertLessEqual(summary["max"], edges[-1])
        self.assertTrue(0 <= summary["zeroCount"] <= count)
        self.assertTrue(math.isclose(summary["rms"] * math.sqrt(count), summary["l2"], rel_tol=1e-12))

    def test_operand_gradients_follow_the_selected_loss(self):
        for merge, producers in (("concat1", ["up1", "enc1_relu2"]), ("concat2", ["up2", "enc2_relu2"])):
            for loss in ("cross_entropy", "soft_dice", "bottleneck_energy"):
                with self.subTest(merge=merge, loss=loss):
                    evidence = cli(self.store, "inspect", SAMPLE_DIGEST, "--layer", merge, "--loss", loss)
                    self.assertEqual(evidence["loss"]["id"], loss)
                    edges = sorted(
                        (e for e in evidence["edges"] if e["target"] == merge),
                        key=lambda e: e["inputIndex"],
                    )
                    self.assertEqual([e["source"] for e in edges], producers)
                    output = evidence["gradient"]
                    if loss == "bottleneck_energy":
                        self.assertEqual(output, {"status": "disconnected"})
                        self.assertTrue(all(e["gradient"] == output for e in edges))
                    else:
                        operand_norm = math.hypot(*(e["gradient"]["l2"] for e in edges))
                        self.assertTrue(math.isclose(operand_norm, output["l2"], rel_tol=1e-12))

    def test_omitted_gradient_is_missing_on_layer_and_graph(self):
        capture = copy.deepcopy(self.capture)
        node = next(n for n in capture["nodes"] if n["id"] == "up2")
        del node["gradients"]["soft_dice"]
        edge = next(e for e in capture["edges"] if e["source"] == node["id"])
        del edge["gradients"]["soft_dice"]
        store = self.work / "partial"
        digest = save_capture(store, capture)
        layer = cli(store, "inspect", digest, "--layer", node["id"], "--loss", "soft_dice")
        graph = cli(store, "inspect", digest, "--loss", "soft_dice")
        self.assertEqual(graph["uri"], f"model-plan://capture/{digest}?loss=soft_dice")
        self.assertEqual(layer["gradient"], {"status": "missing"})
        self.assertEqual(next(n["gradient"] for n in graph["nodes"] if n["id"] == node["id"]), layer["gradient"])
        for evidence in (layer, graph):
            self.assertEqual(next(e["gradient"] for e in evidence["edges"] if e["id"] == edge["id"]), layer["gradient"])


if __name__ == "__main__":
    unittest.main()
