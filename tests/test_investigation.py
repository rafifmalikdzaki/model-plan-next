import json
import sqlite3
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from model_plan import investigation as inv
from model_plan.store import import_report, list_captures, load_capture, save_capture

REPORT = Path(__file__).resolve().parents[1] / "docs" / "examples" / "pytorch-unet.html"


class InvestigationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        self.digest = import_report(self.store, REPORT)["digest"]

    def plan(self, **kwargs):
        return inv.plan_ablation(self.store, self.digest, "concat1", "cross_entropy", **kwargs)

    def test_exact_comparison_and_citations(self):
        args = (self.store, self.digest, "concat1")
        branch = inv.compare_inputs(*args, "cross_entropy")["inputs"][1]
        self.assertEqual(branch["source"], "enc1_relu2")
        self.assertEqual(branch["shape"], [1, 4, 32, 32])
        self.assertAlmostEqual(branch["activation"]["rms"], .08568080581018352)
        self.assertAlmostEqual(branch["gradient"]["rms"], 2.9447266162928823e-6, places=16)
        evidence = inv.read_evidence(self.store, branch["gradient"]["uri"])
        self.assertEqual(evidence["edge"]["gradient"]["rms"], branch["gradient"]["rms"])
        other = inv.compare_inputs(*args, "bottleneck_energy")
        self.assertEqual([x["gradient"]["status"] for x in other["inputs"]], ["disconnected"] * 2)

        c = load_capture(self.store, self.digest)
        incoming = [e for e in c["edges"] if e["target"] == "concat1"]
        del incoming[0]["gradients"]["cross_entropy"]
        incoming[1]["gradients"]["cross_entropy"]["rms"] = 0.0
        diff = inv.compare_inputs(self.store, save_capture(self.store, c), "concat1", "cross_entropy")["inputs"]
        self.assertEqual(diff[0]["gradient"]["status"], "missing")
        self.assertEqual(diff[1]["gradient"]["rms"], 0)

    def test_planning_budget_and_confirmation_never_dispatch(self):
        with patch.object(inv, "_replay_setup", side_effect=AssertionError):
            p = self.plan(effort="deep", max_forwards=2)
            self.assertEqual(p["budget"]["gpuHours"], 1)
            self.assertEqual(inv.read_evidence(self.store, p["uri"])["status"], "planned")
            with self.assertRaises(ValueError):
                inv.run_ablation(self.store, p["planId"])
            limited = inv.run_ablation(self.store, p["planId"], confirm=True)
            self.assertEqual(limited["status"], "budget_exhausted")
            self.assertEqual(limited["budget"]["forwardsUsed"], 0)
            self.assertEqual(len(limited["findings"]["inputs"]), 2)
            self.assertIn("three", limited["nextTest"])
            quick = self.plan(effort="quick")
            with self.assertRaisesRegex(ValueError, "inspection only"):
                inv.run_ablation(self.store, quick["planId"], confirm=True)

    def test_concurrent_execution_cannot_reserve_more_forwards(self):
        p = self.plan()
        directory = self.store / "investigations" / p["planId"]
        lock = sqlite3.connect(directory / "execution.lock")
        try:
            lock.execute("BEGIN IMMEDIATE")
            with (
                patch.object(inv, "_replay_setup", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "already running"),
            ):
                inv.run_ablation(self.store, p["planId"], confirm=True)
            self.assertFalse((directory / "result.json").exists())
        finally:
            lock.close()

    def test_import_shipped_replay_is_readable_and_never_dispatches(self):
        asset = REPORT.with_name("unet-skip-replay.json")
        with patch.object(inv, "_replay_setup", side_effect=AssertionError):
            summary = inv.import_bundled_replay(self.store, self.digest, asset)
            self.assertTrue(summary["imported"])
            self.assertEqual(list_captures(self.store)["captures"][0]["digest"], self.digest)
            saved = inv.read_evidence(self.store, summary["uri"])
            self.assertEqual([arm["arm"] for arm in saved["arms"]], list(inv.ARMS))
            self.assertEqual(inv.read_evidence(self.store, saved["arms"][1]["uri"]), saved["arms"][1])
            self.assertEqual(inv.run_ablation(self.store, summary["planId"], confirm=True), saved)
            self.assertFalse(inv.import_bundled_replay(self.store, self.digest, asset)["imported"])
            result_file = self.store / "investigations" / summary["planId"] / "result.json"
            result_file.write_text('{"status":"interrupted","arms":[]}')
            before = result_file.read_bytes()
            self.assertEqual(inv.import_bundled_replay(self.store, self.digest, asset)["status"], "interrupted")
            self.assertEqual(result_file.read_bytes(), before)

    def test_import_rejects_modified_record(self):
        asset = REPORT.with_name("unet-skip-replay.json")
        altered = json.loads(asset.read_bytes())
        altered["arms"][1]["lossDelta"] = -1
        path = self.store / "altered.json"
        path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "verification record"):
            inv.import_bundled_replay(self.store, self.digest, path)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch runner")
    def test_replay_matches_and_is_cached(self):
        import torch
        p = self.plan()
        pool_outputs = []
        original_measure = inv._measure

        def observe(*args):
            logits, value, outputs = original_measure(*args)
            pool_outputs.append(outputs["pool1"].clone())
            return logits, value, outputs

        with patch.object(inv, "_measure", side_effect=observe) as measured:
            result = inv.run_ablation(self.store, p["planId"], confirm=True)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["budget"]["forwardsUsed"], 3)
            self.assertEqual(result["arms"][0]["lossDelta"], 0)
            self.assertGreater(result["arms"][1]["logitDeltaRms"], 0)
            self.assertGreater(result["arms"][2]["logitDeltaRms"], 0)
            self.assertTrue(torch.equal(pool_outputs[0], pool_outputs[1]))
            self.assertEqual(inv.run_ablation(self.store, p["planId"], confirm=True), result)
            self.assertEqual(measured.call_count, 3)
        for row in result["arms"]:
            self.assertEqual(inv.read_evidence(self.store, row["uri"]), row)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch runner")
    def test_baseline_mismatch_stops_after_one_forward(self):
        c = load_capture(self.store, self.digest)
        c["losses"][0]["value"] += 1
        self.digest = save_capture(self.store, c)
        result = inv.run_ablation(self.store, self.plan()["planId"], confirm=True)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["budget"]["forwardsUsed"], 1)
        self.assertEqual(result["baselineMismatches"][0]["metric"], "loss")

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch runner")
    def test_checkpoint_must_match_before_any_forward(self):
        import torch
        c = load_capture(self.store, self.digest)
        c["provenance"].update(weightsSource="checkpoint", checkpointSha256="0"*64)
        self.digest = save_capture(self.store, c)
        weights = self.store / "weights.pt"
        torch.save({}, weights)
        p = self.plan(checkpoint=weights)
        with patch.object(inv, "_measure", side_effect=AssertionError):
            result = inv.run_ablation(self.store, p["planId"], confirm=True)
            self.assertEqual(result["status"], "inconclusive")
            self.assertIn("checkpoint differs", result["reason"])
            self.assertEqual(result["budget"]["forwardsUsed"], 0)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch runner")
    def test_deep_two_sites_share_one_allowance(self):
        for limit, status, used in ((4, "budget_exhausted", 3), (6, "completed", 6)):
            p = self.plan(effort="deep", also_layer="concat2", max_forwards=limit)
            result = inv.run_ablation(self.store, p["planId"], confirm=True)
            self.assertEqual(result["status"], status, result)
            self.assertEqual(result["budget"]["forwardsUsed"], used)
            self.assertEqual(len(result["arms"]), used)
            if status == "completed":
                row = result["arms"][-1]
                self.assertEqual(row["arm"], "concat2.zero_decoder")
                self.assertEqual(row, inv.read_evidence(self.store, row["uri"]))
