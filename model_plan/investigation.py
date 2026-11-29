"""Saved branch evidence and opt-in, matched U-Net operand replays."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .store import DIGEST, canonical_bytes, evidence_uri, inspect_capture, load_capture

ARMS = ("baseline", "zero_skip", "zero_decoder")
MERGE = {"concat1": ("up1", "enc1_relu2"), "concat2": ("up2", "enc2_relu2")}


def _link(uri):
    return {"uri": uri, "viewerPath": "/evidence?uri=" + quote(uri, safe="")}


def _edge_uri(digest, edge_id, loss):
    uri = f"model-plan://capture/{digest}/edges/{quote(edge_id, safe='')}"
    return uri + ("?loss=" + quote(loss, safe="") if loss else "")


def _rms(record):
    if not isinstance(record, dict):
        return {"status": "missing"}
    status = record.get("status", "missing")
    if status != "available":
        return {"status": status}
    value = record.get("rms")
    if type(value) not in (float, int) or not math.isfinite(value):
        return {"status": "missing"}
    return {"status": status, "rms": value}


def compare_inputs(store: Path, digest: str, layer: str, loss: str) -> dict:
    capture = load_capture(store, digest)
    selected = inspect_capture(digest, capture, layer, loss)
    nodes = {node["id"]: node for node in capture["nodes"]}
    incoming = sorted((e for e in selected["edges"] if e["target"] == layer),
                      key=lambda e: e["inputIndex"])
    if len(incoming) < 2:
        raise ValueError("Select a layer with at least two recorded input edges.")
    inputs = []
    for edge in incoming:
        source = nodes[edge["source"]]
        inputs.append({
            "source": source["id"], "inputIndex": edge["inputIndex"], "edgeId": edge["id"],
            "shape": selected["node"]["inputShapes"][edge["inputIndex"]],
            "activation": {**_rms(source.get("activation")), **_link(evidence_uri(digest, source["id"]))},
            "gradient": {**_rms(edge.get("gradient")), **_link(_edge_uri(digest, edge["id"], loss))},
        })
    return {"digest": digest, "layer": layer, "loss": loss, "uri": selected["uri"],
            "provenance": capture["provenance"], "inputs": inputs}


def _directory(store, plan_id):
    if not DIGEST.fullmatch(plan_id):
        raise ValueError("Plan ID must be a lowercase SHA-256 digest.")
    return store / "investigations" / plan_id


def _write(path, data):
    raw = canonical_bytes(data)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_plan(store, plan_id):
    directory = _directory(store, plan_id)
    path = directory / "plan.json"
    if not path.is_file():
        raise ValueError(f"Plan not found: {plan_id}. Preview the investigation first.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan_id:
        raise ValueError("Investigation plan digest mismatch.")
    return directory, json.loads(raw)


def read_evidence(store: Path, uri: str) -> dict:
    parsed = urlsplit(uri)
    parts = parsed.path.removeprefix("/").split("/")
    query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
    if (parsed.scheme != "model-plan" or parsed.fragment or set(query) - {"loss"}
            or ("loss" in query and (len(query["loss"]) != 1 or not query["loss"][0]))):
        raise ValueError("Invalid Model Plan evidence URI.")
    loss = query.get("loss", [None])[0]
    if parsed.netloc == "capture":
        capture = load_capture(store, parts[0])
        if len(parts) == 1:
            return inspect_capture(parts[0], capture, loss=loss)
        if len(parts) == 3:
            ident = unquote(parts[2])
            if parts[1] == "layers":
                return inspect_capture(parts[0], capture, ident, loss)
            if parts[1] == "edges":
                edge = next((e for e in capture["edges"] if e["id"] == ident), None)
                if edge is None:
                    raise ValueError(f"Unknown edge: {ident}")
                target = inspect_capture(parts[0], capture, edge["target"], loss)
                row = next(e for e in target["edges"] if e["id"] == ident)
                return {"uri": uri, "digest": parts[0], "edge": row, "loss": target.get("loss")}
    if parsed.netloc == "investigation" and not query:
        directory, plan = _load_plan(store, parts[0])
        if len(parts) == 1 or (len(parts) == 3 and parts[1] == "arms" and parts[2] in plan["arms"]):
            path = directory / "result.json"
            if not path.exists():
                if len(parts) == 1:
                    return {"uri": uri, "planId": parts[0], "status": "planned", **plan}
                raise ValueError("The requested replay arm has not been measured.")
            result = json.loads(path.read_bytes())
            if len(parts) == 1:
                return result
            for arm in result["arms"]:
                if arm["arm"] == parts[2]:
                    return arm
            raise ValueError("The requested replay arm has not been measured.")
    raise ValueError("Unknown Model Plan evidence URI.")


def plan_ablation(store: Path, digest: str, layer: str, loss: str, *, effort="standard",
                  max_forwards=3, gpu_hours=None, checkpoint=None, inputs=None, targets=None, also_layer=None) -> dict:
    """Validate saved evidence and persist a deterministic plan. Never load torch here."""
    if effort not in ("quick", "standard", "deep"):
        raise ValueError("Effort must be quick, standard or deep.")
    if type(max_forwards) is not int or max_forwards < 0:
        raise ValueError("Forward budget must be a nonnegative integer.")
    if gpu_hours is None:
        gpu_hours = 1 if effort == "deep" else 0
    if type(gpu_hours) not in (float, int) or not math.isfinite(gpu_hours) or gpu_hours < 0:
        raise ValueError("GPU-hour budget must be nonnegative and finite.")
    if also_layer is not None and (effort != "deep" or also_layer not in MERGE or also_layer == layer):
        raise ValueError("A second replay layer must be the other U-Net decoder merge at Deep effort.")
    comparison = compare_inputs(store, digest, layer, loss)
    capture = load_capture(store, digest)
    if (capture["kind"] != "model-plan.pytorch-capture" or capture["model"] != "U-Net"
            or layer not in MERGE or loss not in ("cross_entropy", "soft_dice", "bottleneck_energy")
            or [(x["inputIndex"], x["source"]) for x in comparison["inputs"]] != list(enumerate(MERGE[layer]))):
        raise ValueError("Paired replay requires a recorded bundled PyTorch U-Net decoder merge.")
    provenance = comparison["provenance"]
    if any(provenance.get(k) != v for k, v in {"device": "cpu", "mode": "eval", "dtype": "float32"}.items()):
        raise ValueError("Replay requires a captured CPU float32 evaluation run.")
    seed = provenance.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Replay requires the original U-Net seed.")
    files = {}
    for name, given, field, external in [
        ("checkpoint", checkpoint, "weightsSource", "checkpoint"),
        ("inputs", inputs, "inputSource", "tensor_file"),
        ("targets", targets, "targetSource", "tensor_file"),
    ]:
        if provenance.get(field) not in ("generated", external):
            raise ValueError(f"Unknown capture provenance for {name}.")
        if (provenance[field] == external) != (given is not None):
            raise ValueError(f"Replay {name} must match the original capture's {field}.")
        if given is not None:
            files[name] = str(Path(given).expanduser().resolve())
    plan = {"schemaVersion": 1, "digest": digest, "layer": layer, "loss": loss,
            "effort": effort, "device": "cpu", "files": files, "comparison": comparison,
            "arms": list(ARMS), "estimate": {"forwards": 3, "gpuHours": 0},
            "budget": {"maxForwards": max_forwards, "gpuHours": gpu_hours}}
    if also_layer is not None:
        extra = compare_inputs(store, digest, also_layer, loss)
        if [(x["inputIndex"], x["source"]) for x in extra["inputs"]] != list(enumerate(MERGE[also_layer])):
            raise ValueError("Second site is missing the expected U-Net decoder merge operands.")
        plan.update(alsoLayer=also_layer, alsoComparison=extra)
        plan["arms"] += [f"{also_layer}.{arm}" for arm in ARMS]
        plan["estimate"]["forwards"] = 6
    plan_id = hashlib.sha256(canonical_bytes(plan)).hexdigest()
    directory = _directory(store, plan_id)
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / "plan.json", plan)
    return {**plan, "planId": plan_id, "uri": f"model-plan://investigation/{plan_id}", "status": "planned"}


def _replay_setup(plan, capture):
    import torch

    from .capture import _load_batch, _load_file
    from .unet import build_unet

    p = capture["provenance"]
    files = plan["files"]
    image, mask, provenance = _load_batch(files.get("inputs"), files.get("targets"), p["seed"])
    for key in ("inputSha256", "targetSha256"):
        if provenance.get(key) != p.get(key):
            raise ValueError(f"Replay {key} differs from the original capture.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(p["seed"])
        model = build_unet().eval()
    if "checkpoint" in files:
        state, digest = _load_file(files["checkpoint"], "Checkpoint")
        if digest != p.get("checkpointSha256"):
            raise ValueError("Replay checkpoint differs from the original capture.")
        model.load_state_dict(state, strict=True)
    traced = torch.fx.symbolic_trace(model)
    operand_names = list(MERGE[plan["layer"]])
    merge = next(n for n in traced.graph.nodes if n.target is torch.cat and
                 [v.name for v in n.args[0]] == operand_names)
    return traced, merge, image, mask


def _measure(setup, arm, loss):
    import torch
    from torch.nn import functional as F
    traced, merge, image, mask = setup
    outputs = {}

    class Replay(torch.fx.Interpreter):
        def run_node(self, node):
            if node is merge and arm != "baseline":
                args, kwargs = self.fetch_args_kwargs_from_env(node)
                values = list(args[0])
                index = 1 if arm == "zero_skip" else 0
                values[index] = torch.zeros_like(values[index])
                return torch.cat(values, *args[1:], **kwargs)
            value = super().run_node(node)
            if node.target is torch.cat:
                sources = tuple(arg.name for arg in node.args[0])
                for identifier, operands in MERGE.items():
                    if operands == sources:
                        outputs[identifier] = value
            elif node.op in ("call_module", "placeholder"):
                outputs["input" if node.op == "placeholder" else node.name] = value
            return value

    with torch.no_grad():
        logits = Replay(traced).run(image)
        if loss == "cross_entropy":
            objective = F.cross_entropy(logits, mask)
        elif loss == "soft_dice":
            probabilities = logits.softmax(dim=1)
            one_hot = F.one_hot(mask, num_classes=2).movedim(-1, 1)
            dims = (0, 2, 3)
            intersection = (probabilities * one_hot).sum(dim=dims)
            total = probabilities.sum(dim=dims) + one_hot.sum(dim=dims)
            objective = 1 - ((2 * intersection + 1e-6) / (total + 1e-6)).mean()
        else:
            objective = outputs["bottleneck_relu2"].square().mean()
        if not torch.isfinite(logits).all() or not torch.isfinite(objective):
            raise ValueError("Non-finite replay prediction or loss.")
        return logits, objective.item(), outputs


def _baseline_checks(capture, loss_id, loss_value, outputs):
    expected_loss = next(l["value"] for l in capture["losses"] if l["id"] == loss_id)
    checks = [("loss", expected_loss, loss_value)]
    for node in capture["nodes"]:
        key = node["id"]
        if key not in outputs:
            return [{"metric": key, "reason": "layer missing from replay"}]
        if list(outputs[key].shape) != node["outputShape"]:
            return [{"metric": key + ".outputShape", "expected": node["outputShape"],
                     "actual": list(outputs[key].shape)}]
        expected = _rms(node.get("activation"))
        if expected["status"] != "available":
            return [{"metric": f"{node['id']}.activation.rms", "expected": None, "reason": "missing"}]
        value = outputs[key].double().square().mean().sqrt().item()
        checks.append((node["id"] + ".activation.rms", expected["rms"], value))
    return [{"metric": k, "expected": expected, "actual": actual} for k, expected, actual in checks
            if not math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-8)]


@contextmanager
def _execution_lock(directory):
    # SQLite supplies a crash-released process lock across CLI and MCP invocations.
    with closing(sqlite3.connect(directory / "execution.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ValueError("Investigation is already running. Read its evidence URI for progress.") from exc
        yield


def import_bundled_replay(store: Path, digest: str, record_path: Path) -> dict:
    """Register the shipped verification artifact under its replay plan, without executing it."""
    record = json.loads(record_path.read_bytes())
    # This is a loader for one shipped result, not an importer for arbitrary replay JSON.
    shipped_hash = "c0806401144a10ec0057c5b9ba178ca4a640f89fb85fd2d525e4804ff8dae1a5"
    if hashlib.sha256(canonical_bytes(record)).hexdigest() != shipped_hash or record["digest"] != digest:
        raise ValueError("Bundled replay or its capture does not match the shipped verification record.")
    plan = plan_ablation(store, digest, "concat1", "cross_entropy")
    if (record["planId"] != plan["planId"] or record["status"] != "completed"
            or [arm["arm"] for arm in record["arms"]] != plan["arms"]):
        raise ValueError("Bundled replay does not match the current verification plan and arms.")
    directory = _directory(store, plan["planId"])
    with _execution_lock(directory):
        path = directory / "result.json"
        imported = not path.exists()
        if imported:
            _write(path, record)
        else:
            record = json.loads(path.read_bytes())
    return {"planId": plan["planId"], "uri": plan["uri"], "status": record["status"], "imported": imported}


def run_ablation(store: Path, plan_id: str, *, confirm=False) -> dict:
    if confirm is not True:
        raise ValueError("Explicit confirmation is required to execute the matched replay.")
    directory, plan = _load_plan(store, plan_id)
    if plan["effort"] == "quick":
        raise ValueError("Quick is inspection only. Preview a Standard or Deep plan to run probes.")
    with _execution_lock(directory):
        result_file = directory / "result.json"
        if result_file.exists():
            result = json.loads(result_file.read_bytes())
            if result["status"] == "running":
                result.update(status="interrupted", reason="Replay stopped during an earlier attempt. Reserved forwards remain charged.")
                _write(result_file, result)
            return result
        uri = f"model-plan://investigation/{plan_id}"
        result = {"uri": uri, "planId": plan_id, "captureUri": plan["comparison"]["uri"],
                  "digest": plan["digest"], "loss": plan["loss"], "layer": plan["layer"], "arms": [],
                  "budget": {**plan["budget"], "forwardsUsed": 0, "gpuHoursUsed": 0}, "status": "running"}
        if plan["budget"]["maxForwards"] < len(ARMS):
            result.update(status="budget_exhausted", findings=plan["comparison"],
                          nextTest="A baseline and two single-operand interventions need three CPU forwards. Compare their changes in loss and logits.")
            _write(result_file, result)
            return result
        capture = load_capture(store, plan["digest"])
        start = time.monotonic()
        try:
            for layer, comparison in [(plan["layer"], plan["comparison"]), (plan.get("alsoLayer"), plan.get("alsoComparison"))]:
                if layer is None:
                    continue
                remaining = plan["budget"]["maxForwards"] - result["budget"]["forwardsUsed"]
                if remaining < len(ARMS):
                    result.update(status="budget_exhausted", findings=comparison,
                                  nextTest=f"Compare the baseline against zeroing each input of {layer}. "
                                           f"This second merge needs three CPU forwards; {remaining} remain.")
                    break
                try:
                    setup = _replay_setup({**plan, "layer": layer}, capture)
                except (ValueError, OSError, RuntimeError) as exc:
                    result.update(status="inconclusive", reason=f"Replay preparation failed: {exc}",
                                  findings=comparison)
                    break
                _run_triplet(result, result_file, setup, capture, layer, comparison, plan, uri)
                if result["status"] == "inconclusive":
                    break
            else:
                result["status"] = "completed"
        except (ImportError, RuntimeError, TypeError, ValueError, OSError) as exc:
            if not result["budget"]["forwardsUsed"]:
                raise ValueError(f"Replay could not start: {exc}") from exc
            result.update(status="failed", reason=str(exc))
        finally:
            result["budget"]["elapsedSeconds"] = time.monotonic() - start
            if result["status"] != "running":
                _write(result_file, result)
        return result


def _run_triplet(result, result_file, setup, capture, layer, comparison, plan, uri):
    baseline = None
    prefix = "" if layer == plan["layer"] else layer + "."
    for arm in ARMS:
        result["budget"]["forwardsUsed"] += 1
        _write(result_file, result)
        logits, value, outputs = _measure(setup, arm, plan["loss"])
        if arm == "baseline":
            baseline, baseline_loss = logits, value
        delta = (logits.double() - baseline.double()).square().mean().sqrt().item()
        changed = (logits.argmax(1) != baseline.argmax(1)).double().mean().item()
        row = {**_link(uri + "/arms/" + prefix + arm), "arm": prefix + arm, "loss": value,
               "digest": plan["digest"], "layer": layer, "lossId": plan["loss"],
               "lossDelta": value - baseline_loss, "logitDeltaRms": delta,
               "changedPixelFraction": changed, "baselineUri": uri + "/arms/" + prefix + "baseline",
               "captureUri": comparison["uri"]}
        result["arms"].append(row)
        if arm == "baseline":
            mismatch = _baseline_checks(capture, plan["loss"], value, outputs)
            row["baselineCheck"] = "mismatch" if mismatch else "matched"
            if mismatch:
                row["baselineMismatches"] = mismatch
                result.update(status="inconclusive", baselineMismatches=mismatch,
                              reason="Baseline differs from saved evidence; interventions at this merge were skipped.")
                break
