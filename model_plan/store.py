"""Immutable capture storage and the read-only evidence API."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

MAX_CAPTURE_BYTES = 64 * 1024 * 1024
DIGEST = re.compile(r"[0-9a-f]{64}")


def default_store() -> Path:
    return Path(os.environ.get("MODEL_PLAN_STORE", ".model-plan/captures")).expanduser()


def evidence_uri(digest: str, layer: str | None = None, loss: str | None = None) -> str:
    uri = f"model-plan://capture/{digest}"
    if layer is not None:
        uri += "/layers/" + quote(layer, safe="")
    if loss is not None:
        uri += "?loss=" + quote(loss, safe="")
    return uri


def canonical_bytes(capture: dict) -> bytes:
    text = json.dumps(capture, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def validate_header(data: dict) -> None:
    if (not isinstance(data, dict) or data.get("kind") not in ("model-plan.pytorch-capture", "model-plan.runtime-capture")
            or data.get("schemaVersion") != 1):
        raise ValueError("Unsupported capture format")
    if data["kind"] == "model-plan.runtime-capture" and not (isinstance(data.get("framework"), str) and data["framework"].strip()):
        raise ValueError("Runtime capture needs a framework name")
    for key in ("nodes", "edges", "losses"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"Invalid capture field: {key}")
    if not data["nodes"] or not isinstance(data.get("model"), str) or not isinstance(data.get("provenance"), dict):
        raise ValueError("Incomplete capture header")
    records = {}
    for field in ("nodes", "edges", "losses"):
        index = {}
        for record in data[field]:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
                raise ValueError(f"Missing {field} identifier")
            if record["id"] in index:
                raise ValueError(f"Duplicate {field} identifier: {record['id']}")
            index[record["id"]] = record
        records[field] = index
    for node in data["nodes"]:
        if not all(isinstance(node.get(key), str) and node[key] for key in ("label", "operation", "stage")):
            raise ValueError(f"Invalid layer metadata: {node['id']}")
        if not isinstance(node.get("inputShapes"), list) or not all(_shape(shape) for shape in node["inputShapes"]) or not _shape(node.get("outputShape")):
            raise ValueError(f"Invalid tensor shapes: {node['id']}")
    for edge in data["edges"]:
        source, target, index = edge.get("source"), edge.get("target"), edge.get("inputIndex")
        if not (isinstance(source, str) and source in records["nodes"] and isinstance(target, str) and target in records["nodes"]
                and type(index) is int and 0 <= index < len(records["nodes"][target]["inputShapes"])):
            raise ValueError(f"Invalid edge endpoints or input index: {edge['id']}")
    for loss in data["losses"]:
        value, root = loss.get("value"), loss.get("root")
        if not (isinstance(loss.get("label"), str) and isinstance(root, str) and root in records["nodes"]
                and type(value) in (int, float) and math.isfinite(value)):
            raise ValueError(f"Invalid scalar loss: {loss['id']}")


def _shape(value) -> bool:
    return isinstance(value, list) and all(type(dim) is int and dim >= 0 for dim in value)


def _gradient(item: dict, loss: str) -> dict:
    gradients = item.get("gradients", {})
    if not isinstance(gradients, dict):
        return {"status": "invalid"}
    return gradients.get(loss, {"status": "missing"})


def load_bytes(store: Path, digest: str) -> bytes:
    if not DIGEST.fullmatch(digest):
        raise ValueError("Capture ID must be a lowercase SHA-256 digest")
    path = store / f"{digest}.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Capture not found: {digest}")
    with path.open("rb") as stream:
        raw = stream.read(MAX_CAPTURE_BYTES + 1)
    if len(raw) > MAX_CAPTURE_BYTES:
        raise ValueError("Capture exceeds the size limit")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Capture digest mismatch: {digest}")
    return raw


def load_capture(store: Path, digest: str) -> dict:
    capture = json.loads(load_bytes(store, digest))
    validate_header(capture)
    return capture


def save_capture(store: Path, capture: dict) -> str:
    validate_header(capture)
    return _store_bytes(store, canonical_bytes(capture))


def _store_bytes(store: Path, raw: bytes) -> str:
    if len(raw) > MAX_CAPTURE_BYTES:
        raise ValueError("Capture exceeds the size limit")
    digest = hashlib.sha256(raw).hexdigest()
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"{digest}.json"
    with tempfile.NamedTemporaryFile(dir=store, prefix=".capture-", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                load_capture(store, digest)
        finally:
            temporary.unlink(missing_ok=True)
    return digest


def header(digest: str, capture: dict) -> dict:
    return {"digest": digest, "model": capture["model"], "uri": evidence_uri(digest),
            "framework": capture.get("framework", "PyTorch"),
            "layerCount": len(capture["nodes"]), "losses": capture["losses"]}


def import_capture_file(store: Path, path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_CAPTURE_BYTES + 1)
    if len(raw) > MAX_CAPTURE_BYTES:
        raise ValueError("Capture exceeds the size limit")
    capture = json.loads(raw.decode("utf-8"))
    validate_header(capture)
    digest = _store_bytes(store, raw)
    return header(digest, capture)


def list_captures(store: Path, *, view: str | None = None) -> dict:
    captures, errors = [], []
    for path in sorted(store.glob("*.json")):
        if not DIGEST.fullmatch(path.stem):
            continue
        try:
            capture = load_capture(store, path.stem)
            if view is None or capture["provenance"].get("view") == view:
                captures.append(header(path.stem, capture))
        except (ValueError, OSError) as exc:
            errors.append({"digest": path.stem, "error": str(exc)})
    return {"captures": captures, "errors": errors}


def inspect_capture(digest: str, capture: dict, layer: str | None = None, loss: str | None = None) -> dict:
    summary = header(digest, capture)
    selected_loss = None
    if loss is not None:
        selected_loss = next((item for item in capture["losses"] if item["id"] == loss), None)
        if selected_loss is None:
            raise ValueError(f"Unknown loss: {loss}")
    summary["uri"] = evidence_uri(digest, layer, loss)
    if selected_loss is not None:
        summary["loss"] = selected_loss
    if layer is not None:
        node = next((item for item in capture["nodes"] if item["id"] == layer), None)
        if node is None:
            raise ValueError(f"Unknown layer: {layer}")
        summary["node"] = node
        if loss is not None:
            summary["gradient"] = _gradient(node, loss)
        edges = [item for item in capture["edges"] if layer in (item["source"], item["target"])]
    else:
        summary["provenance"] = capture["provenance"]
        summary["nodes"] = []
        for item in capture["nodes"]:
            compact = {key: item[key] for key in ("id", "label", "operation", "stage", "inputShapes", "outputShape")}
            if loss is not None:
                compact["gradient"] = _gradient(item, loss)
            summary["nodes"].append(compact)
        edges = capture["edges"]
    summary["edges"] = []
    for item in edges:
        edge = {key: item[key] for key in ("id", "source", "target", "inputIndex")}
        if loss is not None:
            edge["gradient"] = _gradient(item, loss)
        summary["edges"].append(edge)
    return summary


class _ReportData(HTMLParser):
    """Read only the inert JSON element written by the report exporter."""

    def __init__(self) -> None:
        super().__init__()
        self.inside = False
        self.records = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script" and attributes.get("id") == "capture-data" and attributes.get("type") == "application/json":
            self.inside = True
            self.records += 1

    def handle_data(self, data):
        if self.inside:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside = False


def import_report(store: Path, report: Path) -> dict:
    with report.open("rb") as stream:
        raw = stream.read(MAX_CAPTURE_BYTES + 1)
    if len(raw) > MAX_CAPTURE_BYTES:
        raise ValueError("Report exceeds the size limit")
    parser = _ReportData()
    parser.feed(raw.decode("utf-8"))
    parser.close()
    if parser.records != 1:
        raise ValueError("Expected one embedded Model Plan capture")
    envelope = json.loads("".join(parser.parts))
    if not isinstance(envelope, dict):
        raise ValueError("This report contains no saved capture")
    if "captureJSON" in envelope:
        serialized = envelope["captureJSON"]
        if not isinstance(serialized, str):
            raise ValueError("Invalid embedded capture payload")
        raw_capture = serialized.encode("utf-8")
        capture = json.loads(raw_capture)
    else:
        capture = envelope.get("capture")
        raw_capture = canonical_bytes(capture)
    validate_header(capture)
    digest = hashlib.sha256(raw_capture).hexdigest()
    if envelope.get("digest") != digest:
        raise ValueError("The embedded capture does not match its digest")
    _store_bytes(store, raw_capture)
    return header(digest, capture)
