"""Read the structure and tensor metadata declared in saved model files."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .store import canonical_bytes


@dataclass(frozen=True)
class Format:
    name: str
    framework: str
    extensions: tuple[str, ...]
    kind: str
    module: str
    reader: str


FORMATS = {
    item.name: item for item in (
        Format("stablehlo", "JAX / StableHLO", (".mlir", ".mlirbc", ".stablehlo"), "graph", "formats_jax", "inspect_stablehlo"),
        Format("jax-export", "JAX", (".jax", ".jaxexport"), "graph", "formats_jax", "inspect_jax_export"),
        Format("flax", "Flax", (".msgpack", ".flax"), "weights", "formats_jax", "inspect_flax"),
        Format("orbax", "Orbax", (), "weights", "formats_jax", "inspect_orbax"),
        Format("savedmodel", "TensorFlow", (), "graph", "formats_tf", "inspect_savedmodel"),
        Format("graphdef", "TensorFlow", (".pb",), "graph", "formats_tf", "inspect_graphdef"),
        Format("keras", "Keras", (".keras",), "graph", "formats_tf", "inspect_keras"),
        Format("onnx", "ONNX", (".onnx",), "graph", "formats_common", "inspect_onnx"),
        Format("torch-weights", "PyTorch", (".pt", ".pth"), "weights", "formats_common", "inspect_torch_weights"),
        Format("safetensors", "Safetensors", (".safetensors",), "weights", "formats_common", "inspect_safetensors"),
    )
}


def list_formats() -> list[dict]:
    directories = {"savedmodel": ["saved_model.pb"], "orbax": ["orbax.checkpoint", "_METADATA"]}
    result = []
    for f in FORMATS.values():
        row = {"id": f.name, "framework": f.framework, "extensions": list(f.extensions), "kind": f.kind}
        if f.name in directories:
            row.update(directory=True, markers=directories[f.name])
        result.append(row)
    return result


def detect_format(path: Path) -> str:
    if path.is_dir():
        if (path / "saved_model.pb").is_file():
            return "savedmodel"
        if any((path / marker).is_file() for marker in ("orbax.checkpoint", "_METADATA")):
            return "orbax"
    elif path.name.lower() == "saved_model.pb":
        return "savedmodel"
    else:
        for item in FORMATS.values():
            if path.suffix.lower() in item.extensions:
                return item.name
    raise ValueError(f"Unknown model format for {path.name!r}. Use --format to select a reader, or run 'model-plan formats'.")


def inspect_model_file(path: Path, format_id: str | None = None) -> dict:
    path = path.expanduser()
    if not path.exists():
        raise ValueError(f"Model file does not exist: {path}")
    format_id = format_id or detect_format(path)
    if format_id not in FORMATS:
        raise ValueError(f"Unknown model format: {format_id}")
    spec = FORMATS[format_id]
    if path.is_dir() and format_id not in ("savedmodel", "orbax"):
        raise ValueError(f"The {format_id} reader expects a file")
    reader = getattr(import_module("." + spec.module, __package__), spec.reader)
    record = reader(path)
    # The digest identifies the displayed metadata, not external tensor bytes.
    digest = hashlib.sha256(canonical_bytes(record)).hexdigest()
    return {**record, "schema": "model-plan.model-file/1", "filename": path.name,
            "reader": format_id, "metadataSha256": digest, "measurements": "not_recorded"}


def select_metadata(record: dict, node: str | None = None, tensor: str | None = None,
                    summary: bool = False) -> dict:
    if node is None and tensor is None and not summary:
        return record
    if sum((node is not None, tensor is not None, summary)) > 1:
        raise ValueError("Choose one node, one tensor, or the summary")
    result = {k: v for k, v in record.items() if k not in ("nodes", "tensors")}
    result.update(nodeCount=len(record["nodes"]), tensorCount=len(record["tensors"]))
    if summary:
        return result
    if node is not None:
        for item in record["nodes"]:
            if item["id"] == node:
                result["node"] = item
                result["consumers"] = [n["id"] for n in record["nodes"]
                                       if any(edge["source"] == node for edge in n["inputs"])]
                return result
        raise ValueError(f"Unknown graph node: {node}")
    for item in record["tensors"]:
        if item["name"] == tensor:
            return {**result, "tensor": item}
    raise ValueError(f"Unknown tensor: {tensor}")
