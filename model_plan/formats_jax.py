"""Static readers for StableHLO, JAX exports, and Flax MessagePack weights."""

from pathlib import Path
from typing import Any


def _mlir_bindings():
    try:
        # OpenXLA's JAX tutorial uses this context to register JAX's dialects.
        from jax._src.interpreters.mlir import make_ir_context
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import stablehlo
    except ImportError as exc:
        raise ValueError(
            "StableHLO inspection requires JAX. Install it with `pip install 'jax>=0.4.38'`."
        ) from exc
    return ir, stablehlo, make_ir_context


def _mlir_isinstance(value, cls):
    predicate = getattr(cls, "isinstance", None)
    return predicate(value) if predicate else isinstance(value, cls)


def _tensor_type(value_type, ir):
    if _mlir_isinstance(value_type, ir.RankedTensorType):
        tensor = ir.RankedTensorType(value_type)
        shape = [None if ir.ShapedType.is_dynamic_size(size) else size for size in tensor.shape]
        return shape, str(tensor.element_type)
    if _mlir_isinstance(value_type, ir.UnrankedTensorType):
        return None, str(ir.UnrankedTensorType(value_type).element_type)
    return None, str(value_type)


def _stablehlo_graph(module, ir):
    nodes = []
    sources = {}
    pending_operands = []
    block_ids = {}

    def add_node(operation, label, results, scope, block=None):
        node_id = f"n{len(nodes)}"
        outputs = []
        for port, value in enumerate(results):
            shape, dtype = _tensor_type(value.type, ir)
            outputs.append({"name": f"{node_id}:{port}", "shape": shape, "dtype": dtype})
            sources[value] = {"source": node_id, "port": port}
        node = {
            "id": node_id,
            "label": label,
            "operation": operation,
            "inputs": [],
            "outputs": outputs,
            "scope": scope,
        }
        if block is not None:
            node["block"] = block
        nodes.append(node)
        return node

    def walk_region(region, scope, region_index):
        for block_index, block in enumerate(region.blocks):
            block_ids[block] = f"{scope}/region{region_index}/block{block_index}"
        for block in region.blocks:
            block_id = block_ids[block]
            for index, value in enumerate(block.arguments):
                add_node("argument", f"arg{index}", [value], scope, block_id)
            for view in block.operations:
                op = view.operation
                symbol = op.attributes["sym_name"] if "sym_name" in op.attributes else None
                if symbol is not None and _mlir_isinstance(symbol, ir.StringAttr):
                    symbol_name = ir.StringAttr(symbol).value
                    label = f"{op.name} @{symbol_name}"
                    child_scope = f"{scope}/@{symbol_name}"
                else:
                    label = op.name
                    child_scope = None
                node = add_node(op.name, label, op.results, scope, block_id)
                if "callee" in op.attributes:
                    node["callee"] = str(op.attributes["callee"])
                pending_operands.append((node, op))
                for index, nested_region in enumerate(op.regions):
                    walk_region(nested_region, child_scope or f"{scope}/{node['id']}", index)

    for index, region in enumerate(module.operation.regions):
        walk_region(region, "module", index)
    for node, op in pending_operands:
        node["inputs"] = [sources[value] for value in op.operands]
        if op.successors:
            node["successors"] = [block_ids[block] for block in op.successors]

    operations = {node["operation"] for node in nodes}
    has_stablehlo = any(name.startswith("stablehlo.") for name in operations)
    is_passthrough = "func.func" in operations and operations <= {
        "func.func", "func.call", "func.return", "argument"
    }
    if not (has_stablehlo or is_passthrough):
        raise ValueError("The MLIR module contains no StableHLO graph.")
    return nodes


def _parse_stablehlo(data):
    ir, stablehlo, make_ir_context = _mlir_bindings()
    try:
        with make_ir_context() as context:
            if data.startswith(b"ML\xefR") and b"StableHLO_v" in data[:256]:
                module = stablehlo.deserialize_portable_artifact(context, data)
            else:
                module = ir.Module.parse(data, context=context)
            if not module.operation.verify():
                raise ValueError("MLIR verification failed.")
            return _stablehlo_graph(module, ir)
    except (ir.MLIRError, KeyError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not inspect StableHLO MLIR: {exc}") from exc


def inspect_stablehlo(path: Path) -> dict[str, Any]:
    """Read textual StableHLO MLIR, MLIR bytecode, or StableHLO portable bytecode."""
    return {
        "framework": "JAX",
        "format": "stablehlo",
        "kind": "graph",
        "nodes": _parse_stablehlo(path.read_bytes()),
        "tensors": [],
    }


def _export_tensors(artifact, direction, prefix, schema, byte_count):
    """Read shapes directly from the schema, including serialized symbolic expressions."""
    indexed_length = getattr(artifact, f"{direction}AvalsIdxsLength", lambda: 0)()
    if indexed_length:
        length = indexed_length
        index_at = getattr(artifact, f"{direction}AvalsIdxs")

        def get_aval(index):
            aval_index = index_at(index)
            if not 0 <= aval_index < artifact.UniqueAvalsLength():
                raise ValueError("JAX export references a missing abstract value.")
            return artifact.UniqueAvals(aval_index)
    else:
        length = getattr(artifact, f"{direction}AvalsLength")()
        get_aval = getattr(artifact, f"{direction}Avals")

    dtype_names = {value: name for name, value in vars(schema.DType).items() if isinstance(value, int)}
    tensors = []
    for index in range(_checked_vector_length(length, byte_count)):
        aval = get_aval(index)
        rank = _checked_vector_length(aval.ShapeLength(), byte_count)
        dims = [aval.Shape(axis).decode("utf-8") for axis in range(rank)]
        tensors.append({
            "name": f"{prefix}{index}",
            "shape": [int(dim) if dim.isdecimal() else dim for dim in dims],
            "dtype": dtype_names.get(aval.Dtype()),
        })
    return tensors


def _checked_vector_length(length, byte_count):
    if not 0 <= length <= byte_count // 4:
        raise ValueError("JAX export contains a truncated vector.")
    return length


def inspect_jax_export(path: Path) -> dict[str, Any]:
    """Read graph and signature fields without deserializing effects or PyTrees."""
    try:
        # The public deserializer also reconstructs PyTrees through user registrations.
        # The generated accessors let us inspect just the artifact's data fields.
        from jax._src.export import serialization_generated as schema
    except ImportError as exc:
        raise ValueError(
            "JAX export inspection requires JAX and FlatBuffers. "
            "Install them with `pip install 'jax>=0.4.38' flatbuffers`."
        ) from exc

    data = path.read_bytes()
    try:
        artifact = schema.Exported.GetRootAsExported(data)
        function = artifact.FunctionName().decode("utf-8")
        if not artifact.MlirModuleSerializedLength():
            raise ValueError("JAX export contains no StableHLO module.")
        nodes = _parse_stablehlo(artifact.MlirModuleSerializedAsNumpy().tobytes())
        signature = {
            "inputs": _export_tensors(artifact, "In", "arg", schema, len(data)),
            "outputs": _export_tensors(artifact, "Out", "result", schema, len(data)),
        }
    except Exception as exc:
        raise ValueError(f"Could not inspect the serialized JAX export: {exc}") from exc

    return {
        "framework": "JAX",
        "format": "jax-export",
        "kind": "graph",
        "nodes": nodes,
        "tensors": [],
        "signature": signature,
        "function": function,
    }


def _tree_tensors(tree, is_tensor):
    tensors = []

    def collect(value, parts=()):
        if isinstance(value, dict):
            for key, child in value.items():
                name = str(key).replace("~", "~0").replace("/", "~1")
                collect(child, (*parts, name))
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                collect(child, (*parts, str(index)))
        elif is_tensor(value):
            tensors.append({
                "name": "/".join(parts) if parts else "value",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            })

    collect(tree)
    return tensors


def inspect_flax(path: Path) -> dict[str, Any]:
    """Read array names, shapes, and dtypes from a Flax MessagePack state dict."""
    try:
        import numpy as np
        from flax import serialization
    except ImportError as exc:
        raise ValueError(
            "Flax MessagePack inspection requires Flax. "
            "Install it with `pip install 'flax>=0.10.2'`."
        ) from exc

    data = path.read_bytes()
    try:
        tensors = _tree_tensors(
            serialization.msgpack_restore(data),
            lambda value: isinstance(value, (np.ndarray, np.generic)),
        )
    except Exception as exc:
        raise ValueError(f"Could not read the Flax MessagePack checkpoint: {exc}") from exc
    if not tensors:
        raise ValueError("The Flax MessagePack checkpoint contains no array leaves.")

    return {
        "framework": "Flax",
        "format": "flax-msgpack",
        "kind": "weights",
        "nodes": [],
        "tensors": tensors,
        "notes": ["Flax MessagePack stores a state dict with tensors and metadata."],
    }


def inspect_orbax(path: Path) -> dict[str, Any]:
    """Read array metadata from an Orbax PyTree checkpoint directory."""
    try:
        from orbax.checkpoint import v1
    except ImportError as exc:
        raise ValueError(
            "Orbax checkpoint inspection requires Orbax. "
            "Install it with `pip install 'orbax-checkpoint>=0.12.12'`."
        ) from exc

    if not path.is_dir():
        raise ValueError("Orbax inspection requires a PyTree checkpoint directory.")
    try:
        metadata = v1.metadata(path.resolve()).metadata
        tree = getattr(metadata, "pytree", metadata)
        tensors = _tree_tensors(
            tree,
            lambda value: getattr(value, "shape", None) is not None
            and getattr(value, "dtype", None) is not None,
        )
    except Exception as exc:
        raise ValueError(f"Could not read the Orbax PyTree checkpoint metadata: {exc}") from exc
    if not tensors:
        raise ValueError("The Orbax PyTree checkpoint metadata contains no array leaves.")

    return {
        "framework": "Orbax",
        "format": "orbax",
        "kind": "weights",
        "nodes": [],
        "tensors": tensors,
    }
