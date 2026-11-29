"""Inspect TensorFlow protobufs and Keras configuration without loading a model."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError


def _descriptor(framework, format_name, nodes, notes):
    return {
        "framework": framework,
        "format": format_name,
        "kind": "graph",
        "nodes": nodes,
        "tensors": [],
        "notes": notes,
    }


def _parse_tf(path, savedmodel):
    try:
        from google.protobuf.message import DecodeError
        from tensorflow.core.framework.types_pb2 import DataType
        if savedmodel:
            from tensorflow.core.protobuf.saved_model_pb2 import SavedModel
            message = SavedModel()
        else:
            from tensorflow.core.framework.graph_pb2 import GraphDef
            message = GraphDef()
    except ImportError as exc:
        raise ValueError(
            "TensorFlow protobuf inspection requires model-plan[tensorflow]."
        ) from exc

    try:
        message.ParseFromString(path.read_bytes())
    except DecodeError as exc:
        raise ValueError(f"Invalid TensorFlow protobuf: {path}") from exc
    return message, DataType


def _dtype(enum, value):
    try:
        name = enum.Name(value)
    except ValueError:
        return None
    name = name.removeprefix("DT_").lower()
    base, separator, reference = name.partition("_ref")
    base = {"half": "float16", "float": "float32", "double": "float64"}.get(base, base)
    return base + separator + reference if base != "invalid" else None


def _tf_shape(shape):
    if shape.unknown_rank:
        return None
    return [dim.size if dim.size >= 0 else None for dim in shape.dim]


def _node(identifier, label, operation, inputs=None):
    return {
        "id": identifier,
        "label": label,
        "operation": operation,
        "inputs": inputs if inputs is not None else [],
        "outputs": [],
    }


def _output_metadata(outputs, port, name, shape=None, dtype=None):
    output = outputs.setdefault(port, {"name": name, "shape": None, "dtype": None})
    if shape is not None:
        output["shape"] = shape
    if dtype is not None:
        output["dtype"] = dtype


def _tf_reference(reference):
    if reference.startswith("^"):
        return reference[1:], None, True
    name, separator, port = reference.partition(":")
    if not separator:
        return name, 0, False
    return name, int(port) if port.isdecimal() else port, False


def _tf_output_attrs(node, enum):
    """Read serialized output metadata with unambiguous semantics."""
    shapes = []
    dtypes = []
    attrs = node.attr
    if "_output_shapes" in attrs:
        shapes = [_tf_shape(shape) for shape in attrs["_output_shapes"].list.shape]
    for attr in ("Tout", "output_types"):
        if attr in attrs and attrs[attr].list.type:
            dtypes = [_dtype(enum, value) for value in attrs[attr].list.type]
            break
    if node.op == "Const" and "value" in attrs and attrs["value"].HasField("tensor"):
        tensor = attrs["value"].tensor
        if not shapes and tensor.HasField("tensor_shape"):
            shapes = [_tf_shape(tensor.tensor_shape)]
        dtypes = [_dtype(enum, tensor.dtype)]
    if node.op in ("Placeholder", "PlaceholderV2", "PlaceholderWithDefault"):
        if not shapes and "shape" in attrs and attrs["shape"].HasField("shape"):
            shapes = [_tf_shape(attrs["shape"].shape)]
        dtypes = [_dtype(enum, attrs["dtype"].type)] if "dtype" in attrs else []
    if node.op == "Identity" and "T" in attrs:
        dtypes = [_dtype(enum, attrs["T"].type)]
    return shapes, dtypes


def _tf_scope(definitions, prefix, enum, *, function=None, signatures=(), functions=None):
    nodes = {}
    outputs = {}
    if function is not None:
        for index, argument in enumerate(function.signature.input_arg):
            name = argument.name
            if not name or name in nodes or ":" in name:
                raise ValueError(f"Invalid TensorFlow function argument {name!r}.")
            nodes[name] = _node(prefix + name, name, "FunctionInput")
            shape = None
            if index in function.arg_attr:
                attrs = function.arg_attr[index].attr
                if "_output_shapes" in attrs and attrs["_output_shapes"].list.shape:
                    shape = _tf_shape(attrs["_output_shapes"].list.shape[0])
            outputs[name] = {}
            _output_metadata(outputs[name], 0, f"{prefix}{name}:0", shape,
                             _dtype(enum, argument.type))
    for definition in definitions:
        name = definition.name
        if not name or not definition.op or name in nodes or ":" in name:
            raise ValueError(f"Invalid or duplicate TensorFlow operation {name!r}.")
        nodes[name] = _node(prefix + name, name, definition.op)
        callee = definition.op
        if "f" in definition.attr and definition.attr["f"].HasField("func"):
            callee = definition.attr["f"].func.name
        if functions is not None and callee in functions:
            nodes[name]["function"] = callee
        outputs[name] = {}

    def record(reference, shape=None, dtype=None):
        source, port, control = _tf_reference(reference)
        if source not in nodes:
            raise ValueError(f"Unresolved TensorFlow input or signature {reference!r}.")
        # Some FunctionDef inputs use named output groups such as "output:0".
        if not control:
            _output_metadata(outputs[source], port, f"{prefix}{source}:{port}", shape, dtype)
        edge = {"source": prefix + source}
        if control:
            edge["port"] = "^"
        elif ":" in reference:
            edge["port"] = port
        return edge

    for definition in definitions:
        nodes[definition.name]["inputs"] = [record(ref) for ref in definition.input]

    if function is not None:
        for argument in function.signature.output_arg:
            if argument.name in function.ret:
                record(function.ret[argument.name], dtype=_dtype(enum, argument.type))
        for reference in function.control_ret.values():
            record("^" + reference)
    for signature in signatures:
        for entries in (signature.inputs, signature.outputs):
            for info in entries.values():
                # SavedModel init signatures can name an operation, with no tensor port.
                if info.WhichOneof("encoding") == "name" and ":" in info.name:
                    shape = _tf_shape(info.tensor_shape) if info.HasField("tensor_shape") else None
                    record(info.name, shape, _dtype(enum, info.dtype))

    for definition in definitions:
        by_port = outputs[definition.name]
        shapes, dtypes = _tf_output_attrs(definition, enum)
        for index in range(max(len(shapes), len(dtypes))):
            port = index
            if (function is not None and index == 0 and definition.op in ("Identity", "Const")
                    and "output:0" in by_port):
                port = "output:0"
            existing = by_port.get(port, {})
            shape = shapes[index] if index < len(shapes) and existing.get("shape") is None else None
            dtype = dtypes[index] if index < len(dtypes) and existing.get("dtype") is None else None
            _output_metadata(by_port, port, f"{prefix}{definition.name}:{port}", shape, dtype)

    for name, node in nodes.items():
        node["outputs"] = list(outputs[name].values())
    return list(nodes.values())


def _tf_graph(graph, prefix, enum, signatures=()):
    functions = set()
    for function in graph.library.function:
        name = function.signature.name
        if not name or name in functions or ":" in name:
            raise ValueError(f"Invalid or duplicate TensorFlow function {name!r}.")
        functions.add(name)
    nodes = _tf_scope(graph.node, prefix, enum, signatures=signatures, functions=functions)
    for function in graph.library.function:
        name = function.signature.name
        nodes.extend(_tf_scope(function.node_def, f"{prefix}function:{name}:", enum,
                               function=function, functions=functions))
    return nodes


def inspect_savedmodel(path: Path):
    """Read a SavedModel's MetaGraphDefs, signature metadata and function library."""
    if path.is_dir():
        path = path / "saved_model.pb"
        if not path.is_file():
            raise ValueError(f"SavedModel directory has no saved_model.pb: {path.parent}")
    model, enum = _parse_tf(path, savedmodel=True)
    if not model.meta_graphs:
        raise ValueError("TensorFlow SavedModel has no MetaGraphDefs.")

    nodes = []
    graphs = []
    for index, meta_graph in enumerate(model.meta_graphs):
        if not meta_graph.HasField("graph_def"):
            raise ValueError("TensorFlow SavedModel MetaGraphDef has no GraphDef.")
        prefix = f"metagraph:{index}:" if len(model.meta_graphs) > 1 else ""
        graphs.append({"tags": list(meta_graph.meta_info_def.tags),
                       "signatures": sorted(meta_graph.signature_def), "prefix": prefix})
        nodes.extend(_tf_graph(meta_graph.graph_def, prefix, enum,
                               meta_graph.signature_def.values()))
    if not nodes:
        raise ValueError("TensorFlow SavedModel has no graph operations.")
    desc = _descriptor("tensorflow", "savedmodel", nodes, [
        "Read operations and function definitions from saved_model.pb.",
        "Function definitions are shown in their own scopes; variable checkpoint files are not read.",
    ])
    desc["metagraphs"] = graphs
    return desc


def inspect_graphdef(path: Path):
    """Read an exported binary GraphDef without importing it into a TensorFlow graph."""
    graph, enum = _parse_tf(path, savedmodel=False)
    nodes = _tf_graph(graph, "", enum)
    if not nodes:
        raise ValueError("TensorFlow GraphDef has no graph operations.")
    return _descriptor("tensorflow", "graphdef", nodes, [
        "Read serialized operation definitions. Output metadata is limited to serialized information.",
    ])


_KERAS_CONFIG_MAX_BYTES = 64 * 1024 * 1024


def _read_keras_config(path):
    try:
        with ZipFile(path) as archive:
            configs = [entry for entry in archive.infolist() if entry.filename == "config.json"]
            if len(configs) != 1:
                raise ValueError("Keras archive must contain exactly one config.json.")
            if configs[0].file_size > _KERAS_CONFIG_MAX_BYTES:
                raise ValueError("Keras config.json exceeds the 64 MiB inspection limit.")
            return json.loads(archive.read(configs[0]))
    except (BadZipFile, CompressionError, RuntimeError, NotImplementedError, UnicodeError,
            json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Invalid or unsupported Keras archive: {path}") from exc


def _keras_shape(value):
    if isinstance(value, list) and all(
        item is None or type(item) in (int, str) for item in value
    ):
        return value
    return None


def _keras_references(value, legacy=False):
    """Yield tensor histories nested in serialized Keras args and kwargs."""
    if isinstance(value, dict):
        if value.get("class_name") == "__keras_tensor__":
            config = value.get("config")
            if not isinstance(config, dict):
                raise ValueError("Invalid serialized Keras tensor.")
            yield config.get("keras_history"), config
        else:
            for entry in value.values():
                yield from _keras_references(entry, legacy)
    elif isinstance(value, list):
        if legacy and len(value) in (3, 4) and isinstance(value[0], str) and type(value[1]) is int:
            yield value[:3], {}
            if len(value) == 4:
                yield from _keras_references(value[3], legacy=False)
        else:
            for entry in value:
                yield from _keras_references(entry, legacy)


def _keras_graph(layers, sequential, config):
    nodes = {}
    outputs = {}
    calls = []
    nested_functional = set()
    preceding = None
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("Invalid Keras layer configuration.")
        operation = layer.get("class_name")
        layer_config = layer.get("config")
        if not isinstance(layer_config, dict):
            # Older Sequential configurations can nest lists of serialized layers.
            if operation != "Sequential" or not isinstance(layer_config, list):
                raise ValueError("Invalid Keras layer configuration.")
            layer_config = {}
        name = layer.get("name") or layer_config.get("name")
        if not isinstance(name, str) or not name or not isinstance(operation, str) or not operation:
            raise ValueError("Keras layer config is missing a name or class_name.")
        if operation in ("Functional", "Model") and "layers" in layer_config:
            nested_functional.add(name)
        inbound = layer.get("inbound_nodes", [])
        if not isinstance(inbound, list):
            raise ValueError(f"Invalid inbound_nodes for Keras layer {name!r}.")
        inbound = [None] if sequential else inbound or [None]
        for index, call in enumerate(inbound):
            key = name, index
            if key in nodes:
                raise ValueError(f"Duplicate Keras layer name {name!r}.")
            identifier = name if index == 0 else f"{name}:{index}"
            label = name if index == 0 else f"{name} ({index + 1})"
            inputs = []
            if sequential and preceding is not None and operation != "InputLayer":
                inputs.append({"source": preceding, "port": 0})
            nodes[key] = _node(identifier, label, operation, inputs)
            outputs[key] = {}
            if operation == "InputLayer":
                shape = layer_config.get("batch_shape", layer_config.get("batch_input_shape"))
                dtype = layer_config.get("dtype")
                _output_metadata(outputs[key], 0, f"{identifier}:0", _keras_shape(shape),
                                 dtype if isinstance(dtype, str) else None)
            else:
                calls.append((key, call))
            preceding = identifier

    if len({node["id"] for node in nodes.values()}) != len(nodes):
        raise ValueError("Keras operation IDs collide with reused layer call IDs.")

    def resolve(reference, metadata, *, model_endpoint=False, legacy_call=False):
        if (not isinstance(reference, list) or len(reference) != 3
                or not isinstance(reference[0], str) or type(reference[1]) is not int
                or type(reference[2]) is not int or min(reference[1:]) < 0):
            raise ValueError(f"Invalid Keras tensor reference {reference!r}.")
        name, index, port = reference
        # Keras indexes nested Functional endpoints after an internal graph node.
        if name in nested_functional and (model_endpoint or legacy_call):
            index -= 1
        key = name, index
        if key not in nodes:
            raise ValueError(f"Unresolved Keras tensor reference {reference!r}.")
        source = nodes[key]["id"]
        dtype = metadata.get("dtype")
        _output_metadata(outputs[key], port, f"{source}:{port}",
                         _keras_shape(metadata.get("shape")), dtype if isinstance(dtype, str) else None)
        return {"source": source, "port": port}

    if sequential:
        # The preceding/final tensor exists by Sequential's ordered layer contract.
        for key, node in nodes.items():
            _output_metadata(outputs[key], 0, f"{node['id']}:0")
    else:
        for key, call in calls:
            if call is None:
                continue
            if not isinstance(call, (dict, list)):
                raise ValueError("Invalid serialized Keras inbound node.")
            legacy = isinstance(call, list)
            nodes[key]["inputs"] = [
                resolve(ref, metadata, legacy_call=legacy)
                for ref, metadata in _keras_references(call, legacy=legacy)
            ]
        for field in ("input_layers", "output_layers"):
            references = list(_keras_references(config.get(field), legacy=True))
            if not references:
                raise ValueError(f"Functional Keras configuration has no {field}.")
            for ref, metadata in references:
                resolve(ref, metadata, model_endpoint=True)

    for key, node in nodes.items():
        node["outputs"] = [outputs[key][port] for port in sorted(outputs[key])]
    return list(nodes.values())


def inspect_keras(path: Path):
    """Read a Keras archive's architecture via config.json alone."""
    root = _read_keras_config(path)
    if not isinstance(root, dict):
        raise ValueError("Invalid Keras model configuration.")
    architecture = root.get("class_name")
    sequential = architecture == "Sequential"
    config = root.get("config")
    if isinstance(config, list) and sequential:
        config = {"layers": config}
    layers = config.get("layers") if isinstance(config, dict) else None
    if architecture not in ("Sequential", "Functional", "Model") or not layers:
        raise ValueError("Keras archive has no inspectable Functional or Sequential configuration.")
    if not isinstance(layers, list):
        raise ValueError("Invalid Keras layers configuration.")
    try:
        nodes = _keras_graph(layers, sequential, config)
    except RecursionError as exc:
        raise ValueError("Keras configuration nesting exceeds the inspection limit.") from exc
    return _descriptor("keras", "keras", nodes, [
        "Read outer architecture and serialized tensor metadata from config.json.",
        "Nested models and custom layers appear as operations. Weights are not read.",
    ])
