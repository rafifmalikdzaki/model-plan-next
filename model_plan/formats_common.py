"""Inspect static model artifacts without running a forward pass."""

from collections.abc import Mapping
from pathlib import Path
import pickle
import zipfile


def inspect_onnx(path: Path) -> dict:
    try:
        import onnx
    except ImportError as exc:
        raise ValueError("ONNX inspection requires the onnx package.") from exc
    from google.protobuf.message import DecodeError

    try:
        model = onnx.load_model(path, format="protobuf", load_external_data=False)
    except (DecodeError, OSError, ValueError) as exc:
        raise ValueError(f"Could not read ONNX model: {exc}") from exc
    if not model.HasField("graph") or not model.ir_version:
        raise ValueError("The ONNX file does not contain a model graph and IR version.")

    def dtype_name(code):
        if not code:
            return None
        try:
            return onnx.TensorProto.DataType.Name(code).lower()
        except ValueError:
            return None

    def value_metadata(value):
        shape = dtype = None
        if value.type.HasField("tensor_type"):
            tensor = value.type.tensor_type
            dtype = dtype_name(tensor.elem_type)
            if tensor.HasField("shape"):
                shape = []
                for dim in tensor.shape.dim:
                    match dim.WhichOneof("value"):
                        case "dim_value":
                            shape.append(dim.dim_value)
                        case "dim_param":
                            shape.append(dim.dim_param)
                        case _:
                            shape.append(None)
        return {"name": value.name, "shape": shape, "dtype": dtype}

    graph = model.graph
    values = {
        value.name: value_metadata(value)
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    tensors = [
        {"name": tensor.name, "shape": list(tensor.dims), "dtype": dtype_name(tensor.data_type)}
        for tensor in graph.initializer
    ]
    tensors.extend(
        {"name": tensor.values.name, "shape": list(tensor.dims),
         "dtype": dtype_name(tensor.values.data_type)}
        for tensor in graph.sparse_initializer
    )
    initializers = {tensor["name"]: tensor for tensor in tensors}
    values.update(initializers)
    nodes = []
    producers = {}

    def append_node(label, operation, inputs, outputs):
        node_id = f"onnx-{len(nodes)}"
        nodes.append({
            "id": node_id,
            "label": label,
            "operation": operation,
            "inputs": inputs,
            "outputs": outputs,
        })
        return node_id

    def register(name, node_id, port=0):
        if name and name in producers:
            raise ValueError(f"ONNX graph contains multiple producers for {name!r}.")
        if name:
            producers[name] = {"source": node_id, "port": port}

    def output_metadata(name):
        return values.get(name, {"name": name, "shape": None, "dtype": None})

    for value in graph.input:
        register(value.name, append_node(value.name, "Input", [], [output_metadata(value.name)]))
    for tensor in tensors:
        name = tensor["name"]
        if name not in producers:
            register(name, append_node(name, "Initializer", [], [tensor]))
    def input_edges(names):
        try:
            return [{**producers[name], "inputIndex": index} for index, name in enumerate(names) if name]
        except KeyError as exc:
            raise ValueError(f"ONNX graph refers to an undefined value {exc.args[0]!r}.") from exc

    for operator in graph.node:
        operation = f"{operator.domain}::{operator.op_type}" if operator.domain else operator.op_type
        node_id = append_node(
            operator.name or operator.op_type,
            operation,
            input_edges(operator.input),
            [output_metadata(name) for name in operator.output],
        )
        for port, name in enumerate(operator.output):
            register(name, node_id, port)
    for value in graph.output:
        inputs = input_edges([value.name])
        append_node(value.name, "Output", inputs, [output_metadata(value.name)])

    return {
        "framework": "ONNX",
        "format": "onnx",
        "kind": "graph",
        "nodes": nodes,
        "tensors": tensors,
        "notes": ["Only the top-level graph and declared tensor metadata are shown."],
    }


def inspect_torch_weights(path: Path) -> dict:
    try:
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError as exc:
        raise ValueError("PyTorch checkpoint inspection requires torch>=2.6.") from exc
    if torch.__version__ < (2, 6):
        raise ValueError("PyTorch checkpoint inspection requires torch>=2.6.")

    try:
        with path.open("rb") as checkpoint_file:
            if checkpoint_file.read(4) == b"PK\x03\x04":
                checkpoint_file.seek(0)
                with zipfile.ZipFile(checkpoint_file) as archive:
                    if any(name.rsplit("/", 1)[-1] == "constants.pkl" for name in archive.namelist()):
                        raise ValueError("TorchScript archives are unsupported. Use a tensor state_dict.")
            checkpoint_file.seek(0)
            with FakeTensorMode():
                checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    except (OSError, zipfile.BadZipFile, pickle.UnpicklingError, RuntimeError, EOFError,
            TypeError, AttributeError, IndexError, KeyError, NotImplementedError) as exc:
        raise ValueError("Could not read a weights-only PyTorch checkpoint.") from exc

    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict"):
            if isinstance(checkpoint.get(key), Mapping):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, Mapping) or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor)
        for name, tensor in checkpoint.items()
    ):
        raise ValueError("Expected a PyTorch state_dict with string keys and tensor values.")
    tensors = [
        {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
        for name, tensor in sorted(checkpoint.items())
    ]
    return {
        "framework": "PyTorch",
        "format": "torch-weights",
        "kind": "weights",
        "nodes": [],
        "tensors": tensors,
    }


def inspect_safetensors(path: Path) -> dict:
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as exc:
        raise ValueError("Safetensors inspection requires the safetensors package.") from exc

    tensors = []
    try:
        with safe_open(path, framework="numpy") as weights:
            for name in weights.keys():
                tensor = weights.get_slice(name)
                tensors.append({"name": name, "shape": tensor.get_shape(), "dtype": tensor.get_dtype()})
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"Could not read safetensors metadata: {exc}") from exc
    return {
        "framework": "framework-neutral",
        "format": "safetensors",
        "kind": "weights",
        "nodes": [],
        "tensors": tensors,
    }
