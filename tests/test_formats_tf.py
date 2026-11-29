import json
from zipfile import ZipFile

import pytest

from model_plan.formats_tf import inspect_graphdef, inspect_keras, inspect_savedmodel


def test_graphdef_uses_serialized_shape_and_ports(tmp_path):
    graph_pb2 = pytest.importorskip("tensorflow.core.framework.graph_pb2")
    types_pb2 = pytest.importorskip("tensorflow.core.framework.types_pb2")
    graph = graph_pb2.GraphDef()
    source = graph.node.add(name="input", op="Placeholder")
    source.attr["shape"].shape.dim.add(size=-1)
    source.attr["shape"].shape.dim.add(size=8)
    source.attr["dtype"].type = types_pb2.DT_FLOAT
    graph.node.add(name="split", op="UnknownMultiOutput", input=["input:0"])
    graph.node.add(name="output", op="Custom", input=["split:1", "^input"])
    path = tmp_path / "frozen.pb"
    path.write_bytes(graph.SerializeToString())

    result = inspect_graphdef(path)
    source, split, output = result["nodes"]
    assert result["format"] == "graphdef"
    assert source["outputs"] == [{"name": "input:0", "shape": [None, 8], "dtype": "float32"}]
    assert split["outputs"] == [{"name": "split:1", "shape": None, "dtype": None}]
    assert output["inputs"] == [{"source": "split", "port": 1}, {"source": "input", "port": "^"}]
    assert output["outputs"] == []


def test_savedmodel_preserves_metagraph_and_function_scopes(tmp_path):
    saved_model_pb2 = pytest.importorskip("tensorflow.core.protobuf.saved_model_pb2")
    types_pb2 = pytest.importorskip("tensorflow.core.framework.types_pb2")
    saved_model = saved_model_pb2.SavedModel(saved_model_schema_version=1)
    for tag in ("serve", "train"):
        metagraph = saved_model.meta_graphs.add()
        metagraph.meta_info_def.tags.append(tag)
        graph = metagraph.graph_def
        graph.node.add(name="input", op="Placeholder")
        call = graph.node.add(name="call", op="PartitionedCall", input=["input"])
        call.attr["f"].func.name = "model"
        function = graph.library.function.add()
        function.signature.name = "model"
        function.signature.input_arg.add(name="x", type=types_pb2.DT_FLOAT)
        function.signature.output_arg.add(name="y", type=types_pb2.DT_FLOAT)
        function.node_def.add(name="same", op="Identity", input=["x"])
        function.node_def.add(name="body", op="Identity", input=["same:output:0"])
        function.ret["y"] = "body:output:0"
        signature = metagraph.signature_def["result"].outputs["y"]
        signature.name = "call:0"
        signature.dtype = types_pb2.DT_FLOAT
        signature.tensor_shape.dim.add(size=12)
    path = tmp_path / "saved_model.pb"
    path.write_bytes(saved_model.SerializeToString())

    result = inspect_savedmodel(tmp_path)
    assert result == inspect_savedmodel(path)
    assert [entry["tags"] for entry in result["metagraphs"]] == [["serve"], ["train"]]
    nodes = {node["id"]: node for node in result["nodes"]}
    assert len(nodes) == 10
    call = nodes["metagraph:0:call"]
    assert call["outputs"] == [{"name": "metagraph:0:call:0", "shape": [12], "dtype": "float32"}]
    body = nodes["metagraph:0:function:model:body"]
    assert body["inputs"] == [{"source": "metagraph:0:function:model:same", "port": "output:0"}]
    assert body["outputs"][0]["dtype"] == "float32"


def test_invalid_protobuf_gives_clear_error(tmp_path):
    pytest.importorskip("tensorflow.core.framework.graph_pb2")
    path = tmp_path / "bad.pb"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="Invalid TensorFlow protobuf"):
        inspect_graphdef(path)


def _keras_archive(tmp_path, architecture, config):
    path = tmp_path / "model.keras"
    with ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps({"class_name": architecture, "config": config}))
        archive.writestr("model.weights.h5", "weights are never deserialized")
    return path


def _layer(operation, name, **config):
    return {"class_name": operation, "config": {"name": name, **config}}


def _tensor(name, call=0, port=0, shape=None):
    return {"class_name": "__keras_tensor__",
            "config": {"keras_history": [name, call, port], "shape": shape, "dtype": "float32"}}


def test_keras_functional_nested_args_and_kwargs_with_reused_layer(tmp_path):
    source = _layer("InputLayer", "x", batch_shape=[None, 3], dtype="float32")
    shared = _layer("CustomMultiOutput", "shared")
    shared["inbound_nodes"] = [
        {"args": [_tensor("x", shape=[None, 3])], "kwargs": {}},
        {"args": [_tensor("x", shape=[None, 3])], "kwargs": {}},
    ]
    join = _layer("Merge", "merge")
    join["inbound_nodes"] = [
        {"args": [[_tensor("shared", port=1, shape=[None, 5])]],
         "kwargs": {"other": {"branch": _tensor("shared", call=1, shape=[None, 7])}}}
    ]
    path = _keras_archive(tmp_path, "Functional", {
        "layers": [source, shared, join],
        "input_layers": ["x", 0, 0],
        "output_layers": {"merged": ["merge", 0, 0]},
    })

    result = inspect_keras(path)
    assert result["format"] == "keras"
    first, second, third, merge = result["nodes"]
    assert first["outputs"] == [{"name": "x:0", "shape": [None, 3], "dtype": "float32"}]
    assert [second["id"], third["id"]] == ["shared", "shared:1"]
    assert merge["inputs"] == [{"source": "shared", "port": 1}, {"source": "shared:1", "port": 0}]
    assert second["outputs"] == [{"name": "shared:1", "shape": [None, 5], "dtype": "float32"}]
    assert merge["outputs"] == [{"name": "merge:0", "shape": None, "dtype": None}]


def test_keras_sequential_uses_configured_order(tmp_path):
    layers = [_layer("InputLayer", "x", batch_input_shape=[None, 3], dtype="float32"),
              _layer("Dense", "hidden", units=5),
              _layer("Dense", "output", units=2)]
    path = _keras_archive(tmp_path, "Sequential", {"name": "classifier", "layers": layers})
    first, second, third = inspect_keras(path)["nodes"]
    assert second["inputs"] == [{"source": "x", "port": 0}]
    assert third["inputs"] == [{"source": "hidden", "port": 0}]
    assert first["outputs"][0]["shape"] == [None, 3]
    assert third["outputs"][0]["shape"] is None


def test_keras_rejects_opaque_model(tmp_path):
    path = _keras_archive(tmp_path, "SubclassWithPythonCode", {"name": "custom"})
    with pytest.raises(ValueError, match="no inspectable"):
        inspect_keras(path)


def test_keras_rejects_dangling_history(tmp_path):
    layer = _layer("Dense", "out")
    layer["inbound_nodes"] = [[["missing", 0, 0, {}]]]
    path = _keras_archive(tmp_path, "Model", {
        "layers": [layer], "input_layers": ["missing", 0, 0], "output_layers": ["out", 0, 0],
    })
    with pytest.raises(ValueError, match="Unresolved Keras tensor reference"):
        inspect_keras(path)


def test_keras_nested_functional_output_uses_endpoint_index(tmp_path):
    source = _layer("InputLayer", "x")
    nested = _layer("Functional", "nested", layers=[_layer("InputLayer", "inner")])
    nested["inbound_nodes"] = [{"args": [_tensor("x")], "kwargs": {}}]
    consumer = _layer("Dense", "consume")
    consumer["inbound_nodes"] = [{"args": [_tensor("nested")], "kwargs": {}}]
    path = _keras_archive(tmp_path, "Functional", {
        "layers": [source, nested, consumer],
        "input_layers": ["x", 0, 0],
        "output_layers": {"nested": ["nested", 1, 0], "consumed": ["consume", 0, 0]},
    })

    _, call, tail = inspect_keras(path)["nodes"]
    assert call["inputs"] == [{"source": "x", "port": 0}]
    assert tail["inputs"] == [{"source": "nested", "port": 0}]
