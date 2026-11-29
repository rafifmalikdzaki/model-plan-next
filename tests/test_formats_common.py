from pathlib import Path
import zipfile

import pytest

from model_plan.formats_common import inspect_onnx, inspect_safetensors, inspect_torch_weights


def test_onnx_tracks_output_ports_and_skips_external_data(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    tensor = onnx.TensorProto.FLOAT
    helper = onnx.helper
    source = helper.make_tensor_value_info("source", tensor, ["batch", 4])
    right = helper.make_tensor_value_info("right", tensor, ["batch", 2])
    result = helper.make_tensor_value_info("result", tensor, ["batch", 2])
    weight = helper.make_tensor("weight", tensor, [1], [0.0])
    weight.ClearField("float_data")
    weight.raw_data = bytes(4)
    onnx.external_data_helper.set_external_data(weight, "never-open.bin", offset=0, length=4)
    weight.ClearField("raw_data")
    graph = helper.make_graph(
        [
            helper.make_node("Split", ["source"], ["left", "right"], axis=1, num_outputs=2),
            helper.make_node("Add", ["right", "weight"], ["result"]),
        ],
        "example",
        [source],
        [result],
        [weight],
        value_info=[right],
    )
    path = tmp_path / "graph.onnx"
    path.write_bytes(helper.make_model(graph).SerializeToString())
    captured = inspect_onnx(path)
    assert captured["kind"] == "graph"
    input_node, initializer, split, add, output = captured["nodes"]
    assert input_node["outputs"][0]["shape"] == ["batch", 4]
    assert add["inputs"] == [
        {"source": split["id"], "port": 1, "inputIndex": 0},
        {"source": initializer["id"], "port": 0, "inputIndex": 1},
    ]
    assert split["outputs"][1]["shape"] == ["batch", 2]
    assert output["inputs"] == [{"source": add["id"], "port": 0, "inputIndex": 0}]
    assert captured["tensors"] == [{"name": "weight", "shape": [1], "dtype": "float"}]


def test_onnx_keeps_optional_input_slot(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    tensor = onnx.TensorProto.FLOAT
    value = onnx.helper.make_tensor_value_info
    op = onnx.helper.make_node("Clip", ["x", "", "ceiling"], ["y"])
    graph = onnx.helper.make_graph([op], "bounded", [value("x", tensor, [2]), value("ceiling", tensor, [])], [value("y", tensor, [2])])
    path = tmp_path / "bounded.onnx"
    path.write_bytes(onnx.helper.make_model(graph).SerializeToString())
    clip = next(node for node in inspect_onnx(path)["nodes"] if node["operation"] == "Clip")
    assert [edge["inputIndex"] for edge in clip["inputs"]] == [0, 2]


@pytest.mark.parametrize("use_zip", [True, False])
def test_torch_state_dict_metadata(tmp_path: Path, use_zip: bool):
    torch = pytest.importorskip("torch")
    if torch.__version__ < (2, 6):
        pytest.skip("Inspection needs PyTorch 2.6 or newer")
    path = tmp_path / "weights.pth"
    torch.save(
        {"model_state_dict": {"encoder.weight": torch.empty((2, 3))}, "epoch": 4},
        path,
        _use_new_zipfile_serialization=use_zip,
    )
    captured = inspect_torch_weights(path)
    assert captured["kind"] == "weights"
    assert captured["nodes"] == []
    assert captured["tensors"] == [{"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}]


def test_torchscript_rejected_before_torch_load(tmp_path: Path, monkeypatch):
    torch = pytest.importorskip("torch")
    if torch.__version__ < (2, 6):
        pytest.skip("Inspection needs PyTorch 2.6 or newer")
    path = tmp_path / "scripted.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scripted/constants.pkl", b"")

    def unexpected_load(*args, **kwargs):
        pytest.fail("Inspector passed a TorchScript archive to torch.load")

    monkeypatch.setattr(torch, "load", unexpected_load)
    with pytest.raises(ValueError, match="TorchScript"):
        inspect_torch_weights(path)


def test_safetensors_gets_metadata_of_native_file(tmp_path: Path):
    safetensors = pytest.importorskip("safetensors.numpy")
    numpy = pytest.importorskip("numpy")
    path = tmp_path / "weights.safetensors"
    safetensors.save_file({"matrix": numpy.zeros((2, 3), dtype="float32")}, str(path))
    captured = inspect_safetensors(path)
    assert captured["framework"] == "framework-neutral"
    assert captured["nodes"] == []
    assert captured["tensors"] == [{"name": "matrix", "shape": [2, 3], "dtype": "F32"}]
