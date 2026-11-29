"""Record observed U-Net activations and loss-specific operand gradients."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from torch import Tensor, fx, nn
from torch.nn import functional as F

from .unet import build_unet


_STAGE = {
    "enc1": "Encoder 1",
    "pool1": "Encoder 1",
    "enc2": "Encoder 2",
    "pool2": "Encoder 2",
    "bottleneck": "Bottleneck",
    "up2": "Decoder 2",
    "concat2": "Decoder 2",
    "dec2": "Decoder 2",
    "up1": "Decoder 1",
    "concat1": "Decoder 1",
    "dec1": "Decoder 1",
    "classifier": "Output",
}
_OPERATION_LABEL = {
    "Conv2d": "Conv 3×3",
    "ReLU": "ReLU",
    "MaxPool2d": "Max Pool 2×2",
    "ConvTranspose2d": "Up-conv 2×2",
    "cat": "Concatenate",
}
_FILE_LIMIT = 4 * 1024 * 1024
_HISTOGRAM_BINS = 16


def _summary(tensor: Tensor | None) -> dict:
    if tensor is None:
        return {"status": "disconnected"}
    values = tensor.detach().flatten().to(torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("Captured activation or gradient contains non-finite values.")
    low, high = (item.item() for item in torch.aminmax(values))
    hist_low, hist_high = low, high
    if low == high:
        padding = max(abs(low) * 1e-6, 1e-12)
        hist_low, hist_high = low - padding, high + padding
    counts, edges = torch.histogram(values, bins=_HISTOGRAM_BINS, range=(hist_low, hist_high))
    return {
        "status": "available",
        "count": values.numel(),
        "min": low,
        "max": high,
        "mean": values.mean().item(),
        "rms": values.square().mean().sqrt().item(),
        "zeroCount": (values == 0).sum().item(),
        "std": values.std(correction=0).item(),
        "l2": torch.linalg.vector_norm(values).item(),
        "binEdges": edges.tolist(),
        "binCounts": counts.to(torch.int64).tolist(),
    }


def _properties(operation: str, output: Tensor, module: nn.Module | None, kwargs: dict) -> dict:
    config = {}
    parameters = []
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.MaxPool2d)):
        config.update({
            "kernelSize": module.kernel_size,
            "stride": module.stride,
            "padding": module.padding,
            "dilation": module.dilation,
        })
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        config.update({
            "inChannels": module.in_channels,
            "outChannels": module.out_channels,
            "groups": module.groups,
            "paddingMode": module.padding_mode,
            "bias": module.bias is not None,
        })
    if isinstance(module, nn.ConvTranspose2d):
        config["outputPadding"] = module.output_padding
    if isinstance(module, nn.MaxPool2d):
        config["ceilMode"] = module.ceil_mode
    if isinstance(module, nn.ReLU):
        config["inplace"] = module.inplace
    if operation == "cat":
        config["axis"] = kwargs["dim"]
    if module is not None:
        parameters = [
            {
                "name": name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype).removeprefix("torch."),
                "count": parameter.numel(),
                "trainable": parameter.requires_grad,
            }
            for name, parameter in module.named_parameters(recurse=False)
        ]
    return {
        "moduleType": type(module).__name__ if module is not None else None,
        "config": {key: list(value) if isinstance(value, tuple) else value for key, value in config.items()},
        "parameters": parameters,
        "parameterCount": sum(parameter["count"] for parameter in parameters),
        "trainableParameterCount": sum(parameter["count"] for parameter in parameters if parameter["trainable"]),
        "dtype": str(output.dtype).removeprefix("torch."),
        "device": str(output.device),
        "outputBytes": output.numel() * output.element_size(),
    }


class _CaptureInterpreter(fx.Interpreter):
    def __init__(self, module: fx.GraphModule) -> None:
        super().__init__(module)
        self.activations: dict[str, Tensor] = {}
        self.operands: list[Tensor] = []
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.ids: dict[fx.Node, str] = {}

    def run_node(self, node: fx.Node) -> Tensor:
        if node.op == "output":
            return super().run_node(node)
        node_id = {"image": "input", "cat": "concat2", "cat_1": "concat1"}.get(node.name, node.name)
        self.ids[node] = node_id
        input_shapes = []

        def operand(source: fx.Node) -> Tensor:
            # Give each consumer its own differentiable operand. The gradient
            # at the producer still accumulates contributions from all consumers.
            tensor = self.env[source].clone()
            edge_index = len(input_shapes)
            self.edges.append(
                {
                    "id": f"{self.ids[source]}.{node_id}.{edge_index}",
                    "source": self.ids[source],
                    "target": node_id,
                    "inputIndex": edge_index,
                    "gradients": {},
                }
            )
            self.operands.append(tensor)
            input_shapes.append(list(tensor.shape))
            return tensor

        args = fx.node.map_arg(node.args, operand)
        kwargs = fx.node.map_arg(node.kwargs, operand)
        output = getattr(self, node.op)(node.target, args, kwargs)
        self.activations[node_id] = output
        module = self.fetch_attr(node.target) if node.op == "call_module" else None
        if node.op == "placeholder":
            operation, label, stage = "input", "Input", "Input"
        else:
            operation = type(module).__name__ if module is not None else node.target.__name__
            label = "Classifier 1×1" if node_id == "classifier" else _OPERATION_LABEL[operation]
            stage = _STAGE[node_id.split("_", 1)[0]]
        self.nodes.append(
            {
                "id": node_id,
                "label": label,
                "operation": operation,
                "stage": stage,
                "inputShapes": input_shapes,
                "outputShape": list(output.shape),
                "properties": _properties(operation, output, module, kwargs),
                "activation": _summary(output),
                "gradients": {},
            }
        )
        return output


def _load_file(path: str, label: str) -> tuple[object, str]:
    with Path(path).open("rb") as file:
        data = file.read(_FILE_LIMIT + 1)
    if len(data) > _FILE_LIMIT:
        raise ValueError(f"{label} file exceeds the 4 MiB capture limit.")
    return torch.load(BytesIO(data), map_location="cpu", weights_only=True), sha256(data).hexdigest()


def _load_batch(
    inputs: str | None, targets: str | None, seed: int
) -> tuple[Tensor, Tensor, dict]:
    if inputs is None and targets is None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        image = torch.randn((1, 1, 32, 32), generator=generator, device="cpu", dtype=torch.float32)
        mask = torch.randint(2, (1, 32, 32), generator=generator, device="cpu")
        return image, mask, {"inputSource": "generated", "targetSource": "generated"}
    if inputs is None or targets is None:
        raise ValueError("Input and target tensor files must be supplied together.")
    image, input_digest = _load_file(inputs, "Input")
    mask, target_digest = _load_file(targets, "Target")
    if (
        not isinstance(image, Tensor)
        or image.layout != torch.strided
        or not image.is_floating_point()
        or image.ndim != 4
        or image.shape[1] != 1
    ):
        raise ValueError("Input must be a dense floating-point tensor with shape [N, 1, H, W].")
    batch, _, height, width = image.shape
    if not 1 <= batch <= 4 or any(size < 4 or size > 128 or size % 4 for size in (height, width)):
        raise ValueError("Input requires N from 1 to 4 and H and W multiples of 4 from 4 to 128.")
    image = image.detach().to(torch.float32)
    if not torch.isfinite(image).all():
        raise ValueError("Input must contain only finite float32 values.")
    if (
        not isinstance(mask, Tensor)
        or mask.layout != torch.strided
        or mask.shape != (batch, height, width)
        or mask.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        or not ((mask == 0) | (mask == 1)).all()
    ):
        raise ValueError("Target must be a dense integer tensor of shape [N, H, W] with classes 0 and 1.")
    return image, mask.to(torch.long), {
        "inputSource": "tensor_file",
        "targetSource": "tensor_file",
        "inputSha256": input_digest,
        "targetSha256": target_digest,
    }


def capture_unet(
    *,
    seed: int = 7,
    checkpoint: str | None = None,
    inputs: str | None = None,
    targets: str | None = None,
) -> dict:
    """Run one CPU forward and measure each loss against the recorded graph."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Seed must be an integer from 0 to 2**64 - 1.")
    image, mask, provenance = _load_batch(inputs, targets, seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_unet().eval()
    provenance.update({
        "seed": seed,
        "device": "cpu",
        "dtype": "float32",
        "mode": "eval",
        "torchVersion": str(torch.__version__),
        "weightsSource": "generated" if checkpoint is None else "checkpoint",
    })
    if checkpoint is not None:
        state, digest = _load_file(checkpoint, "Checkpoint")
        if not isinstance(state, dict):
            raise ValueError("Checkpoint must contain a U-Net state_dict.")
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError("Checkpoint parameters must contain only finite float32 values.")
        provenance["checkpointSha256"] = digest
    provenance["parameterCount"] = sum(parameter.numel() for parameter in model.parameters())
    provenance["trainableParameterCount"] = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    with torch.enable_grad():
        capture = _CaptureInterpreter(fx.symbolic_trace(model))
        logits = capture.run(image.requires_grad_())
        probabilities = logits.softmax(dim=1)
        one_hot = F.one_hot(mask, num_classes=2).movedim(-1, 1)
        reduction = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dim=reduction)
        total = probabilities.sum(dim=reduction) + one_hot.sum(dim=reduction)
        objectives = [
            ("cross_entropy", "Cross-entropy", "classifier", F.cross_entropy(logits, mask)),
            ("soft_dice", "Soft Dice loss", "classifier", 1 - ((2 * intersection + 1e-6) / (total + 1e-6)).mean()),
            ("bottleneck_energy", "Bottleneck energy", "bottleneck_relu2", capture.activations["bottleneck_relu2"].square().mean()),
        ]
        losses = []
        tensors = [*capture.activations.values(), *capture.operands]
        records = [*capture.nodes, *capture.edges]
        for index, (loss_id, label, root, loss) in enumerate(objectives):
            if not torch.isfinite(loss):
                raise ValueError(f"Loss {loss_id} is non-finite.")
            losses.append({"id": loss_id, "label": label, "value": loss.item(), "root": root})
            gradients = torch.autograd.grad(
                loss, tensors, allow_unused=True, retain_graph=index < len(objectives) - 1
            )
            for record, gradient in zip(records, gradients, strict=True):
                record["gradients"][loss_id] = _summary(gradient)

    return {
        "schemaVersion": 1,
        "kind": "model-plan.pytorch-capture",
        "model": "U-Net",
        "provenance": provenance,
        "losses": losses,
        "nodes": capture.nodes,
        "edges": capture.edges,
    }
