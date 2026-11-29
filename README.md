# Model Plan

[Introduction and installation](docs/index.html) · [Open the model workspace](docs/designs/preview.html#model=unet)

[Open the recorded PyTorch U-Net](docs/examples/pytorch-unet.html) or [browse the architecture atlas](docs/designs/preview.html). Both open as local HTML files. The U-Net report contains measurements from one CPU forward pass with seeded random weights and a generated image and mask. Opening it works offline and consumes no model compute.

Click a convolution, concatenation, or skip source. The inspector shows the input and output shapes, parameter count, output memory, and fraction of nonzero activations. Choose **Above layer** or **Side panel** for the distribution. **Histogram** shows counts per bin. **Cumulative** shows the fraction of elements through each bin’s upper boundary. Pick a scalar loss to follow gradients backward on the same map. Select bottleneck energy to see how the decoder falls outside that loss’s gradient path.

## Open model files from other frameworks

The [StableHLO example](docs/examples/residual.html) contains two inputs, a residual addition and a tanh operation. Select an operation to inspect its declared outputs, symbolic dimensions and connected operations. The [source module](docs/examples/residual.mlir) opens in the local file viewer.

| Framework or format | Accepted files | Inspection |
| --- | --- | --- |
| JAX | Serialized exports (`.jax`, `.jaxexport`), textual and binary StableHLO (`.mlir`, `.mlirbc`, `.stablehlo`) | Operations, scopes, operand ports and declared tensor types. Serialized exports also include the function signature. |
| Flax and Orbax | Flax MessagePack (`.msgpack`, `.flax`), Orbax v0/v1 PyTree checkpoint directories | Parameter tree paths, tensor shapes and dtypes. |
| TensorFlow | SavedModel directory or `saved_model.pb`, binary GraphDef (`.pb`) | Declared graph and function scopes, data and control dependencies, tensor metadata where present. |
| Keras | `.keras` Functional and Sequential configurations | Layer calls and serialized wiring, including reused layers. |
| ONNX | `.onnx` | Top-level graph, ports, symbolic shapes and initializer metadata. |
| PyTorch | `.pt` and `.pth` tensor state dictionaries | Tensor names, shapes and dtypes. |
| Safetensors | `.safetensors` | Tensor names, shapes and dtypes from the file header. |

Install the readers you need in an isolated environment. Keras configuration inspection uses the standard library. TensorFlow inspection can use an existing TensorFlow installation. The optional `tensorflow` extra installs its protobuf definitions for use in a separate environment.

```sh
python3.12 -m venv .model-plan/venv
source .model-plan/venv/bin/activate
python -m pip install -e '.[jax,flax,orbax,tensorflow,onnx,safetensors]'
model-plan browse
```

Open the printed loopback address and choose **Open model file**. For a SavedModel, choose its `saved_model.pb`. Pass multi-file Orbax checkpoints as a local directory to `browse` or `open-model`. Install the `capture` extra for PyTorch weights and U-Net capture. Browser uploads allow up to 512 MiB per file. The CLI accepts a local path directly.

```sh
model-plan formats
model-plan open-model docs/examples/residual.mlir
model-plan open-model docs/examples/residual.mlir --output graph.html
model-plan open-model exported.jax --summary
model-plan open-model weights.msgpack --tensor params/Dense_0/kernel
model-plan browse path/to/orbax-checkpoint
```

Use `--format` for a file with a custom name or extension. The static inspector shows recorded file metadata. Unknown dimensions appear as `?`, and an absent shape appears as **Unspecified**. Native files alone do not establish an activation distribution or a loss gradient.

## Inspect the included capture

From the repository root, Python 3.10 or later can register the report and read its evidence using only the standard library.

```sh
python -m model_plan import-report docs/examples/pytorch-unet.html
python -m model_plan list
python -m model_plan inspect a325f9e2cca1ca319067a7579e1e7cfe6c87cc521ebc1c389a8ed96ca3ca344c --layer concat1 --loss cross_entropy
```

`import-report` extracts the embedded JSON, checks its SHA-256 digest, and saves it in the local store. The layer URI returned by `inspect` also works in the report address field and with MCP. `python -m model_plan view DIGEST --output report.html` exports an independent, offline report.

## Request a new capture

In a Python environment with PyTorch installed, run the capture command **when you want a new measurement**.

```sh
python -m model_plan capture --seed 7
```

The bundled segmentation model uses two encoder levels, a bottleneck, two skip concatenations, and a two-class output head. Capture uses CPU float32 evaluation mode. It saves activation statistics and gradients for mean pixel cross-entropy, soft Dice loss over both classes, and mean squared bottleneck activation. There is no optimizer step. The default batch is one generated grayscale 32 × 32 image. Random weights and generated data are identified in the report.

To capture your own compatible run, supply trusted local PyTorch files:

```sh
python -m model_plan capture --checkpoint weights.pt --inputs images.pt --targets masks.pt
```

- **Weights** are a state dictionary for `model_plan.unet.build_unet()`.
- **Inputs** are floating tensors of shape `[N, 1, H, W]`. Batch size is 1–4. Spatial dimensions are multiples of four from 4 to 128.
- **Targets** are integer tensors `[N, H, W]` with values 0 or 1. Supply inputs and targets together. The adapter loads tensor files on CPU with `weights_only=True` and records their digests. Each file can be up to 4 MiB.

To install the `model-plan` console command, run `python -m pip install -e .` in your environment. The optional `capture` extra installs PyTorch as well. All commands accept the global option `--store DIRECTORY` before the subcommand, or use `MODEL_PLAN_STORE`. The default is `.model-plan/captures`.

## Read the evidence

A node's activation histogram counts every element in its output tensor. Its gradient is the derivative of the selected scalar loss with respect to that output. Each graph edge records the derivative at the particular **consumer input**. At a skip fork, the producer gradient accumulates contributions from its consumers. A disconnected edge has no derivative for the selected loss. A connected edge can have a measured derivative of zero.

The inspector includes parameter names and shapes, trainability, kernel and stride settings where relevant, tensor dtype and device, logical output bytes, zero counts, range, mean, population standard deviation, L2 and RMS. Neighbor links follow individual inputs and consumers. All of these refer to the saved forward pass.

For measurements produced by external instrumentation, `model-plan import-capture capture.json` registers a UTF-8 JSON record without running the source framework. Use the same node, edge, activation and gradient fields as the recorded U-Net, with `schemaVersion: 1`, `kind: "model-plan.runtime-capture"` and a `framework` string. Record the origin in `provenance`. An activation-only capture can use an empty `losses` list. Loss entries refer to their root node. Per-loss gradients use `status: "available"` with measurements or `status: "disconnected"` for a known disconnected path. Omitted records display as missing. The importer, viewer and MCP use the digest of the original file bytes.

## Connect an MCP client

Install the locked dependencies with Node.js 22 from the repository root.

```sh
npm ci --prefix docs/designs/trials/mcp
node docs/designs/trials/mcp/server.mjs
```

Configure a stdio client with command `node` and the absolute path to `docs/designs/trials/mcp/server.mjs` as its argument. The server uses the active Python environment, the repository’s `.model-plan/venv` if available, or `python3`. Set `MODEL_PLAN_PYTHON` to choose an interpreter and `MODEL_PLAN_STORE` to share a capture directory.

| Tool | Operation |
| --- | --- |
| `list_captures` | Discover saved captures. |
| `list_model_formats` | Discover supported model files and checkpoint directories. |
| `inspect_model_file` | Read native metadata by local `path`. Optional `format`, `node`, `tensor`, and `summary` select the reader or evidence to return. |
| `inspect_capture` | Read a graph or a selected `layer` and `loss` for a `digest`. |
| `read_evidence` | Resolve the exact URI shown by the viewer or CLI. The same records are available through MCP resources. |
| `capture_unet` | Explicit execution. Requires `{"confirm":true}` on a user's capture request. Optional arguments include `seed`, `checkpoint`, `inputs`, and `targets`. |

Starting the server, listing resources, opening a report, and changing the selected loss only read saved evidence. Run `python -B -S -m unittest discover -s tests -p test_saved_capture.py` to check the recorded tensors, merge gradients and report integrity using the standard library. With the optional readers and pytest installed, `python -m pytest tests` exercises the native formats too. Run `node docs/designs/trials/mcp/check.mjs` to check both supported protocol versions using fixtures and a mock capture process.
