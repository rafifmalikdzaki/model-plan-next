# Model Plan usage guide

Examples that reference repository files assume you are in the repository root. For the fastest way to launch the app, see the [quick start](../README.md#run-locally).

## Open model files from other frameworks

The [StableHLO example](https://rafifmalikdzaki.github.io/model-plan-next/examples/residual.html) contains two inputs, a residual addition and a tanh operation. Select an operation to inspect its declared outputs, symbolic dimensions and connected operations. The [source module](examples/residual.mlir) opens in the local file viewer.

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

## Group layers on the canvas

Open **Recorded U-Net** in the workspace to see how layer stages group the encoder, bottleneck, decoder and output head. Select a layer to inspect its tensors. Switch to **Backward** and choose a saved loss to follow its gradients through the same sections.

For your own graph, give each node a `stage` name. The viewer builds a labeled section around the nodes in each stage. To list a saved graph under **Architectures** in your local workspace, set `provenance.view` to `"architecture"`, run `model-plan import-capture graph.json` and open `model-plan browse` with the same store. This reads a saved graph and requires no model execution.

For a hand-arranged diagram, add a `layout` object to that provenance. Supply a centered box for every node ID in `positions`. Section boxes in `groups` use their top-left corner. The example below positions two nodes side by side.

```json
{
  "view": "architecture",
  "layout": {
    "width": 520, "height": 160,
    "positions": {
      "input": {"x": 115, "y": 90, "width": 140, "height": 40},
      "head": {"x": 405, "y": 90, "width": 140, "height": 40}
    },
    "groups": [
      {"label": "Input stage", "x": 10, "y": 18, "width": 210, "height": 119},
      {"label": "Output stage", "x": 299, "y": 18, "width": 210, "height": 119}
    ]
  }
}
```

On an edge, optional `geometry` gives an ordered list of `[x, y]` points from source to target in the same coordinate space. Use `routeKind` (`edge`, `skip`, `return` or `condition`) for the line style. Use `routeLabel` and `labelAt` to name a connection and place its caption. Backward mode follows the points in reverse and shows the saved gradient status. An incomplete layout falls back to automatic stage grouping.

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

In an environment with the investigation build installed, configure your MCP client to launch `model-plan mcp` over stdio. From this checkout, install with `python -m pip install '.[mcp]'` to include the Node runtime. A system Node 22+ also works with the base package. Add the `capture` extra only if you intend to run probes. For a client that starts in another directory, set an absolute store path shared with your CLI and viewer.

```json
{
  "mcpServers": {
    "model-plan": {
      "command": "model-plan",
      "args": ["--store", "/absolute/path/to/captures", "mcp"]
    }
  }
}
```

Replace the example path with your local store. If the client cannot find the command, use the absolute path to the installed executable. To populate an empty store with the public demo, run `model-plan --store /absolute/path/to/captures import-report --bundled`. This extracts the saved measurements from the installed report. Add `--with-replay` to register the published three-arm verification record so viewer, CLI and MCP can open its citations immediately; registration executes zero forwards.

| Tool | Operation |
| --- | --- |
| `list_captures` | Discover saved captures. |
| `list_model_formats` | Discover supported model files and checkpoint directories. |
| `inspect_model_file` | Read native metadata by local `path`. Optional `format`, `node`, `tensor`, and `summary` select the reader or evidence to return. |
| `inspect_capture` | Read a graph or a selected `layer` and `loss` for a `digest`. |
| `read_evidence` | Resolve the exact URI shown by the viewer or CLI. The same records are available through MCP resources. |
| `import_bundled_example` | Register the installed U-Net recording in this store. Set `withReplay` to include the saved ablation evidence. |
| `compare_inputs` | Compare producer activations and consumer-input gradients for a saved merge and loss. |
| `plan_ablation` | Store a bounded plan for a matched U-Net replay. Uses zero model forwards. |
| `run_ablation` | Execute the selected plan after a user request and read its arm records. |
| `capture_unet` | Explicit execution. Requires `{"confirm":true}` on a user's capture request. Optional arguments include `seed`, `checkpoint`, `inputs`, and `targets`. |

Starting the server, listing resources, opening a report, and changing the selected loss only read saved evidence. Run `python -B -S -m unittest discover -s tests -p test_saved_capture.py` to check the recorded tensors, merge gradients and report integrity using the standard library. With the optional readers and pytest installed, `python -m pytest tests` exercises the native formats too. Run `node docs/designs/trials/mcp/check.mjs` to check both supported protocol versions using fixtures and a mock capture process.

## Agent skill and worked investigation

For Codex, copy the [Inspect Model skill](../skills/inspect-model/SKILL.md) from this checkout to `~/.agents/skills/inspect-model`, or to `.agents/skills/inspect-model` in the project where you want to use it. Keep its references and metadata alongside `SKILL.md`. The Python wheel also installs these files under `share/model-plan/skills/inspect-model` in the installation environment.

Try “Use $inspect-model to inspect the final U-Net skip connection. Compare both inputs for cross-entropy and show me the evidence.” The agent can answer from the saved run and preview the matched experiment. Follow the [worked investigation](../skills/inspect-model/references/unet-skip.md) for commands, expected measurements, and the separate execution step.

The [saved verification result](examples/unet-skip-replay.json) contains the measured baseline, both intervention arms, exact evidence URIs, and compute consumed. The decoder intervention changed logits more on this generated image; both interventions preserved every pixel’s predicted class.
