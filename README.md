# Welcome to Model Plan

Model Plan turns a neural network into an interactive map. Start with the U-Net example to see where two branches meet. Click either input to inspect its shape, then open the recorded PyTorch run to see its activations and follow a gradient back from the loss. You can explore the example in your browser without installing anything.

[Beta build · v0.1.1b3](https://github.com/rafifmalikdzaki/model-plan-next/releases/tag/v0.1.1b3) · [Open the workspace](https://rafifmalikdzaki.github.io/model-plan-next/designs/preview.html#model=unet) · [Watch the walkthrough](https://rafifmalikdzaki.github.io/model-plan-next/) · [Run locally](#run-locally) · [Install the agent skill](#install-the-agent-skill) · [CLI and MCP guide](docs/usage.md)

[![Model Plan walkthrough showing a U-Net decoder, its skip merge, an activation histogram, and a backward gradient trace](docs/examples/readme-tour.gif)](https://rafifmalikdzaki.github.io/model-plan-next/)

## Run locally

With uv installed, run this from any directory. It fetches Model Plan from GitHub into an isolated environment and starts the local viewer. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uvx --from git+https://github.com/rafifmalikdzaki/model-plan-next@v0.1.1b3 model-plan browse
```

Open the localhost URL printed in your terminal. You’ll land directly in the workspace. Press **Ctrl+C** in the terminal to stop the server. The model explorer and recorded demo work with the base install.

<details>
<summary><strong>Keep the model-plan command installed</strong></summary>

```sh
uv tool install 'model-plan @ git+https://github.com/rafifmalikdzaki/model-plan-next@v0.1.1b3'
model-plan browse
```

If your shell cannot find the command, run `uv tool update-shell` and restart the terminal. Check the installed build with `model-plan --version`. To switch releases, rerun the install command with the new tag and `--force`. To remove it, run `uv tool uninstall model-plan`.

</details>

<details>
<summary><strong>Install with pip in a Python environment</strong></summary>

With a Python 3.10+ virtual environment active, install the release wheel and open the workspace.

```sh
python -m pip install https://github.com/rafifmalikdzaki/model-plan-next/releases/download/v0.1.1b3/model_plan-0.1.1b3-py3-none-any.whl
model-plan browse
```

</details>

## Install the agent skill

**Inspect Model** lets Codex inspect a layer, compare its incoming signals, and cite the measurements. From the project where you use Codex, run these commands with Node.js/npm, Git, and uv installed:

```sh
npx --yes skills@1.9.1 add https://github.com/rafifmalikdzaki/model-plan-next/tree/v0.1.1b3/skills/inspect-model --skill inspect-model --agent codex --yes
uv tool install --upgrade 'model-plan @ git+https://github.com/rafifmalikdzaki/model-plan-next@v0.1.1b3'
model-plan import-report --bundled --with-replay
```

The first command installs the skill in this project. Add `--global` to that command to use it across projects. The second installs the investigation CLI from the same beta tag. The third loads the saved U-Net example and its measured ablations without running the model.

Open a new Codex chat in the same project and try:

> Use $inspect-model to compare the two inputs at the final U-Net skip connection. Cite the saved replay for each branch.

The skill can use the CLI directly. To connect an MCP client, follow the [stdio setup](docs/usage.md#connect-an-mcp-client).

## Inside the workspace

**Follow the wiring.** In the U-Net teaching example, the encoder supplies 16 channels and the decoder supplies 32. Both arrows end at **Concatenate**, which passes 48 channels to the next convolution. Select **Skip**, **Upsampled**, or **Output** in the inspector to see the shape at that port.

![U-Net decoder map with the encoder skip selected and its shape visible in the right inspector](docs/examples/workspace.png)

**Compare the two inputs.** Open **Plots** to see how the branches distribute their activations. In this teaching histogram, most encoder values fall in the first nonnegative bin, while the decoder values span a wider range. Each line represents 16 hand-authored values. For measurements from a PyTorch forward and backward pass, open **Recorded U-Net**.

![Activation histogram with shared bins for the encoder skip and upsampled decoder at teaching step 1,000](.impeccable/review/desktop-plots-dark.png)

## Try the decoder merge

1. Open **Recorded U-Net** in the left sidebar and select **Concatenate** (`concat1`). Two tensors of shape `[1, 4, 32, 32]` join along the channel axis to produce `[1, 8, 32, 32]`. [Jump to the merge](https://rafifmalikdzaki.github.io/model-plan-next/designs/preview.html#model=unet&panel=recorded-unet&evidence=model-plan%3A%2F%2Fcapture%2Fa325f9e2cca1ca319067a7579e1e7cfe6c87cc521ebc1c389a8ed96ca3ca344c%2Flayers%2Fconcat1)
2. Choose **Above layer** to put the activation distribution next to the merge. Switch between histogram and cumulative views, or dock the plot beside the graph.
3. Pick **Soft Dice** and follow a branch backward to read its gradient RMS. Then pick **Bottleneck energy**. The decoder becomes disconnected because that loss is computed upstream of it.

The recording comes from one CPU pass with a generated image and randomly initialized weights. Browsing it reads saved measurements. A new pass runs only through an explicit capture command.

## Open your own model

For a Keras Functional or Sequential archive, pass its path directly to the launcher.

```sh
uvx --from git+https://github.com/rafifmalikdzaki/model-plan-next@v0.1.1b3 model-plan browse network.keras
```

For ONNX, include the reader in the same command.

```sh
uvx --from 'model-plan[onnx] @ git+https://github.com/rafifmalikdzaki/model-plan-next@v0.1.1b3' model-plan browse network.onnx
```

| What you have | What you can inspect |
| --- | --- |
| ONNX, Keras, TensorFlow SavedModel or GraphDef, JAX exports or StableHLO | Saved operations, connections, and declared shapes where available |
| PyTorch state dictionaries, Safetensors, Flax MessagePack or Orbax checkpoints | Tensor names, shapes, and data types |
| A Model Plan runtime capture | Recorded activations, distributions, and gradients for the losses it contains |

The architecture atlas also includes U-Net, ResNet-18, Inception v3, and ViT-B/16. Press **/** to find an operation, drill into its block, or press **Fit** to recover your place on the canvas. [File formats and optional readers](docs/usage.md#open-model-files-from-other-frameworks)

## Use the same evidence from an agent

A measured layer has an evidence address that identifies its capture, layer, and selected loss. Copy it from the viewer and pass it to the MCP tool `read_evidence`. The CLI can inspect the same record by digest. Listing models, opening reports, and switching losses only read existing data.

- [Inspect a capture from the CLI](docs/usage.md#inspect-the-included-capture)
- [Request a PyTorch U-Net capture with your own weights and inputs](docs/usage.md#request-a-new-capture)
- [Connect an MCP client](docs/usage.md#connect-an-mcp-client)
- [Investigate the U-Net skip path with an agent](skills/inspect-model/references/unet-skip.md) · [Install the skill from this checkout](docs/usage.md#agent-skill-and-worked-investigation)

Beta 3 includes the investigation CLI, the MCP stdio server, and the Inspect Model skill. Start the server with `model-plan mcp`. It uses Node.js 22+; install the `mcp` extra to include the runtime.
