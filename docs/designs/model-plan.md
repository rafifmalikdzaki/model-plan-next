# Model Plan technical design

This design follows the [public concept brief](../planning/concepts_brief.md). The first journey opens a U-Net decoder merge, compares its two input ports, and lets a researcher or an agent cite the same observation. ResNet-18, Inception v3 and ViT-B/16 extend that journey to addition, multi-branch concatenation and attention.

[Open the interactive design](preview.html) · [Inspect the decoder merge](preview.html#model=unet&view=block&d=forward) · [Compare checkpoint 1,000](preview.html#model=unet&view=block&sampleStep=1000) · [Inspect ViT head distributions](preview.html#model=vit&view=block&plot=histogram)

## Measured PyTorch example

The [recorded U-Net report](../examples/pytorch-unet.html) opens a real two-level PyTorch U-Net capture. Click any of the 28 tensor locations to view its measured distribution above the node or in the side inspector. Three saved loss selections share the same forward geometry. The example used generated data and random weights. The [CLI and MCP guide](../../README.md) explains how to read this capture, explicitly request another and export a portable report.

## Try the design

From the landing page, choose **Open workspace**, then open the U-Net decoder block. Select the encoder skip, switch to **Backward**, and select the upsampled input. The shape example distinguishes an omitted gradient from a synthetic zero. Each architecture has a distinct schematic and one block you can open. These views work offline.

**Compare checkpoints** opens a separate hand-authored series with three training steps. Select a point to see the intermediate decoder values and matched ablations beneath the charts. At step 1,000 the decoder feature RMS falls from 0.48 to 0.09 across refinement. Removing the skip increases illustrative loss by 0.231, while removing the decoder input increases it by 0.012. The values belong to the teaching exercise. The proposed follow-up is to repeat the comparison on held-out images from an actual capture. [Teaching series](fixtures/unet-checkpoints.json)

**Tensor plots** opens a histogram, empirical cumulative distribution (ECDF), or box plot for two tensor sites. Choose activations or loss gradients. U-Net has three teaching steps. ResNet-18, Inception v3 and ViT-B/16 have static block examples. Each branch contains 16 hand-authored samples with the exact sites and units documented beside the plot. A plotted sample and a checkpoint-wide RMS have different measurement scopes. [Tensor distribution fixture](fixtures/tensor-distributions.json)

Histograms use the same bin edges for both branches and show percentages per branch. The ECDF counts observations at or below a threshold. Box plots show the median, linearly interpolated quartiles and observed extrema. Expand the table for exact counts or summary values. Switching plot type preserves the evidence URI. A shared view also captures the chart type, metric, model and step.

The browser includes the UI SDK agent tools. An agent can open a view with `open_tensor_plot` and retrieve the displayed samples through `read_plot_evidence`. Its named controls navigate the same model map as the pointer and keyboard. For an MCP client, run the local [read-only evidence server](trials/mcp/server.mjs). It exposes the 17 teaching records alongside measured captures in the configured store and accepts their exact URIs in `read_evidence`. To reproduce the trial with Node 22, run these commands from the repository root.

```sh
cd docs/designs/trials/mcp
npm ci
node check.mjs
```

For stdio clients, set the command to `node` and the argument to the absolute path to `server.mjs`. Dependency installation belongs to this optional protocol trial. The standalone HTML already contains its UI dependencies.

## Public trials

| What was tried | Observed result |
| --- | --- |
| Model Explorer with synthetic U-Net reverse wiring | Reverse edges crossed unrelated ports, and collapsing a group lost the selected operation. [Trial screenshot](figures/unet-model-explorer.png) |
| Dedicated U-Net view | The visual trial shows the encoder skip and decoder return in separate lanes, with the selected decoder operand, loss and defined zero in the inspector. [Trial screenshot](figures/unet-decoder.png) |
| Local MCP parity, official SDK 2.4.0 | A synthetic merge combined 16 and 32 channels at 32 × 32 into 48 channels. The encoder gradient was unavailable and the decoder gradient was a synthetic zero. The decoded records matched through `resources/read` and `tools/call`. The local stdio trial exercised protocol versions 2026-07-28 and 2025-11-25 once. [Trial fixture](fixtures/unet-decoder.json) |
| UI SDK and evidence parity | The offline design uses `@ui-sdk/web` and `@ui-sdk/core` 0.1.0-beta.17. Browser and MCP returned matching records for both tensor ports and all three teaching checkpoints. Native WebMCP tool discovery and calls were also exercised in Chromium with its WebMCP feature enabled. [UI SDK agent documentation](https://ui-sdk.dev/docs/agents) |
| CPU time limit | A systemd watchdog expired after its parent exited. This trial exercised watchdog behavior. No model or training experiment ran. |

The screenshots and protocol trial serve as implementation references. The public fixture represents a hand-authored example with illustrative widths and loss. Evidence-backed diagnosis requires new captures.

## Inspection and execution

**Inspect a sealed bundle by default.** The browser and MCP use one local reader. It validates the manifest, schema version, sizes, references and digests before exposing records. Bundle files are data only. Accept explicit structured data formats, constrain paths to the bundle, reject traversal and symlinks, cap bytes and decoded dimensions, and render identifiers and metadata as plain text. Inspection neither loads a checkpoint nor executes Python, plugins, or files named in a bundle. Keep the browser service on loopback and deny cross-origin reads by default.

**Capture through an explicit PyTorch adapter.** A separate CLI or worker runs approved local code for a trusted, explicitly selected model and writes a new sealed bundle atomically. It records which sites and events its instrumentation actually observed. Instrument the selected functional operations as well as modules so concatenation, addition, and reused module calls have distinct, testable port records. Snapshot required tensors before supported in-place mutations. If export or runtime instrumentation cannot establish a connection or record a requested intermediate, report the coverage limit. Keep model imports, checkpoint loading, device setup and execution out of the inspection process.

### Bundle model

| Record | Required fields and relationships |
| --- | --- |
| Manifest | Schema version, bundle digest, model family and adapter version, artifact hashes and sizes, graph IDs, available runs and coverage summary |
| Operation occurrence | Graph-local ID, group path, op kind, stable call site and occurrence ordinal, named input and output ports. Repeated calls can share a module identity while retaining separate occurrence IDs. |
| Port and edge | Port ID, direction, position or named operand, semantic axes, dtype and symbolic or observed dimensions. Each data edge names its producer output port and consumer input port. Record supported slices, crops, ordering and aliases. |
| Run and event | Capture kind (synthetic, saved training observation, baseline replay, ablation replay), graph ID, checkpoint digest, epoch or step, phase, event order, input and preprocessing digests, mode, environment, dtype, device and RNG/state provenance. Missing temporal observations remain gaps. |
| Selection | Loss ID with scalar expression, reduction and weighting, sample IDs, split, optional comparison group, region or token selection and mask digest. Use stable sample IDs and store the mask and matching transform. |
| Observation | Run, event, occurrence, port, selection, metric, units, normalized or raw reduction, valid element count, availability and reason, plus optional bounded summaries or masked values. A defined value of zero is an ordinary observation. |

The manifest identifies its contents by hashing a canonical manifest body that excludes its own digest field. Hash each artifact from its stored bytes. The reader resolves a citation through those hashes and an exact record selector. Publishing a new capture produces a new identity.

Tensor volume has two measures here, element count and logical bytes (`numel × itemsize`). Report device allocation separately if measured, accounting for views that share storage. For activation or gradient density, show the fraction of valid elements whose absolute value exceeds the recorded threshold. Include the threshold, units, denominator and handling of non-finite values. Graph connectivity is a separate count of incoming and outgoing edges. A wide tensor or dense signal alone says little about downstream effect.

The graph records a forward execution. Temporal observations attach to it, and runs with different executed wiring use distinct graph IDs. A backward view selects a scalar loss and walks the relevant edges in reverse. For each consumer operand, show the gradient of that scalar with respect to the operand at that call. An upstream tensor with multiple consumers can also have a total gradient, which must be labeled separately. Distinguish disconnected paths, skipped instrumentation, uncaptured observations, empty masks and invalid numeric values. Maintain those reasons through serialization, charts and API output. An illustrative path can be shown without a captured derivative when its status is visible.

### Architecture walkthroughs

| Architecture | First graph slice | Capture and display checks |
| --- | --- | --- |
| U-Net | Follow copy/crop and decoder upsampling to the same spatial grid, then into channel concatenation and the next convolution. | Keep the two operands independently selectable. For the teaching fixture, verify `[1,16,32,32]` and `[1,32,32,32]` produce `[1,48,32,32]`. Preserve channel ranges and map selected regions through the recorded crop and alignment. [Original architecture diagram](https://arxiv.org/pdf/1505.04597#page=2) |
| ResNet-18 | Follow the main branch and identity or projection shortcut into addition. | Check both matching-shape operand ports, and exercise a projection block with a spatial or channel change. For `y = a + b`, both local operand gradients equal `∂L/∂y`. Magnitude at the add cannot rank the branches, and shared upstream gradients can accumulate. [torchvision v0.24.0 implementation](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/resnet.py) |
| Inception v3 | Expand a four-branch block and identify the ordered channel ranges in its concatenated output. | Check each branch's own width, ordered slice boundaries and reverse gradient slice. Keep an auxiliary head or loss identifiable when present in the captured execution. [torchvision v0.24.0 implementation](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/inception.py) |
| ViT-B/16 | Follow 16 × 16 patches, the class token and the encoder attention block. | Keep token order, class token and patch coordinates explicit. Represent query, key and value operands and expose head-level attention only when captured. An attention value and a loss gradient are distinct observations. [torchvision v0.24.0 implementation](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/vision_transformer.py) |

## Browser and MCP

Start the local browser at the U-Net overview with a direct link to the decoder merge. The overview keeps groups compact, and the focused view exposes named ports, shapes and evidence. Add an architecture picker as the other walkthroughs ship. Use a custom TypeScript layout with SVG paths, fixed port anchors and dedicated lanes for long skip and multi-branch edges. Flipping direction changes arrows, emphasis and the selected loss overlay while preserving node positions and selection. Collapsing a group with a selected child exposes its evidence through the group proxy and restores focus on expansion. Support pan, zoom-to-fit and focus-selected, as well as keyboard focus through nodes and ports, activate, group expansion and visible focus. Pair line color with labels or patterns and provide a linear node and port list with the same evidence.

Evidence permalinks identify the bundle digest and the graph, occurrence, port, event, loss and sample or mask selection as applicable. The reader resolves that identity deterministically. A missing bundle or an unknown reference produces an explicit error. Changing zoom, direction or grouping does not change evidence identity. The inspector shows provenance, observed or symbolic shape, quantity, units, scope and availability before opening any detailed chart.

Use `@ui-sdk/core` to register named, read-only browser actions for the current selection, available ports and visible evidence. An agent can inspect the same selection and evidence state a person can see. Navigation operates on view state and carries no capability to launch captures, alter evidence or change a model. The browser SDK is separate from the MCP transport. [UI SDK](https://ui-sdk.dev/)

Expose sealed evidence over local stdio using the official MCP v2 SDK. Resources use a stable URI such as `model-plan://bundle/<digest>/evidence/<id>`. Read-only tools list available graphs, losses and observations or resolve an evidence ID. Both surfaces return the same schema-versioned record from the shared reader. Keep stdout reserved for protocol messages. Pin the reference client and server to SDK 2.4.0 for the integration checks. Test actual initialization and round trips for modern 2026-07-28 and legacy 2025-11-25 negotiation, including an unavailable record and a defined zero.

### Trace a signal into the output head

At a selected step, follow the decoder from the first aligned branch feature through refinement, the merge and subsequent output head. Show feature RMS in forward order and the derivative of the selected loss in backward order. At a merge, keep the input identity and its contribution to the output slice explicit. After an operation mixes features, show the full downstream observation and use a paired replay to measure how changing one operand affects it. Record when a region cannot be matched across a spatial transform. The trace ends at the last comparable site and explains the coverage gap.

Rank candidate drops by a declared adjacent-site ratio or difference. Show both raw values and valid counts, distinguish a missing observation from a small denominator, and flag a candidate only when its support and tolerance criteria pass. The direction of a backward drop is from loss toward the input. Carry the checkpoint, selected loss and sample mask into the cited observation.

## Investigation workflow

1. **Specify a comparison.** Select a scalar loss, ports, checkpoint or step, sample IDs, mask or matched region, observable outcomes and any requested groups. Compare on the same examples and coordinates, recording the mapping from source pixels or patch indices through any crop, resize or token transform. Define minimum coverage, tolerances, a practical effect threshold and an uncertainty method before running interventions. Report eligible, matched and excluded counts per slice.
2. **Summarize the observations.** Report raw L2 and element-normalized RMS (`L2 / sqrt(n)`) on the same valid region, with `n`, dtype and mask coverage. Define any ratio denominator or relative normalization before comparison and mark undefined values. Match the loss reduction, scale, phase and observed samples over time. Separate saved training observations from replay observations and display absent checkpoints as gaps. A magnitude comparison describes scale or local sensitivity under the recorded conditions.
3. **Replay the baseline.** Use the same code, weights, batch and targets, preprocessing, device or backend, precision, mode, deterministic settings, RNG state and mutable buffers for every arm. Verify baseline repeatability within a declared tolerance, including dropout and normalization behavior where applicable. If a historical training environment or state cannot be reproduced, record the difference and treat the run as its own replay context.
4. **Ablate each operand separately.** At the selected consumer, replace each operand in turn with the specified same-shape baseline, such as zeros. Keep the producer and other consumers intact. Restore state before every arm and verify the unaffected sibling at the consumer against the baseline, with the matching RNG and mutable state. Record checks and the exact substitution in the run. If the sibling or replay checks fail, the single-operand comparison is invalid. Compare paired changes in predictions, task metrics and loss, and report sensitivity to the substitution. An ablation measures a conditional effect for this intervention and sample set. A zeroed input may be out of distribution, and individual effects need not add or identify a unique causal explanation.
5. **Classify when the evidence supports it.** Report effects and uncertainty with sample counts, using the declared paired interval procedure at the independent sampling unit, such as image or subject when samples are clustered. Call an effect practically meaningful when its interval clears the prespecified threshold and relevant controls pass. To compare paths directly, compute the paired difference between the two ablation effects per independent sample and its interval. Set the decision margin in the units of the chosen outcome. If prediction and loss disagree, report both. Claim practical equivalence only when the interval fits inside the equivalence bounds. If controls fail, coverage is insufficient, or the interval overlaps a decision boundary, stop at inconclusive. Link supporting and contrary evidence, and identify a specific next test or proposed fix if warranted.

### Effort, approval and runtime limits

| Effort | Allowed work | Budget |
| --- | --- | --- |
| Quick | Read and compare existing sealed evidence. | Configurable inspection limits such as records, bytes and wall time. |
| Standard | Run bounded probes or matched ablations specified by an explicit investigation request. | Configurable per-investigation CPU, GPU and elapsed-time limits. Validate a concrete budget before dispatch. |
| Deep | Extend an explicitly requested investigation with more targeted captures or matched repeats. | Defaults to one aggregate GPU-hour. Track other configured limits separately. |

Expose read-only planning and diagnosis independently from execution. An explicit request grants named probe and ablation types for one investigation, its evidence scope and its budget. Reusing a request identifier returns the existing job. Track planned, granted, running, completed, interrupted and exhausted states. A captured result links back to the request and its consumed reservation. A proposed fix is a recorded hypothesis with citations, an expected observable change and a falsifying test. Architecture edits and full training require their own recorded human authorizations.

Use a durable supervisor and an atomic, per-investigation ledger. Reserve device-time before launch, scope each worker and its descendants to a deadline enforced independently of the initiating process, and charge each assigned GPU from worker start to termination, including idle time during ownership, failures and retries. Two GPUs for 15 minutes consume 30 GPU-minutes. Count outstanding reservations against admission across concurrent workers and reconcile actual duration on verified exit. If the controller crashes, keep its reservations charged until reconciliation. Kill work at its deadline, and deny new work when device ownership, ledger state or enforcement cannot be verified. Apply equivalent deadline enforcement to bounded CPU work. The CPU watchdog trial verifies one component of this design.

When more time is needed, return the evidence collected so far, the uncertainty or unresolved comparison, the proposed next run, its estimated aggregate and wall time costs, and the expected decision it could resolve. Ask before increasing the budget. Model architecture edits and full training each require separate user approval.

## Implementation stages and tests

The paths below are proposed additions relative to the repository root.

| Stage | Files and responsibilities | Acceptance tests |
| --- | --- | --- |
| 1. Bundle and U-Net fixture | `schema/bundle.schema.json` defines the manifest and records. `src/evidence/reader.ts` validates and resolves evidence. Keep the current trial fixture and add `fixtures/unet/manifest.json` with a sealed example for normal inspection. | `tests/evidence.test.ts` checks ordered ports and slices, shared module occurrences, stable IDs, scalar-loss selection, checkpoint gaps, zero and unavailable records. Reject digest mismatch, duplicate IDs, traversal, symlink, oversized arrays, unknown schemas and broken references. Prove inspection never invokes a model loader. |
| 2. U-Net browser and MCP | `src/web/unet.ts` implements the walkthrough and inspector, `src/web/graph-layout.ts` the lane geometry and `src/web/browser-actions.ts` the SDK surface. `src/mcp/server.ts` exposes the same records over stdio. | `tests/browser/unet.spec.ts` opens evidence from a permalink, selects both operands via keyboard, switches loss and direction, zooms, collapses and restores a group, and confirms the browser action returns visible evidence. Geometry tests reject paths intersecting unrelated nodes or port anchors. `tests/mcp/stdio.test.ts` uses the official client for both protocol versions, compares resources and tool results, and checks refusal of unknown IDs. |
| 3. Extend the atlas | `fixtures/resnet18/`, `fixtures/inception-v3/` and `fixtures/vit-b16/` add sealed teaching examples. `src/web/atlas.ts` lists the available walkthroughs and shares the inspector. | `tests/architecture-fixtures.test.ts` checks the projection shape and equal local add gradients, four ordered concat slices with separate ports, class-token layout and patch indexing. Add browser geometry coverage for a four-branch block and shareable patch evidence. Mark uncaptured head-level attention unavailable. |
| 4. Trusted capture | `capture/pytorch_adapter.py` records the explicitly selected sites and gradients. `capture/seal.py` writes a validated bundle atomically. Use small CPU examples and trusted, pinned model definitions for integration coverage. | `tests/capture/test_adapter.py` covers reused modules, function-level merges, in-place operations, two scalar losses on one graph, known-zero and disconnected gradients, fan-out totals, tensor size caps and interrupted sealing. Check each architecture's selected slice against its configured eager reference. |
| 5. Matched probes and cost enforcement | `capture/replay.py` runs baseline and per-port interventions. `runtime/ledger.ts` admits jobs and reconciles costs. `runtime/supervisor.ts` enforces independent worker deadlines. | `tests/capture/test_replay.py` uses seeded dropout and mutable buffers to verify reproducibility and unchanged sibling inputs, catches deliberate sibling mutation, and covers mismatched masks, small sample sets and inconclusive outcomes. `tests/runtime/budget.test.ts` exercises concurrent and multi-GPU reservations, retries, lost heartbeats, parent exit, exhausted budgets and telemetry failure. Test an owned GPU worker through deadline enforcement before enabling GPU investigations. |

## Renderer decision

Model Explorer supplies hierarchy and per-node inspection, which made it a reasonable embedding candidate. Its synthetic reverse view showed the layout and selection failures recorded above. Netron is a reference for export-oriented model inspection. This design requires port-specific observations, loss selection and evidence links across capture sessions. A custom viewer keeps these interactions under the same data contract at the cost of maintaining routing, accessibility and large-graph behavior. Evaluate it on the two-branch and four-branch routes by checking port intersections, keyboard traversal and continued evidence selection through scale and group changes. [Model Explorer](https://github.com/google-ai-edge/model-explorer) · [Netron](https://github.com/lutzroeder/netron)

The release covers the four public walkthroughs and their supported capture sites. Arbitrary Python tracing, general model benchmarking and conclusions about model quality are outside its scope.
