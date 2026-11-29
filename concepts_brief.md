# Model Plan

**Public concept brief** · 2026-11-29

## Overview

A diagram can show where two branches meet. To understand what a model does with either branch, a researcher also needs the tensor values, gradients and predictions from a specific run. Model Plan connects those observations to the same interactive map. A researcher can follow a feature through a block, select a loss to see its backward path, and open the exact measurement cited by an AI agent.

## Analysis

U-Net provides the first walkthrough. At a decoder merge, a cropped encoder feature map and an upsampled decoder feature map occupy different channels of one tensor. The viewer should let the reader identify each input, see its shape, and compare the branches on the same images and spatial region. If a capture is available, selecting a checkpoint shows feature and activation-gradient magnitudes at that step. A prompted replay can disable each input separately and measure changes in predictions and loss. This distinguishes an interesting visual pattern from a tested explanation.

ResNet-18 introduces addition and a projection shortcut. Inception v3 introduces four parallel branches with different channel widths. ViT-B/16 introduces image patches, a class token and attention. These four examples test whether the viewer explains more than one family of models. Each uses public architecture sources and explicitly labeled teaching fixtures.

## Goals vs. Non-Goals

- Show forward wiring, symbolic or observed tensor shapes, and gradients for a selected loss. Keep the selected operation and evidence stable while zooming or reversing direction.
- Give the browser and the official MCP v2 interface the same evidence identifiers, units and availability reasons. Preserve missing values, genuine zeros, and the distinction between a saved training measurement and a replay.
- Default to inspection. Quick reads existing evidence. Standard and Deep may run probes and matched ablations after an explicit investigation request. Effort and budget are configurable per investigation. Deep defaults to one GPU-hour total. Report findings, the proposed next test and its cost before asking for more.
- Return a diagnosis and a proposed fix with links to supporting and contrary evidence. Model architecture edits and full training runs each need separate approval.
- The first release targets the four named architectures. Arbitrary Python tracing, production model benchmarks, and claims of model quality are outside this release.

## Alternatives Weighed

Google Model Explorer offers an embeddable hierarchical graph. Netron can inspect exported models. A dedicated port-based viewer gives Model Plan control of routing, evidence selection and backward overlays. Compare the renderers on a U-Net decoder merge and a multi-branch block, including whether a citation reopens to the same tensor and loss. [Model Explorer](https://github.com/google-ai-edge/model-explorer) · [Netron](https://github.com/lutzroeder/netron)

## Key Decisions & Staging for Next Steps

Start with local, offline inspection of a U-Net teaching capture through the browser and MCP. Add ResNet-18, Inception v3 and ViT-B/16 to exercise the remaining graph patterns. Introduce explicitly requested execution after evidence identity, branch matching and budget enforcement pass their checks. Public material consists of openly documented architectures, attribution and self-contained fixtures.

### Goldfish review decisions

Model Plan lives in its own Git repository. The separate Floorplan checkout serves as a read-only interaction reference for zoom, drill-down, and returning to the same place in the graph. The Model Plan viewer owns tensor ports, loss selection, and evidence links.

Keep forward and backward routes in fixed lanes. Label a missing gradient and a recorded zero separately. Compare branches on matched inputs, regions and checkpoints, then check how disabling each operand changes predictions and loss. A disagreement between magnitude and intervention effects belongs in the diagnosis.

Named UI SDK actions let an agent navigate the browser using the same selection as a person. The official MCP v2 interface lets it read the corresponding evidence without opening a browser.

[Detailed design](docs/designs/model-plan.md) · [Interactive public preview](docs/designs/preview.html)
