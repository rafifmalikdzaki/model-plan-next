# Model Plan

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

A researcher wants to understand a PyTorch model and identify the next experiment worth running. An agent helps by inspecting the same tensors, running an explicitly requested investigation, and returning evidence the researcher can open.

## Workflow

Start with a saved model map. Open a block, follow a tensor into its consumer, then select the scalar loss to trace the backward path. A researcher comparing two branches can select a training step, check which samples match, and inspect a paired intervention. Each citation should reopen the original observation.

## Product principles

- Reading a capture is an offline task. Opening a map or following a citation spends no compute on model execution.
- Keep the identity of the selected tensor through zoom, drill-down, and direction changes. A missing measurement deserves its own explanation.
- Report what changed in the prediction and loss before interpreting which path mattered. Show contrary evidence and the limits of the comparison.
- The person investigating chooses the effort and compute allowance. Architecture changes and full training runs require separate decisions.

## Public examples

U-Net introduces concatenation. ResNet-18 introduces residual addition. Inception v3 introduces a four-way merge. ViT-B/16 introduces token sequences and attention. Public diagrams use teaching fixtures or attributed architecture specifications. A recorded measurement identifies the capture that produced it.

[Concept brief](concepts_brief.md) · [Detailed design](docs/designs/model-plan.md)
