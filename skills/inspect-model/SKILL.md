---
name: inspect-model
description: Inspect a neural network layer or Model Plan evidence link, compare signals entering a merge, and diagnose branch dependence with saved measurements and explicitly requested paired ablations.
---

# Inspect Model

Start from the selected evidence URI or capture digest. Prefer the Model Plan MCP tools when connected. The CLI returns the same JSON. Use the same store across tools and viewer, especially when launching them from different directories.

1. Resolve a URI with `read_evidence` or `model-plan evidence URI`. For a named model, use `list_captures` and `inspect_capture` to identify the capture, layer and loss. If the user means the bundled example and the store is empty, register its saved report with `import_bundled_example` or `model-plan import-report --bundled`. Use `withReplay: true` or `--with-replay` when the user wants the example’s existing ablation results.
2. Use `compare_inputs` or `model-plan compare-inputs DIGEST --layer LAYER --loss LOSS`. Compare producer activation RMS and **consumer-input** gradient RMS on the same capture. Identify each edge by producer and input index. A missing measurement, a disconnected edge and a measured zero support different conclusions.
3. Report the observation with the selected loss, provenance, shape and exact URI for each value. Use returned viewer paths with the URL printed by `model-plan browse`. Distinguish scale, sensitivity and the effect of intervening on predictions. An observation can warrant keeping the architecture as it is.
4. If the effect on predictions is unresolved, preview a paired ablation with `plan_ablation`. Name the intervention site, matched baseline, metrics, expected cost and stopping condition. A plan preview uses zero model forwards.
5. Use `run_ablation` with the plan ID and confirmation only when the user has asked to execute that investigation. Quick is inspection only. Respect the per-investigation budget for Standard or Deep. Before asking for more compute, report findings so far, consumption, and the specific question another run would test. Architecture edits and full training require separate approval.

For a worked CLI and MCP trace, including how to interpret an inconclusive replay, read [the U-Net skip investigation](references/unet-skip.md).
