# Investigate the U-Net skip path

Start with the question “Does the direct skip do most of the work at the final decoder merge?” These values come from the saved public CPU example with randomly initialized weights and one generated 32 × 32 input. They describe this invocation.

## Inspect without executing

```sh
model-plan import-report --bundled
digest=a325f9e2cca1ca319067a7579e1e7cfe6c87cc521ebc1c389a8ed96ca3ca344c
model-plan inspect "$digest" --layer concat1 --loss cross_entropy
model-plan compare-inputs "$digest" --layer concat1 --loss cross_entropy
```

For MCP, use `inspect_capture` and then `compare_inputs` with the same `digest`, `layer` and `loss`. The merge joins two [1, 4, 32, 32] tensors along the channel axis. Resolve the exact records with `read_evidence` or `model-plan evidence`. For example:

```sh
model-plan evidence "model-plan://capture/$digest/layers/enc1_relu2"
model-plan evidence "model-plan://capture/$digest/edges/enc1_relu2.concat1.1?loss=cross_entropy"
model-plan evidence "model-plan://capture/$digest/layers/up1"
model-plan evidence "model-plan://capture/$digest/edges/up1.concat1.0?loss=cross_entropy"
```

| Producer and input | Activation RMS | Cross-entropy gradient RMS at this input |
| --- | ---: | ---: |
| Decoder return, up1 → port 0 | 0.196718 | 2.51209 × 10⁻⁶ |
| Encoder skip, enc1_relu2 → port 1 | 0.085681 | 2.94473 × 10⁻⁶ |

The decoder activations are 2.30 times larger by RMS. The skip input is 1.17 times more sensitive by gradient RMS. Both paths carry signal, and neither measurement determines which path has the larger effect on predictions. Selecting `bottleneck_energy` gives a useful control: its root is upstream of this merge, so both edge derivatives are disconnected.

## Test an intervention when requested

```sh
model-plan plan-ablation "$digest" --layer concat1 --loss cross_entropy --effort standard --max-forwards 3
```

Use the returned plan ID. Previewing a plan stores its specification. Executing it requires the capture extra with a compatible PyTorch runtime and explicit user authorization.

```sh
model-plan run-ablation PLAN_ID --confirm
```

The MCP equivalents are `plan_ablation` and `run_ablation`. First match the original baseline. At the concatenation only, replace the skip operand with zeros for one arm and the decoder operand for the other. The skip producer also feeds the pooling path; zeroing the producer would confound this experiment.

Read the arm records from the returned evidence URIs. Report loss change with its sign, logit-change RMS, and the fraction of pixels that switched predicted class. Cite each arm alongside its baseline. If those metrics rank the branches differently, give both rankings. If matching fails, report the mismatch and stop. A result on this generated image can motivate a matched test on trained weights and held-out inputs. It cannot establish a training-wide defect.

A targeted Deep follow-up can test whether the same pattern appears at the earlier decoder merge. Preview with `--effort deep --also-layer concat2 --max-forwards 6` in place of the Standard options. Both triplets draw from one forward budget. The runner uses CPU; Deep's default one GPU-hour is a ceiling, not a reservation or a request to start GPU work.

## Diagnosis from the verification run

In a matched CPU replay of the bundled image, baseline cross-entropy was 0.69435042. Zeroing the skip input increased loss by 0.00000155 and changed logits by 0.000790 RMS. Zeroing the decoder input decreased loss by 0.00002038 and changed logits by 0.001028 RMS. Neither intervention changed the predicted class of any pixel. The decoder intervention moved logits more despite the skip's larger local gradient. This example gives no reason to redesign the skip. The next useful test would repeat the comparison with trained weights and held-out images.

To reproduce this diagnosis, use the baseline, zero_skip and zero_decoder URIs from your completed plan. Cite the signed loss changes even when a larger prediction change improves the selected loss.

To open the shipped verification result without PyTorch, register it explicitly:

```sh
model-plan import-report --bundled --with-replay
case_id=f349d7cb471ccd543f3bd1defe3fc168caee3dd131a3e2a8d8cb8129b225e8e8
model-plan evidence "model-plan://investigation/$case_id/arms/baseline"
model-plan evidence "model-plan://investigation/$case_id/arms/zero_skip"
model-plan evidence "model-plan://investigation/$case_id/arms/zero_decoder"
```

The same addresses work with MCP `read_evidence`. Start `model-plan browse` with the same store and append an arm’s `viewerPath` to its local address to view that intervention alongside the baseline.
