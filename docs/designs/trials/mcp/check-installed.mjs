// Run after installing the wheel: node check-installed.mjs /absolute/path/to/model-plan
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";

const command = process.argv[2] || "model-plan";
const cwd = await mkdtemp(join(tmpdir(), "model-plan-installed-"));
const env = { ...process.env, MODEL_PLAN_STORE: join(cwd, "store") };
delete env.PYTHONPATH;
delete env.MODEL_PLAN_PYTHON;
const cli = (...args) => JSON.parse(execFileSync(command, args, { cwd, env, encoding: "utf8" }));
const client = new Client({ name: "installed-investigation-check", version: "1.0" });
async function call(name, args) {
  const reply = await client.callTool({ name, arguments: args });
  assert.ok(!reply.isError, JSON.stringify(reply.content));
  return reply.structuredContent;
}
async function verifyEvidence(uri) {
  const { evidence } = await call("read_evidence", { uri });
  const resource = await client.readResource({ uri });
  assert.deepEqual(JSON.parse(resource.contents[0].text), evidence);
  assert.deepEqual(cli("evidence", uri), evidence);
  return evidence;
}
try {
  await client.connect(new StdioClientTransport({ command, args: ["mcp"], env, cwd }));
  assert.deepEqual((await call("list_captures", {})).captures, []);
  const captureOnly = await call("import_bundled_example", {});
  assert.ok(!captureOnly.investigation);
  const imported = await call("import_bundled_example", { withReplay: true });
  const replay = await verifyEvidence(imported.investigation.uri);
  assert.equal(replay.status, "completed");
  assert.deepEqual(replay.arms.map(row => row.arm), ["baseline", "zero_skip", "zero_decoder"]);
  for (const arm of replay.arms) assert.deepEqual(await verifyEvidence(arm.uri), arm);
  const { captures } = await call("list_captures", {});
  assert.equal(captures.length, 1);
  const digest = captures[0].digest;
  assert.equal(digest, "a325f9e2cca1ca319067a7579e1e7cfe6c87cc521ebc1c389a8ed96ca3ca344c");
  const selection = { digest, layer: "concat1", loss: "cross_entropy" };
  const comparison = await call("compare_inputs", selection);
  assert.deepEqual(comparison, cli("compare-inputs", digest, "--layer", "concat1", "--loss", "cross_entropy"));
  assert.deepEqual(comparison.inputs.map(row => row.source), ["up1", "enc1_relu2"]);
  for (const input of comparison.inputs) {
    const { edge } = await verifyEvidence(input.gradient.uri);
    assert.equal(edge.gradient.rms, input.gradient.rms);
    const { node } = await verifyEvidence(input.activation.uri);
    assert.equal(node.activation.rms, input.activation.rms);
  }
  const control = await call("compare_inputs", { ...selection, loss: "bottleneck_energy" });
  assert.ok(control.inputs.every(input => input.gradient.status === "disconnected"));
  const planned = await call("plan_ablation", { ...selection, effort: "deep", alsoLayer: "concat2", maxForwards: 0 });
  assert.equal(planned.estimate.forwards, 6);
  assert.equal(planned.budget.gpuHours, 1);
  assert.equal((await verifyEvidence(planned.uri)).status, "planned");
  const invalid = await client.callTool({ name: "run_ablation", arguments: { planId: planned.planId } });
  assert.ok(invalid.isError);
  const result = await call("run_ablation", { planId: planned.planId, confirm: true });
  assert.equal(result.status, "budget_exhausted");
  assert.equal(result.budget.forwardsUsed, 0);
  assert.deepEqual(await verifyEvidence(planned.uri), result);
  console.log("Installed MCP and CLI agree on both merge ports and loss-specific evidence. Zero forwards executed.");
} finally {
  await client.close();
  await rm(cwd, { recursive: true, force: true });
}
