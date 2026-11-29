import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';

const fixtureBytes = await readFile(new URL('../../fixtures/tensor-distributions.json', import.meta.url));
const fixture = JSON.parse(fixtureBytes);
assert.equal(fixture.origin, 'synthetic');
assert.equal(fixtureBytes.at(-1), 10);
const digest = createHash('sha256').update(fixtureBytes).digest('hex');
const distributionRecords = new Map(fixture.records.map(record => {
  const selection = `${record.model}/${record.step ?? 'static'}/${record.metric}`;
  return [selection, { ...record, origin: fixture.origin, uri: `fixture://synthetic-tensor-distributions/sha256/${digest}/${selection}` }];
}));
const expectedSelections = ['unet/0', 'unet/500', 'unet/1000', 'resnet/static', 'inception/static', 'vit/static']
  .flatMap(selection => ['activation', 'gradient'].map(metric => `${selection}/${metric}`));
assert.deepEqual([...distributionRecords.keys()], expectedSelections);
assert.equal(fixture.records.length, expectedSelections.length);
const originalNames = ['checkpoint-0', 'checkpoint-1000', 'checkpoint-500', 'decoder_upsample', 'encoder_skip'];
const distributionNames = expectedSelections.map(selection => `distribution-${selection.replaceAll('/', '-')}`);

const mockDir = await mkdtemp(join(tmpdir(), 'model-plan-mcp-'));
const mockPython = join(mockDir, 'python');
const mockStore = join(mockDir, 'captures.json');
const mockDigest = '1'.repeat(64);
const mockUri = `model-plan://capture/${mockDigest}`;
const mockCapture = { digest: mockDigest, uri: mockUri, model: 'unet' };
const mockGraph = { ...mockCapture, nodes: [{ id: 'encoder.0' }], edges: [], losses: [{ id: 'pixel_mse' }] };
const mockLayer = { digest: mockDigest, uri: `${mockUri}/layers/encoder.0?loss=pixel_mse`, node: { id: 'encoder.0' }, loss: mockGraph.losses[0] };
await writeFile(mockPython, `#!/usr/bin/env node
const assert = require('node:assert/strict');
const { existsSync, readFileSync } = require('node:fs');
const [, , flag, moduleName, storeFlag, storePath, command, ...args] = process.argv;
assert.deepEqual([flag, moduleName, storeFlag, storePath], ['-m', 'model_plan', '--store', ${JSON.stringify(mockStore)}]);
if (command === 'list') {
  console.log(existsSync(storePath) ? readFileSync(storePath, 'utf8') : JSON.stringify({ captures: [] }));
} else if (command === 'evidence') {
  const rows = ${JSON.stringify([mockGraph, mockLayer])};
  const row = rows.find(row => row.uri === args[0]);
  assert.ok(row);
  console.log(JSON.stringify(row));
} else if (command === 'inspect') {
  assert.equal(args[0], ${JSON.stringify(mockDigest)});
  if (args.length > 1) assert.deepEqual(args.slice(1), ['--layer=encoder.0', '--loss=pixel_mse']);
  console.log(JSON.stringify(args.length > 1 ? ${JSON.stringify(mockLayer)} : ${JSON.stringify(mockGraph)}));
} else {
  throw new Error('Unexpected command ' + command);
}
`, { mode: 0o700 });

try {
  for (const [era, version] of [['legacy', '2025-11-25'], ['modern', '2026-07-28']]) {
    await rm(mockStore, { force: true });
    const client = new Client({ name: 'model-plan-preview-check', version: '0.1.0' }, {
      versionNegotiation: { mode: era === 'modern' ? { pin: version } : 'legacy' },
    });
    const transport = new StdioClientTransport({
      command: process.execPath, args: [fileURLToPath(new URL('./server.mjs', import.meta.url))],
      env: { ...process.env, MODEL_PLAN_PYTHON: mockPython, MODEL_PLAN_STORE: mockStore },
    });
    try {
      await client.connect(transport);
      assert.equal(client.getNegotiatedProtocolVersion(), version);
      const { tools } = await client.listTools();
      assert.deepEqual(tools.map(tool => tool.name).sort(), ['capture_unet', 'compare_inputs', 'import_bundled_example', 'inspect_capture', 'inspect_model_file', 'list_captures', 'list_model_formats', 'plan_ablation', 'read_evidence', 'run_ablation']);
      for (const tool of tools) assert.equal(tool.annotations.readOnlyHint, !['capture_unet', 'import_bundled_example', 'plan_ablation', 'run_ablation'].includes(tool.name));
      const capture = tools.find(tool => tool.name === 'capture_unet');
      assert.ok(capture.inputSchema.required.includes('confirm'));
      assert.equal(capture.inputSchema.properties.confirm.const, true);
      const { resources } = await client.listResources();
      const names = resources.map(resource => resource.name).sort();
      assert.deepEqual(names, [...originalNames, ...distributionNames].sort());
      for (const resource of resources) {
        const response = await client.readResource({ uri: resource.uri });
        const row = JSON.parse(response.contents[0].text);
        const tool = await client.callTool({ name: 'read_evidence', arguments: { uri: resource.uri } });
        assert.deepEqual(tool.structuredContent.evidence, row);
        assert.equal(row.uri, resource.uri);
        assert.equal(row.origin, 'synthetic');
        if (row.port === 'encoder_skip') assert.equal(Object.hasOwn(row, 'value'), false);
        if (row.port === 'decoder_upsample') assert.equal(row.value, 0);
        if (resource.name.startsWith('checkpoint-')) assert.equal(row.trace.length, 3);
        if (resource.name.startsWith('distribution-')) {
          const selection = `${row.model}/${row.step ?? 'static'}/${row.metric}`;
          assert.deepEqual(row, distributionRecords.get(selection));
          assert.equal(resource.name, `distribution-${selection.replaceAll('/', '-')}`);
          assert.equal(row.branches.length, 2);
          assert.notEqual(row.branches[0].id, row.branches[1].id);
          assert.notDeepEqual(row.branches[0].values, row.branches[1].values);
          if (row.model === 'unet') {
            assert.deepEqual(row.branches.map(branch => branch.id), ['encoder_skip', 'decoder_upsample']);
          }
          for (const { id, values } of row.branches) {
            assert.equal(values.length, 16);
            assert.ok(values.every(Number.isFinite));
            if (row.model === 'unet' && row.metric === 'activation' && id === 'encoder_skip') {
              assert.ok(values.every(value => value >= 0));
              assert.ok(values.filter(value => value === 0).length >= values.length / 2);
            } else {
              assert.ok(values.some(value => value < 0));
            }
            assert.ok(values.some(value => value > 0));
            assert.ok(values.includes(0));
            assert.ok(new Set(values).size < values.length);
          }
        }
        if (process.argv.includes('--jsonl')) console.log(JSON.stringify({ version, row }));
      }
      const missing = await client.callTool({ name: 'read_evidence', arguments: { uri: 'fixture://missing' } });
      assert.equal(missing.isError, true);
      const empty = await client.callTool({ name: 'list_captures', arguments: {} });
      assert.deepEqual(empty.structuredContent, { captures: [] });
      await writeFile(mockStore, JSON.stringify({ captures: [mockCapture] }));
      const listed = await client.callTool({ name: 'list_captures', arguments: {} });
      assert.deepEqual(listed.structuredContent, { captures: [mockCapture] });
      assert.deepEqual(JSON.parse(listed.content[0].text), listed.structuredContent);
      const updated = await client.listResources();
      assert.equal(updated.resources.length, resources.length + 1);
      assert.ok(updated.resources.some(resource => resource.uri === mockUri));
      const inspection = await client.callTool({ name: 'inspect_capture', arguments: { digest: mockDigest, layer: 'encoder.0', loss: 'pixel_mse' } });
      assert.deepEqual(inspection.structuredContent, mockLayer);
      for (const row of [mockGraph, mockLayer]) {
        const tool = await client.callTool({ name: 'read_evidence', arguments: { uri: row.uri } });
        assert.deepEqual(tool.structuredContent.evidence, row);
        const resource = await client.readResource({ uri: row.uri });
        assert.deepEqual(JSON.parse(resource.contents[0].text), row);
      }
      if (!process.argv.includes('--jsonl')) console.log(`${version} passed for all ${resources.length} public records and mocked capture discovery and inspection.`);
    } finally {
      await client.close();
    }
  }
} finally {
  await rm(mockDir, { recursive: true, force: true });
}
