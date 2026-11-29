import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { McpServer } from '@modelcontextprotocol/server';
import { serveStdio } from '@modelcontextprotocol/server/stdio';
import { z } from 'zod';
import { readCaptureEvidence, registerCaptureTools } from './captures.mjs';

async function readFixture(filename, family) {
  const bytes = await readFile(new URL('../../fixtures/' + filename, import.meta.url));
  const digest = createHash('sha256').update(bytes).digest('hex');
  return { data: JSON.parse(bytes), uri: 'fixture://' + family + '/sha256/' + digest, digest };
}

const merge = await readFixture('unet-decoder.json', 'synthetic-unet');
const series = await readFixture('unet-checkpoints.json', 'synthetic-unet-checkpoints');
const distributions = await readFixture('tensor-distributions.json', 'synthetic-tensor-distributions');
const evidence = new Map();

for (const [port, operand] of Object.entries(merge.data.ports)) {
  const uri = merge.uri + '/' + port;
  const fixture = merge.data;
  const gradient = Object.hasOwn(operand, 'gradientL2')
    ? { availability: 'defined', value: operand.gradientL2 }
    : { availability: 'unavailable', reason: 'source_field_missing' };
  evidence.set(uri, {
    schemaVersion: fixture.schemaVersion, origin: fixture.origin, fixtureId: fixture.fixtureId,
    modelFamily: fixture.modelFamily, invocation: fixture.invocation, operation: fixture.operation,
    lossLabel: fixture.lossLabel, port, label: operand.label, inputShape: operand.inputShape,
    shapeAxes: fixture.shapeAxes, metric: 'gradient_l2_norm', scope: 'whole_input_tensor',
    ...gradient, note: operand.gradientNote, uri,
    source: { uri: merge.uri, sha256: merge.digest, pointer: '/ports/' + port, metricField: 'gradientL2' },
  });
}

for (const record of series.data.checkpoints) {
  const uri = series.uri + '/step/' + record.step;
  evidence.set(uri, {
    step: record.step, origin: series.data.origin, uri, matchedRegion: series.data.matchedRegion,
    paths: record.paths, trace: series.data.traceSites.map((site, i) => ({ site, ...record.trace[i] })),
    ablations: record.ablations, loss: series.data.loss, intervention: series.data.intervention,
  });
}

for (const record of distributions.data.records) {
  const uri = `${distributions.uri}/${record.model}/${record.step ?? 'static'}/${record.metric}`;
  evidence.set(uri, { ...record, origin: distributions.data.origin, uri });
}

serveStdio(() => {
  const server = new McpServer({ name: 'model-plan-design-preview', version: '0.1.0' });
  for (const [uri, row] of evidence) {
    const name = row.branches
      ? `distribution-${row.model}-${row.step ?? 'static'}-${row.metric}`
      : row.port ?? 'checkpoint-' + row.step;
    server.registerResource(name, uri, { mimeType: 'application/json' }, () => ({
      contents: [{ uri, mimeType: 'application/json', text: JSON.stringify(row) }],
    }));
  }
  server.registerTool('read_evidence', {
    description: 'Read a saved teaching record or measured capture using its exact evidence URI.',
    inputSchema: z.object({ uri: z.string() }),
    annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
  }, async ({ uri }) => {
    try {
      const record = evidence.get(uri) ?? await readCaptureEvidence(uri);
      return { structuredContent: { evidence: record }, content: [{ type: 'text', text: JSON.stringify(record) }] };
    } catch (error) {
      return { isError: true, content: [{ type: 'text', text: error.message }] };
    }
  });
  registerCaptureTools(server);
  return server;
});
