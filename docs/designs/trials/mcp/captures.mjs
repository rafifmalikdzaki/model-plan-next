import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { ResourceTemplate } from '@modelcontextprotocol/server';
import { z } from 'zod';

const repoRoot = fileURLToPath(new URL('../../../../', import.meta.url));
const store = resolve(repoRoot, process.env.MODEL_PLAN_STORE || '.model-plan/captures');
const launcher = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python';
const environment = resolve(process.env.VIRTUAL_ENV || resolve(repoRoot, '.model-plan/venv'), launcher);
const python = process.env.MODEL_PLAN_PYTHON || (existsSync(environment) ? environment : 'python3');
const runFile = promisify(execFile);
const digest = z.string().regex(/^[a-f0-9]{64}$/);
const identifier = z.string().min(1).max(4096).regex(/^[^\u0000-\u001f\u007f]+$/u);
const inspectSchema = z.strictObject({ digest, layer: identifier.optional(), loss: identifier.optional() });
const readAnnotations = { readOnlyHint: true, destructiveHint: false, openWorldHint: false };
const jsonMetadata = { mimeType: 'application/json' };

async function runCli(args) {
  let stdout;
  try {
    ({ stdout } = await runFile(python, ['-m', 'model_plan', '--store', store, ...args], {
      cwd: repoRoot,
      timeout: 120_000,
      maxBuffer: 8 * 1024 * 1024,
    }));
  } catch (error) {
    const details = error.stderr?.trim().split('\n').at(-1) || error.code || 'process failed';
    throw new Error(`Model Plan ${args[0]} failed (${details}).`);
  }
  try {
    return JSON.parse(stdout);
  } catch {
    throw new Error(`Model Plan ${args[0]} returned invalid JSON.`);
  }
}

const listCaptures = () => runCli(['list']);

function inspectCapture({ digest, layer, loss }) {
  const args = ['inspect', digest];
  if (layer) args.push('--layer=' + layer);
  if (loss) args.push('--loss=' + loss);
  return runCli(args);
}

export function readCaptureEvidence(uri) {
  const match = /^model-plan:\/\/capture\/([a-f0-9]{64})(?:\/layers\/([^/?#]+))?(?:\?loss=([^&#]+))?$/.exec(uri);
  if (!match) throw new Error('Unknown evidence URI');
  const [, digest, layer, loss] = match;
  const result = inspectSchema.safeParse({
    digest,
    layer: layer && decodeURIComponent(layer),
    loss: loss && decodeURIComponent(loss),
  });
  if (!result.success) throw new Error('Invalid capture evidence URI');
  return inspectCapture(result.data);
}

function jsonTool(handler) {
  return async (args) => {
    try {
      const result = await handler(args);
      return { structuredContent: result, content: [{ type: 'text', text: JSON.stringify(result) }] };
    } catch (error) {
      return { isError: true, content: [{ type: 'text', text: error.message }] };
    }
  };
}

export function registerCaptureTools(server) {
  server.registerTool('list_model_formats', {
    description: 'List native graph and weight file formats that Model Plan can inspect.',
    inputSchema: z.strictObject({}),
    annotations: readAnnotations,
  }, jsonTool(() => runCli(['formats'])));
  server.registerTool('inspect_model_file', {
    description: 'Read static metadata from a local model file or checkpoint directory. Select one node or tensor by its exact ID, or request a compact summary.',
    inputSchema: z.strictObject({
      path: z.string().min(1).max(4096),
      format: z.string().min(1).max(64).optional(),
      node: z.string().min(1).optional(),
      tensor: z.string().min(1).optional(),
      summary: z.boolean().optional(),
    }),
    annotations: readAnnotations,
  }, jsonTool(({path, format, node, tensor, summary}) => {
    if ([node !== undefined, tensor !== undefined, Boolean(summary)].filter(Boolean).length > 1) {
      throw new Error('Choose one node, one tensor, or the summary');
    }
    const args = ['open-model'];
    if (format) args.push('--format=' + format);
    if (node) args.push('--node=' + node);
    if (tensor) args.push('--tensor=' + tensor);
    if (summary) args.push('--summary');
    args.push('--', path);
    return runCli(args);
  }));
  server.registerTool('list_captures', {
    description: 'List saved measured captures and their evidence URIs.',
    inputSchema: z.strictObject({}),
    annotations: readAnnotations,
  }, jsonTool(listCaptures));
  server.registerTool('inspect_capture', {
    description: 'Read a saved capture by its digest. Optionally select one layer and/or loss.',
    inputSchema: inspectSchema,
    annotations: readAnnotations,
  }, jsonTool(inspectCapture));
  const localFile = z.string().min(1).max(4096).optional();
  server.registerTool('capture_unet', {
    description: 'Only upon a user request, run one CPU forward pass and measure loss gradients. Optional trusted local files specify matching U-Net weights and an input/target pair.',
    inputSchema: z.strictObject({
      confirm: z.literal(true), seed: z.int().min(0).max(2147483647).optional(),
      checkpoint: localFile, inputs: localFile, targets: localFile,
    }),
    annotations: { readOnlyHint: false, destructiveHint: false, openWorldHint: false },
  }, jsonTool(({ seed = 7, checkpoint, inputs, targets }) => {
    if (Boolean(inputs) !== Boolean(targets)) throw new Error('Supply both inputs and targets');
    const args = ['capture', '--seed', String(seed)];
    for (const [option, path] of Object.entries({checkpoint, inputs, targets})) {
      if (path) args.push('--' + option, resolve(repoRoot, path));
    }
    return runCli(args);
  }));

  const list = async () => {
    try {
      await stat(store);
    } catch (error) {
      if (error.code === 'ENOENT') return { resources: [] };
      throw error;
    }
    const { captures } = await listCaptures();
    return { resources: captures.map(({ uri, digest }) => ({
      name: `capture-${digest}`, uri, ...jsonMetadata,
    })) };
  };
  const read = async (uri) => {
    const record = await readCaptureEvidence(uri.href);
    return { contents: [{ uri: uri.href, ...jsonMetadata, text: JSON.stringify(record) }] };
  };
  const base = 'model-plan://capture/{digest}';
  server.registerResource('measured-capture', new ResourceTemplate(base, { list }), jsonMetadata, read);
  server.registerResource('measured-capture-loss', new ResourceTemplate(base + '{?loss}', { list: undefined }), jsonMetadata, read);
  server.registerResource('measured-capture-layer', new ResourceTemplate(base + '/layers/{layer}', { list: undefined }), jsonMetadata, read);
  server.registerResource('measured-capture-layer-loss', new ResourceTemplate(base + '/layers/{layer}{?loss}', { list: undefined }), jsonMetadata, read);
}
