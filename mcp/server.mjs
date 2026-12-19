#!/usr/bin/env node
/**
 * Cloud Atlas — Minimal Local MCP Server (stdio JSON-RPC 2.0, zero external dependencies)
 * Enables any coding agent (Claude Code, Cursor, Antigravity, Windsurf, etc.) to:
 *   1. Describe skies semantically and get deterministic recipes + shareable URLs
 *   2. Render & export real 360° Radiance .hdr HDRIs and .png previews directly into a game/web project
 *   3. Iterate on an existing sky recipe file with natural-language or numeric deltas
 *   4. Retrieve copy-paste integration code for Three.js, Unity, Unreal Engine, and Blender
 */

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import {
  TIME_PRESETS,
  WEATHER_REGIMES,
  buildShareUrl,
  getEngineIntegrationSnippet,
  parseSemanticSkyPrompt,
} from '../cli/sky-recipe.mjs';
import { renderSkyAssets } from '../cli/render-headless.mjs';

const SERVER_INFO = {
  name: 'cloud-atlas-sky-factory',
  version: '1.0.0',
};

const TOOLS = [
  {
    name: 'describe_sky',
    description:
      'Compile a natural-language sky description (English or French) + optional seed into a deterministic Cloud Atlas SkyRecipe JSON and shareable preview URL.',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: 'Semantic sky description (e.g. "golden hour cumulus with sun piercing cloud edges")' },
        seed: { type: ['number', 'string'], description: 'Optional numeric or string seed' },
        baseUrl: { type: 'string', description: 'Optional hosted demo URL prefix for share link' },
      },
      required: ['prompt'],
    },
  },
  {
    name: 'list_sky_presets',
    description: 'List built-in time-of-day presets (Dawn..Blue Hour) and weather formations (Fair, Broken, Overcast, Storm).',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'export_sky',
    description:
      'Generate and export real sky assets (360° Linear Radiance .hdr HDRI, .png preview, and .recipe.json) directly into a target project directory using the local WebGL2 volumetric engine.',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: 'Natural-language sky description' },
        seed: { type: ['number', 'string'], description: 'Optional deterministic seed' },
        outDir: { type: 'string', description: 'Absolute or relative destination folder (e.g. "./public/skies")' },
        name: { type: 'string', description: 'Base filename without extension (default: sky-seed-<seed>)' },
        exportHdr: { type: 'boolean', description: 'Export 360° Radiance .hdr HDRI (default: true)' },
        exportPng: { type: 'boolean', description: 'Export .png preview screenshot (default: true)' },
        hdrWidth: { type: 'number', description: 'HDRI width in pixels (default: 2048; height is width/2)' },
        engine: { type: 'string', enum: ['threejs', 'unity', 'unreal', 'blender'], description: 'Optional engine integration snippet to include' },
      },
      required: ['prompt', 'outDir'],
    },
  },
  {
    name: 'iterate_sky',
    description:
      'Modify an existing .recipe.json sky file using a natural-language delta (e.g. "lower sun to dusk, more breaks, crisper cumulus") and optionally re-render PNG/HDRI.',
    inputSchema: {
      type: 'object',
      properties: {
        recipePath: { type: 'string', description: 'Path to existing *.recipe.json file' },
        deltaPrompt: { type: 'string', description: 'Natural-language modification to apply' },
        seed: { type: ['number', 'string'], description: 'Optional new seed' },
        render: { type: 'boolean', description: 'Re-render PNG and .hdr after updating recipe (default: true)' },
        hdrWidth: { type: 'number', description: 'HDRI width if rendering (default: 2048)' },
      },
      required: ['recipePath', 'deltaPrompt'],
    },
  },
  {
    name: 'get_engine_snippet',
    description: 'Return ready-to-paste HDRI skybox integration code for Three.js, Unity, Unreal Engine, or Blender.',
    inputSchema: {
      type: 'object',
      properties: {
        engine: { type: 'string', enum: ['threejs', 'unity', 'unreal', 'blender'] },
        hdrFilename: { type: 'string', description: 'Filename of the exported .hdr asset' },
      },
      required: ['engine'],
    },
  },
];

function sendMessage(msg) {
  process.stdout.write(JSON.stringify(msg) + '\n');
}

function sendResult(id, result) {
  sendMessage({ jsonrpc: '2.0', id, result });
}

function sendError(id, code, message) {
  sendMessage({ jsonrpc: '2.0', id, error: { code, message } });
}

async function handleToolCall(name, args = {}) {
  switch (name) {
    case 'list_sky_presets': {
      return {
        content: [
          {
            type: 'text',
            text: JSON.stringify({ timePresets: TIME_PRESETS, weatherRegimes: WEATHER_REGIMES }, null, 2),
          },
        ],
      };
    }

    case 'describe_sky': {
      const recipe = parseSemanticSkyPrompt(args.prompt || '', args.seed !== undefined ? { seed: args.seed } : {});
      const shareUrl = buildShareUrl(recipe, args.baseUrl || 'http://127.0.0.1:4173/');
      return {
        content: [{ type: 'text', text: JSON.stringify({ recipe, shareUrl }, null, 2) }],
      };
    }

    case 'get_engine_snippet': {
      const snippet = getEngineIntegrationSnippet(args.engine || 'threejs', args.hdrFilename || 'sky.hdr');
      return {
        content: [{ type: 'text', text: snippet }],
      };
    }

    case 'export_sky': {
      const recipe = parseSemanticSkyPrompt(args.prompt || '', args.seed !== undefined ? { seed: args.seed } : {});
      const outDir = path.resolve(process.cwd(), String(args.outDir || './sky-exports'));
      const baseName = String(args.name || `sky-seed-${recipe.seed}`);
      const hdrWidth = Number(args.hdrWidth) || 2048;
      const hdrHeight = Math.max(256, Math.round(hdrWidth / 2));

      const outputs = await renderSkyAssets({
        recipe,
        outDir,
        name: baseName,
        exportHdr: args.exportHdr !== false,
        exportPng: args.exportPng !== false,
        hdrWidth,
        hdrHeight,
      });

      const payload = {
        recipe,
        shareUrl: buildShareUrl(recipe),
        outputs,
        snippet: args.engine ? getEngineIntegrationSnippet(args.engine, `${baseName}.hdr`) : undefined,
      };
      return {
        content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }],
      };
    }

    case 'iterate_sky': {
      const recipePath = path.resolve(process.cwd(), String(args.recipePath));
      if (!fs.existsSync(recipePath)) {
        throw new Error(`Recipe file not found: ${recipePath}`);
      }
      const prev = JSON.parse(fs.readFileSync(recipePath, 'utf8'));
      const base = args.seed !== undefined ? { ...prev, seed: args.seed } : prev;
      const nextRecipe = parseSemanticSkyPrompt(args.deltaPrompt || '', base);
      const outDir = path.dirname(recipePath);
      const baseName = path.basename(recipePath, '.recipe.json');

      let outputs = { recipePath };
      if (args.render !== false) {
        const hdrWidth = Number(args.hdrWidth) || 2048;
        outputs = await renderSkyAssets({
          recipe: nextRecipe,
          outDir,
          name: baseName,
          exportHdr: true,
          exportPng: true,
          hdrWidth,
          hdrHeight: Math.max(256, Math.round(hdrWidth / 2)),
        });
      } else {
        fs.writeFileSync(recipePath, JSON.stringify(nextRecipe, null, 2) + '\n', 'utf8');
      }

      return {
        content: [
          {
            type: 'text',
            text: JSON.stringify({ recipe: nextRecipe, shareUrl: buildShareUrl(nextRecipe), outputs }, null, 2),
          },
        ],
      };
    }

    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on('line', async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req;
  try {
    req = JSON.parse(trimmed);
  } catch {
    return;
  }

  const { id, method, params } = req;
  try {
    if (method === 'initialize') {
      sendResult(id, {
        protocolVersion: '2024-11-05',
        capabilities: { tools: {} },
        serverInfo: SERVER_INFO,
      });
    } else if (method === 'notifications/initialized') {
      // No response needed for notification
    } else if (method === 'ping') {
      sendResult(id, {});
    } else if (method === 'tools/list') {
      sendResult(id, { tools: TOOLS });
    } else if (method === 'tools/call') {
      const result = await handleToolCall(params?.name, params?.arguments);
      sendResult(id, result);
    } else if (id !== undefined) {
      sendError(id, -32601, `Method not found: ${method}`);
    }
  } catch (err) {
    if (id !== undefined) {
      sendError(id, -32000, err instanceof Error ? err.message : String(err));
    }
  }
});
