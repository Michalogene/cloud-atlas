#!/usr/bin/env node
/**
 * Cloud Atlas Sky Factory CLI
 * Zero-cost, 100% local CLI for developers & coding agents to describe, iterate, and export
 * real volumetric skies (.hdr 360° Radiance HDRI, .png preview, .recipe.json, shareable URLs).
 */

import fs from 'node:fs';
import path from 'node:path';
import {
  TIME_PRESETS,
  WEATHER_REGIMES,
  buildShareUrl,
  getEngineIntegrationSnippet,
  parseSemanticSkyPrompt,
} from './sky-recipe.mjs';
import { renderSkyAssets } from './render-headless.mjs';

function parseArgs(argv) {
  const positional = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        flags[key] = true;
      } else {
        flags[key] = next;
        i++;
      }
    } else {
      positional.push(a);
    }
  }
  return { positional, flags };
}

function parseDims(raw, fallbackW, fallbackH) {
  if (!raw || typeof raw !== 'string') return [fallbackW, fallbackH];
  const m = raw.match(/^(\d+)x(\d+)$/i);
  if (!m) return [fallbackW, fallbackH];
  return [Number(m[1]), Number(m[2])];
}

function printHelp() {
  console.log(`Cloud Atlas — Sky Factory CLI (100% local, MIT open source)

Usage:
  skyfactory describe "<prompt>" [--seed 42] [--base-url https://...]
  skyfactory export   "<prompt>" --out ./skies [--name sunset] [--seed 42] [--hdr 2048x1024] [--no-hdr] [--no-png] [--snippet threejs|unity|unreal|blender]
  skyfactory iterate  <recipe.json> "<delta prompt>" [--out ./skies] [--render]
  skyfactory presets

Examples:
  node cli/skyfactory.mjs describe "dramatic golden hour cumulus with sun piercing cloud edges" --seed 42017
  node cli/skyfactory.mjs export "credible dusk cumulus over alpine sky" --out ./sky-exports --hdr 2048x1024 --snippet threejs
  node cli/skyfactory.mjs iterate ./sky-exports/sky-seed-42017.recipe.json "lower sun to dusk, more breaks" --render
`);
}

async function main() {
  const { positional, flags } = parseArgs(process.argv.slice(2));
  const cmd = positional[0];

  if (!cmd || cmd === 'help' || flags.help) {
    printHelp();
    return;
  }

  if (cmd === 'presets') {
    console.log(
      JSON.stringify(
        {
          timePresets: TIME_PRESETS,
          weatherRegimes: WEATHER_REGIMES,
        },
        null,
        2
      )
    );
    return;
  }

  if (cmd === 'describe') {
    const prompt = positional.slice(1).join(' ');
    const base = {};
    if (flags.seed !== undefined) base.seed = flags.seed;
    if (flags.time !== undefined) base.timeOfDay = Number(flags.time);
    if (flags.sunEl !== undefined) base.sunElevation = Number(flags.sunEl);
    if (flags.sunAz !== undefined) base.sunAzimuth = Number(flags.sunAz);
    if (flags.cov !== undefined) base.coverage = Number(flags.cov);
    if (flags.brk !== undefined) base.breaks = Number(flags.brk);
    const recipe = parseSemanticSkyPrompt(prompt, base);
    const url = buildShareUrl(recipe, flags['base-url'] || 'http://127.0.0.1:4173/');
    console.log(JSON.stringify({ prompt, recipe, url }, null, 2));
    return;
  }

  if (cmd === 'export') {
    const prompt = positional.slice(1).join(' ');
    const base = {};
    if (flags.seed !== undefined) base.seed = flags.seed;
    if (flags.time !== undefined) base.timeOfDay = Number(flags.time);
    if (flags.sunEl !== undefined) base.sunElevation = Number(flags.sunEl);
    if (flags.sunAz !== undefined) base.sunAzimuth = Number(flags.sunAz);
    if (flags.cov !== undefined) base.coverage = Number(flags.cov);
    if (flags.brk !== undefined) base.breaks = Number(flags.brk);

    const recipe = parseSemanticSkyPrompt(prompt, base);
    const outDir = path.resolve(process.cwd(), String(flags.out || './sky-exports'));
    const name = String(flags.name || `sky-seed-${recipe.seed}`);
    const [hdrWidth, hdrHeight] = parseDims(flags.hdr, 2048, 1024);
    const [pngWidth, pngHeight] = parseDims(flags.size, 1280, 720);

    const outputs = await renderSkyAssets({
      recipe,
      outDir,
      name,
      exportPng: !flags['no-png'],
      exportHdr: !flags['no-hdr'],
      hdrWidth,
      hdrHeight,
      pngWidth,
      pngHeight,
      quality: String(flags.quality || 'high'),
    });

    const result = {
      prompt,
      recipe,
      shareUrl: buildShareUrl(recipe, flags['base-url'] || 'http://127.0.0.1:4173/'),
      outputs,
    };

    if (flags.snippet) {
      result.snippet = getEngineIntegrationSnippet(flags.snippet, `${name}.hdr`);
    }

    console.log(JSON.stringify(result, null, 2));
    return;
  }

  if (cmd === 'iterate') {
    const recipeFile = positional[1];
    const deltaPrompt = positional.slice(2).join(' ');
    if (!recipeFile || !fs.existsSync(recipeFile)) {
      console.error(`Recipe file not found: ${recipeFile}`);
      process.exit(1);
    }
    const prev = JSON.parse(fs.readFileSync(recipeFile, 'utf8'));
    const overrides = { ...prev };
    if (flags.seed !== undefined) overrides.seed = flags.seed;
    const nextRecipe = parseSemanticSkyPrompt(deltaPrompt, overrides);

    const outDir = path.resolve(process.cwd(), String(flags.out || path.dirname(recipeFile)));
    const name = String(flags.name || path.basename(recipeFile, '.recipe.json'));

    if (flags.render) {
      const [hdrWidth, hdrHeight] = parseDims(flags.hdr, 2048, 1024);
      const outputs = await renderSkyAssets({
        recipe: nextRecipe,
        outDir,
        name,
        exportPng: !flags['no-png'],
        exportHdr: !flags['no-hdr'],
        hdrWidth,
        hdrHeight,
      });
      console.log(JSON.stringify({ recipe: nextRecipe, outputs }, null, 2));
    } else {
      const target = path.join(outDir, `${name}.recipe.json`);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(target, JSON.stringify(nextRecipe, null, 2) + '\n', 'utf8');
      console.log(
        JSON.stringify(
          {
            recipe: nextRecipe,
            recipePath: target,
            shareUrl: buildShareUrl(nextRecipe, flags['base-url'] || 'http://127.0.0.1:4173/'),
          },
          null,
          2
        )
      );
    }
    return;
  }

  console.error(`Unknown command: ${cmd}`);
  printHelp();
  process.exit(1);
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
