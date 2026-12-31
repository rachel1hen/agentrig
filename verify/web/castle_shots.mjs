// Capture named views of an exported castle for the vision judge.
//
//   node castle_shots.mjs --file out/castle.glb --outdir castle-shots \
//       --json castle-shots/index.json
//
// The engine's own contact sheet is one exterior render, so a judge could never
// see an interior. This drives the same three.js harness as the import oracle
// (verify/web/harness.mjs), moves a camera through the model, and writes one
// PNG per viewpoint plus a labelled contact sheet.
//
// Exit codes: 0 captured, 1 nothing captured, 3 blocked (no Playwright/Chromium).

import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve, basename } from 'node:path';
import { fileURLToPath } from 'node:url';

import { vendor, serve, launchBrowser, readManifestFx } from './harness.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--help' || argv[i] === '-h') out.help = true;
    else if (argv[i] === '--file') out.file = argv[++i];
    else if (argv[i] === '--outdir') out.outdir = argv[++i];
    else if (argv[i] === '--json') out.json = argv[++i];
    else if (argv[i] === '--fx') out.fx = argv[++i];
    else if (argv[i] === '--timeout') out.timeout = Number(argv[++i]) * 1000;
  }
  return out;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log('usage: node castle_shots.mjs --file <glb> [--outdir dir] [--json out.json]');
    return 0;
  }
  if (!args.file) { console.error('FAIL: --file is required'); return 1; }
  const glbPath = resolve(args.file);
  const outdir = resolve(args.outdir || 'castle-shots');
  await mkdir(join(outdir, 'shots'), { recursive: true });

  let browser;
  try {
    browser = await launchBrowser();
  } catch (e) {
    const msg = e && e.message ? e.message.split('\n')[0] : String(e);
    console.log(`BLOCKED: cannot launch Chromium (${msg}). ` +
      'Run `npx playwright install chromium` first.');
    return 3;
  }

  try {
    await vendor(HERE);
    const server = await serve(HERE, glbPath);
    const page = await browser.newPage();
    // 1:1 with castle.html's supersampled WebGL buffer (1280x840): frames are
    // captured via `toDataURL` (buffer-faithful), and the viewport is set to the
    // same size so layout, clearances and any compositor fallback all stay exact.
    await page.setViewportSize({ width: 1280, height: 840 });
    page.on('pageerror', (e) => console.error(`[pageerror] ${e.message}`));
    const fxSpec = args.fx || await readManifestFx(glbPath) || 'castle';
    const fxParam = encodeURIComponent(typeof fxSpec === 'string' ? fxSpec : JSON.stringify(fxSpec));
    const url = `http://127.0.0.1:${server.address().port}/castle.html?glb=/glb&fx=${fxParam}`;
    console.log(`castle views: ${basename(glbPath)}`);
    await page.goto(url, { waitUntil: 'domcontentloaded' });

    const timeout = args.timeout || 180000;
    const reported = await page.waitForFunction(
      () => window.__CASTLE_SHOTS__ !== undefined, null, { timeout }
    ).then(() => true).catch((e) => ({ ok: false, errors: [`page never reported: ${e.message}`] }));

    const result = reported === true
      ? await page.evaluate(() => window.__CASTLE_SHOTS__)
      : reported;
    await server.close();

    if (!result || result.ok !== true) {
      console.error(`FAIL: no castle views (${(result && result.error) || 'unknown'})`);
      return 1;
    }

    for (const shot of result.shots) {
      const name = `shots/${shot.name}.png`;
      await writeFile(join(outdir, name), Buffer.from(shot.data.split(',')[1], 'base64'));
    }
    await writeFile(join(outdir, 'castle.contact.png'),
      Buffer.from(result.sheet.split(',')[1], 'base64'));

    const index = {
      file: basename(glbPath),
      ok: true,
      views: result.shots.map((s) => s.name),
      size_m: result.size,
      centre_m: result.centre,
      contact_sheet: 'castle.contact.png',
    };
    const lines = result.size.map((v) => v.toFixed(2)).join(' x ');
    console.log(`  extent       ${lines} m\n  views        ${index.views.join(', ')}`);
    console.log(`PASS: ${result.count} named views and a labelled contact sheet`);

    if (args.json) {
      await mkdir(resolve(args.json, '..'), { recursive: true });
      await writeFile(resolve(args.json), `${JSON.stringify(index, null, 2)}\n`, 'utf8');
    }
    return 0;
  } finally {
    await browser.close().catch(() => {});
  }
}

const code = await main();
process.exit(code);