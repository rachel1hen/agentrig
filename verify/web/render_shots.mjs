// Render bone-free 3D PBR turnaround + pose views for any AgentRig `.glb` export.
//
//   node verify/web/render_shots.mjs --file out/biped.glb --outdir out/renders \
//       --json out/renders/index.json [--mode auto|character|castle]
//
// Captures frames via Playwright compositor screenshots (no WebGL `ReadPixels` /
// `toDataURL`) and stitches the contact sheet on a plain 2D HTML canvas.
//
// Exit codes: 0 captured, 1 failed, 3 blocked (no Playwright/Chromium).

import { mkdir, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join, resolve, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

import { vendor, serve, launchBrowser, readManifestFx } from './harness.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const out = { mode: 'auto' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') out.help = true;
    else if (a === '--file') out.file = argv[++i];
    else if (a === '--outdir') out.outdir = argv[++i];
    else if (a === '--json') out.json = argv[++i];
    else if (a === '--mode') out.mode = argv[++i];
    else if (a === '--fx') out.fx = argv[++i];
    else if (a === '--timeout') out.timeout = Number(argv[++i]) * 1000;
  }
  return out;
}

async function stitchSheet(browser, shotEntries) {
  const page = await browser.newPage();
  const dataUrl = await page.evaluate(async (items) => {
    // Tile geometry matches the 4:3 capture frames exactly (480x360 image area +
    // 24px label strip), so contain-fit never letterboxes a correctly-sized shot.
    const COLS = 4, TW = 480, TH = 384, LABEL_H = 24;
    const canvas = document.createElement('canvas');
    canvas.width = COLS * TW;
    canvas.height = Math.ceil(items.length / COLS) * TH;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0d1118';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const imgH = TH - LABEL_H;
    // High-quality downscale: halve on an offscreen canvas while the source is at
    // least 2x the target (box filter per step), then one smooth fit-resize. For a
    // 1280x960 shot into a 480px tile this is one 2x halve + one 0.75 scale.
    const scratch = document.createElement('canvas');
    const sctx = scratch.getContext('2d');
    const downscale = (img, targetW, targetH) => {
      let src = img;
      while (src.width >= targetW * 2 && src.height >= targetH * 2) {
        scratch.width = Math.max(1, src.width >> 1);
        scratch.height = Math.max(1, src.height >> 1);
        sctx.imageSmoothingEnabled = true;
        sctx.imageSmoothingQuality = 'high';
        sctx.clearRect(0, 0, scratch.width, scratch.height);
        sctx.drawImage(src, 0, 0, scratch.width, scratch.height);
        const step = document.createElement('canvas');
        step.width = scratch.width;
        step.height = scratch.height;
        step.getContext('2d').drawImage(scratch, 0, 0);
        src = step;
      }
      return src;
    };

    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const img = await new Promise((res, rej) => {
        const el = new Image();
        el.onload = () => res(el);
        el.onerror = rej;
        el.src = `data:image/png;base64,${item.b64}`;
      });
      const col = i % COLS;
      const row = Math.floor(i / COLS);
      const fitted = downscale(img, TW, imgH);
      // Aspect-preserving contain-fit, centred: never squash, never letterbox.
      const scale = Math.min(TW / fitted.width, imgH / fitted.height);
      const drawW = Math.max(1, Math.round(fitted.width * scale));
      const drawH = Math.max(1, Math.round(fitted.height * scale));
      const drawX = col * TW + Math.floor((TW - drawW) / 2);
      const drawY = row * TH + Math.floor((imgH - drawH) / 2);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(fitted, drawX, drawY, drawW, drawH);
      ctx.fillStyle = '#0d1118';
      ctx.fillRect(col * TW, row * TH + imgH, TW, LABEL_H);
      ctx.fillStyle = '#cfd8e8';
      ctx.font = 'bold 14px monospace';
      const label = `${i + 1} ${item.name}${item.clip ? ' [' + item.clip + ']' : ''}`;
      ctx.fillText(label, col * TW + 10, row * TH + TH - 8);
    }
    return canvas.toDataURL('image/png');
  }, shotEntries);
  await page.close();
  return Buffer.from(dataUrl.split(',')[1], 'base64');
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log('usage: node render_shots.mjs --file <glb> [--outdir dir] [--json out.json] [--mode auto|character|castle]');
    return 0;
  }
  if (!args.file) { console.error('FAIL: --file is required'); return 1; }
  const glbPath = resolve(args.file);
  if (!existsSync(glbPath)) { console.error(`FAIL: no such file ${glbPath}`); return 1; }

  if (args.mode === 'castle') {
    const fwd = [join(HERE, 'castle_shots.mjs'), '--file', glbPath];
    if (args.outdir) fwd.push('--outdir', args.outdir);
    if (args.json) fwd.push('--json', args.json);
    if (args.fx) fwd.push('--fx', args.fx);
    const res = spawnSync(process.execPath, fwd, { stdio: 'inherit' });
    return res.status ?? 1;
  }

  const outdir = resolve(args.outdir || 'renders');
  await mkdir(join(outdir, 'shots'), { recursive: true });

  let browser;
  try {
    browser = await launchBrowser();
  } catch (e) {
    const msg = e && e.message ? e.message.split('\n')[0] : String(e);
    console.log(`BLOCKED: cannot launch Chromium (${msg}). Run \`npx playwright install chromium\` first.`);
    return 3;
  }

  try {
    await vendor(HERE);
    const server = await serve(HERE, glbPath);
    const page = await browser.newPage();
    // 1:1 with the page's supersampled WebGL buffer (1280x960), so every
    // compositor screenshot IS the full render frame with no crop or letterbox.
    await page.setViewportSize({ width: 1280, height: 960 });
    page.on('console', (m) => { if (m.type() === 'error') console.error(`[page:error] ${m.text()}`); });
    page.on('pageerror', (e) => console.error(`[pageerror] ${e.message}`));
    const fxSpec = args.fx || await readManifestFx(glbPath) || (args.mode === 'architecture' ? 'architecture' : '');
    const fxQuery = fxSpec ? `&fx=${encodeURIComponent(typeof fxSpec === 'string' ? fxSpec : JSON.stringify(fxSpec))}` : '';
    const url = `http://127.0.0.1:${server.address().port}/shots.html?glb=/glb${fxQuery}`;
    await page.goto(url, { waitUntil: 'domcontentloaded' });

    const timeout = args.timeout || 180000;
    const ready = await page.waitForFunction(
      () => window.__STUDIO__ && window.__STUDIO__.ready === true, null, { timeout }
    ).then(() => true).catch((e) => ({ ok: false, error: `page timed out: ${e.message}` }));

    if (ready !== true) {
      await server.close();
      console.error(`FAIL: beauty shots failed (${ready.error})`);
      return 1;
    }

    const meta = await page.evaluate(() => ({
      ok: window.__STUDIO__.ok,
      error: window.__STUDIO__.error,
      views: window.__STUDIO__.views,
      clips: window.__STUDIO__.clips,
      size: window.__STUDIO__.size,
    }));
    if (!meta || meta.ok !== true) {
      await server.close();
      console.error(`FAIL: beauty shots failed (${(meta && meta.error) || 'unknown'})`);
      return 1;
    }

    // Warm up shader compilation + texture uploads across two compositor frames.
    await page.evaluate(() => window.__STUDIO__.render(0));
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.evaluate(() => new Promise((r) => setTimeout(r, 250)));

    const shotEntries = [];
    for (let i = 0; i < meta.views.length; i++) {
      const v = meta.views[i];
      await page.evaluate((idx) => {
        window.__STUDIO__.render(idx);
      }, i);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      const shotPath = join(outdir, 'shots', `${v.name}.png`);
      const buf = await page.screenshot({ path: shotPath });
      shotEntries.push({ name: v.name, clip: v.clip, b64: buf.toString('base64') });
    }
    await server.close();
    await page.close();

    const sheetPath = join(outdir, 'beauty.contact.png');
    await writeFile(sheetPath, await stitchSheet(browser, shotEntries));

    const index = {
      file: basename(glbPath),
      ok: true,
      mode: 'character',
      views: meta.views.map((v) => v.name),
      clips: meta.clips,
      size_m: meta.size,
      contact_sheet: sheetPath,
    };
    console.log(`3D beauty renders: ${meta.views.length} views + beauty.contact.png (${basename(glbPath)})`);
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
