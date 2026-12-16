// Headless Three.js + Playwright animated multi-shot 3D renderer for `agentrig-video`.
// Supports multi-worker parallel Chromium frame rendering (`--workers N`, default auto up to 4).
//
// Usage:
//   node verify/web/render_video_3d.mjs --glb model.glb --plan shot_plan.json \
//       [--lipsync lipsync.json] --outdir out/ [--diagnostic-only] [--scale 0.5] [--workers 4]
//
// Exit codes: 0 rendered, 1 failed, 3 blocked (Playwright/Chromium unavailable).

import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { availableParallelism, cpus } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { vendor, launchBrowser } from './harness.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const MIME = {
  '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript',
  '.json': 'application/json', '.png': 'image/png', '.glb': 'model/gltf-binary',
};

function defaultWorkers() {
  const n = typeof availableParallelism === 'function' ? availableParallelism() : (cpus()?.length || 2);
  return Math.max(1, Math.min(4, n));
}

function parseArgs(argv) {
  const out = { diagnosticOnly: false, scale: 0.5, workers: 0 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--glb') out.glb = argv[++i];
    else if (a === '--plan') out.plan = argv[++i];
    else if (a === '--lipsync') out.lipsync = argv[++i];
    else if (a === '--outdir') out.outdir = argv[++i];
    else if (a === '--diagnostic-only') out.diagnosticOnly = true;
    else if (a === '--scale') out.scale = Number(argv[++i]) || 0.5;
    else if (a === '--workers') out.workers = Math.max(0, Math.min(8, Number(argv[++i]) || 0));
  }
  return out;
}

function serveVideoStage(root, glbPath, planPath, lipsyncPath, actorGlbMap = {}) {
  // Cache static assets in memory so parallel Chromium workers hit zero disk contention.
  const cache = new Map();
  async function readCached(file) {
    if (cache.has(file)) return cache.get(file);
    const buf = await readFile(file);
    cache.set(file, buf);
    return buf;
  }
  const server = createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://127.0.0.1');
      let file = join(root, decodeURIComponent(u.pathname));
      if (u.pathname === '/glb') file = glbPath;
      else if (u.pathname.startsWith('/actor/') && u.pathname.endsWith('.glb')) {
        const aid = u.pathname.slice('/actor/'.length, -'.glb'.length);
        file = actorGlbMap[aid] || glbPath;
      }
      else if (u.pathname === '/plan.json') file = planPath;
      else if (u.pathname === '/lipsync.json') file = lipsyncPath || '';
      if (!file || !existsSync(file)) {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end('{}');
        return;
      }
      const body = await readCached(file);
      res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(body);
    } catch (e) {
      res.writeHead(500, { 'content-type': 'text/plain' });
      res.end(String(e));
    }
  });
  return new Promise((resListen) => server.listen(0, '127.0.0.1', () => resListen(server)));
}

async function stitchContactSheet(browser, pngEntries, tileW, tileH) {
  const page = await browser.newPage();
  const dataUrl = await page.evaluate(async ({ items, tw, th }) => {
    const cols = 3;
    const rows = Math.ceil(items.length / cols);
    const canvas = document.createElement('canvas');
    canvas.width = cols * tw;
    canvas.height = rows * th;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0d1118';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < items.length; i++) {
      const img = await new Promise((res, rej) => {
        const el = new Image();
        el.onload = () => res(el);
        el.onerror = rej;
        el.src = `data:image/png;base64,${items[i].b64}`;
      });
      const c = i % cols;
      const r = Math.floor(i / cols);
      ctx.drawImage(img, c * tw, r * th, tw, th);
    }
    return canvas.toDataURL('image/png');
  }, { items: pngEntries, tw: tileW, th: tileH });
  await page.close();
  return Buffer.from(dataUrl.split(',')[1], 'base64');
}

async function openStagePage(browser, port, width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.goto(
    `http://127.0.0.1:${port}/video_stage.html?glb=/glb&plan=/plan.json&lipsync=/lipsync.json`,
    { waitUntil: 'domcontentloaded' },
  );
  await page.waitForFunction(() => window.__VIDEO_STAGE__ && window.__VIDEO_STAGE__.ready === true, null, { timeout: 60000 });
  const bootState = await page.evaluate(() => ({ ok: window.__VIDEO_STAGE__.ok, error: window.__VIDEO_STAGE__.error }));
  if (!bootState.ok) {
    throw new Error(bootState.error || 'video_stage boot failed');
  }
  return page;
}

async function renderFrameRange(port, width, height, fps, fdir, startIdx, endIdx, existingBrowser = null) {
  const ownBrowser = !existingBrowser;
  const browser = existingBrowser || await launchBrowser();
  try {
    const page = await openStagePage(browser, port, width, height);
    let count = 0;
    for (let fi = startIdx; fi < endIdx; fi++) {
      const t = fi / fps;
      await page.evaluate((ts) => window.__VIDEO_STAGE__.renderAt(ts), t);
      const fpath = join(fdir, `f_${String(fi + 1).padStart(4, '0')}.png`);
      await page.screenshot({ path: fpath });
      count += 1;
    }
    await page.close();
    return count;
  } finally {
    if (ownBrowser) await browser.close();
  }
}

async function main() {
  const tStart = Date.now();
  const args = parseArgs(process.argv.slice(2));
  if (!args.glb || !args.plan || !args.outdir) {
    console.error('Usage: node render_video_3d.mjs --glb <glb> --plan <shot_plan.json> --outdir <dir>');
    return 1;
  }
  const glbPath = resolve(args.glb);
  const planPath = resolve(args.plan);
  const lipPath = args.lipsync ? resolve(args.lipsync) : null;
  const outdir = resolve(args.outdir);
  const plan = JSON.parse(await readFile(planPath, 'utf8'));

  const [baseW, baseH] = plan.resolution || [1080, 1920];
  const sc = Math.max(0.2, Math.min(1.0, args.scale));
  const width = Math.max(180, Math.round((baseW * sc) / 2) * 2);
  const height = Math.max(180, Math.round((baseH * sc) / 2) * 2);
  const workers = args.workers > 0 ? args.workers : defaultWorkers();

  let browser;
  try {
    browser = await launchBrowser();
  } catch (e) {
    console.log(`BLOCKED: ${e && e.message ? e.message.split('\n')[0] : String(e)}`);
    return 3;
  }

  const actorGlbMap = {};
  for (const a of (plan.actors || [])) {
    if (a && a.id && a.glb) {
      const cand = resolve(a.glb);
      actorGlbMap[a.id] = existsSync(cand) ? cand : glbPath;
    }
  }
  await vendor(HERE);
  const server = await serveVideoStage(HERE, glbPath, planPath, lipPath, actorGlbMap);
  const stillsDir = join(outdir, 'diagnostic_stills');
  await mkdir(stillsDir, { recursive: true });

  try {
    const port = server.address().port;
    const dur = Math.max(0.5, Number(plan.duration_s || 6.0));
    const fps = Math.max(10, Math.min(60, Number(plan.fps || 30)));
    const diagCount = 6;

    // 1. Render 6 diagnostic stills on the primary browser
    const page = await openStagePage(browser, port, width, height);
    const diagEntries = [];
    for (let i = 0; i < diagCount; i++) {
      const t = Number((((i + 0.5) * dur) / diagCount).toFixed(3));
      await page.evaluate((ts) => window.__VIDEO_STAGE__.renderAt(ts), t);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      const pngPath = join(stillsDir, `shot_${String(i + 1).padStart(2, '0')}.png`);
      const buf = await page.screenshot({ path: pngPath });
      diagEntries.push({ t, b64: buf.toString('base64') });
    }
    await page.close();

    const tileScale = Math.min(1, 360 / Math.max(1, width), 640 / Math.max(1, height));
    const tileW = Math.max(96, Math.round(width * tileScale));
    const tileH = Math.max(96, Math.round(height * tileScale));
    const sheetBuf = await stitchContactSheet(browser, diagEntries, tileW, tileH);
    await writeFile(join(outdir, 'contact_sheet.png'), sheetBuf);

    // 2. Render full animated frames across N parallel Chromium processes (each has its own SwiftShader WebGL thread!)
    let frameCount = 0;
    let workersUsed = 1;
    if (!args.diagnosticOnly) {
      const fdir = join(outdir, 'frames');
      await mkdir(fdir, { recursive: true });
      const totalFrames = Math.max(1, Math.round(dur * fps));
      workersUsed = totalFrames >= 24 ? Math.min(workers, Math.max(1, Math.floor(totalFrames / 12))) : 1;
      const chunk = Math.ceil(totalFrames / workersUsed);
      const tasks = [];
      for (let wi = 0; wi < workersUsed; wi++) {
        const s0 = wi * chunk;
        const s1 = Math.min(totalFrames, (wi + 1) * chunk);
        if (s0 >= s1) continue;
        // Reuse the already-launched browser for worker 0; launch dedicated Chromium browsers for workers 1..N-1
        tasks.push(renderFrameRange(port, width, height, fps, fdir, s0, s1, wi === 0 ? browser : null));
      }
      const counts = await Promise.all(tasks);
      frameCount = counts.reduce((a, b) => a + b, 0);
    }

    const elapsedSec = Number(((Date.now() - tStart) / 1000).toFixed(2));
    console.log(JSON.stringify({
      status: 'PASS',
      renderer: 'agentrig_threejs_video_3d',
      diagnostic_stills: diagCount,
      full_frame_count: frameCount,
      workers_used: workersUsed,
      elapsed_s: elapsedSec,
    }));
    return 0;
  } catch (err) {
    console.error(`FAIL: ${err && err.message ? err.message : String(err)}`);
    return 1;
  } finally {
    await server.close();
    await browser.close();
  }
}

process.exit(await main());
