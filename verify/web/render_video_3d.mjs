// Headless Three.js + Playwright animated multi-shot 3D renderer for `agentrig-video`.
//
// Usage:
//   node verify/web/render_video_3d.mjs --glb model.glb --plan shot_plan.json \
//       [--lipsync lipsync.json] --outdir out/ --diagnostic-only [--scale 0.5]
//
// Exit codes: 0 rendered, 1 failed, 3 blocked (Playwright/Chromium unavailable).

import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { vendor, launchBrowser } from './harness.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const MIME = {
  '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript',
  '.json': 'application/json', '.png': 'image/png', '.glb': 'model/gltf-binary',
};

function parseArgs(argv) {
  const out = { diagnosticOnly: false, scale: 0.5 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--glb') out.glb = argv[++i];
    else if (a === '--plan') out.plan = argv[++i];
    else if (a === '--lipsync') out.lipsync = argv[++i];
    else if (a === '--outdir') out.outdir = argv[++i];
    else if (a === '--diagnostic-only') out.diagnosticOnly = true;
    else if (a === '--scale') out.scale = Number(argv[++i]) || 0.5;
  }
  return out;
}

function serveVideoStage(root, glbPath, planPath, lipsyncPath) {
  const server = createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://127.0.0.1');
      let file = join(root, decodeURIComponent(u.pathname));
      if (u.pathname === '/glb') file = glbPath;
      else if (u.pathname === '/plan.json') file = planPath;
      else if (u.pathname === '/lipsync.json') file = lipsyncPath || '';
      if (!file || !existsSync(file)) {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end('{}');
        return;
      }
      const body = await readFile(file);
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

async function main() {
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

  let browser;
  try {
    browser = await launchBrowser();
  } catch (e) {
    console.log(`BLOCKED: ${e && e.message ? e.message.split('\n')[0] : String(e)}`);
    return 3;
  }

  await vendor(HERE);
  const server = await serveVideoStage(HERE, glbPath, planPath, lipPath);
  const stillsDir = join(outdir, 'diagnostic_stills');
  await mkdir(stillsDir, { recursive: true });

  try {
    const page = await browser.newPage({ viewport: { width, height } });
    const port = server.address().port;
    await page.goto(`http://127.0.0.1:${port}/video_stage.html?glb=/glb&plan=/plan.json&lipsync=/lipsync.json`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__VIDEO_STAGE__ && window.__VIDEO_STAGE__.ready === true, null, { timeout: 60000 });
    const bootState = await page.evaluate(() => ({ ok: window.__VIDEO_STAGE__.ok, error: window.__VIDEO_STAGE__.error }));
    if (!bootState.ok) {
      console.error(`FAIL: ${bootState.error}`);
      return 1;
    }

    const dur = Math.max(0.5, Number(plan.duration_s || 6.0));
    const fps = Math.max(10, Math.min(60, Number(plan.fps || 30)));
    const diagCount = 6;
    const diagEntries = [];
    for (let i = 0; i < diagCount; i++) {
      const t = Number((((i + 0.5) * dur) / diagCount).toFixed(3));
      await page.evaluate((ts) => window.__VIDEO_STAGE__.renderAt(ts), t);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      const pngPath = join(stillsDir, `shot_${String(i + 1).padStart(2, '0')}.png`);
      const buf = await page.screenshot({ path: pngPath });
      diagEntries.push({ t, b64: buf.toString('base64') });
    }
    const tileScale = Math.min(1, 360 / Math.max(1, width), 640 / Math.max(1, height));
    const tileW = Math.max(96, Math.round(width * tileScale));
    const tileH = Math.max(96, Math.round(height * tileScale));
    const sheetBuf = await stitchContactSheet(browser, diagEntries, tileW, tileH);
    await writeFile(join(outdir, 'contact_sheet.png'), sheetBuf);

    let frameCount = 0;
    if (!args.diagnosticOnly) {
      const fdir = join(outdir, 'frames');
      await mkdir(fdir, { recursive: true });
      const totalFrames = Math.max(1, Math.round(dur * fps));
      for (let fi = 0; fi < totalFrames; fi++) {
        const t = fi / fps;
        await page.evaluate((ts) => window.__VIDEO_STAGE__.renderAt(ts), t);
        const fpath = join(fdir, `f_${String(fi + 1).padStart(4, '0')}.png`);
        await page.screenshot({ path: fpath });
        frameCount += 1;
      }
    }
    console.log(JSON.stringify({ status: 'PASS', renderer: 'agentrig_threejs_video_3d', diagnostic_stills: diagCount, full_frame_count: frameCount }));
    return 0;
  } finally {
    await server.close();
    await browser.close();
  }
}

process.exit(await main());
