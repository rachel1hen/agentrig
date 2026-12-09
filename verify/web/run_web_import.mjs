// Drive verify/web/index.html in headless Chromium via Playwright and turn its
// verdict into a JSON report.
//
//   node run_web_import.mjs --file out/biped/biped.glb --rig skinned \
//       --json out/biped/import.web.json
//
// Exit codes match the rest of the harness: 0 pass, 1 fail, 3 blocked
// (Playwright or its Chromium is not installed).

import { createServer } from 'node:http';
import { readFile, writeFile, mkdir, copyFile, readdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join, resolve, extname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));

const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.glb': 'model/gltf-binary', '.png': 'image/png',
  '.css': 'text/css', '.map': 'application/json',
};

function parseArgs(argv) {
  const out = { samples: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') out.help = true;
    else if (a === '--file') out.file = argv[++i];
    else if (a === '--rig') out.rig = argv[++i];
    else if (a === '--json') out.json = argv[++i];
    else if (a === '--timeout') out.timeout = Number(argv[++i]) * 1000;
  }
  return out;
}

async function findFirst(paths) {
  for (const p of paths) if (existsSync(p)) return p;
  throw new Error(`none of these exist: ${paths.join(', ')}`);
}

async function readdirSafe(p) {
  try { return await readdir(p); } catch { return []; }
}

async function rewriteCopy(src, dest, rules) {
  let text = await readFile(src, 'utf8');
  for (const [pattern, to] of rules) text = text.replace(pattern, to);
  await mkdir(dirname(dest), { recursive: true });
  await writeFile(dest, text, 'utf8');
}

// three's examples/jsm files import the bare specifier 'three', which a page
// served over http has no way to resolve. So copy the module bundle plus the
// loader and rewrite the specifiers to relative paths. The closure is
// discovered rather than hardcoded: three.module.js imports './three.core.js'
// in r167+, and GLTFLoader imports '../utils/{BufferGeometry,Skeleton}Utils.js'.
async function vendor() {
  const vendored = join(HERE, 'vendor');
  const threeDir = await findFirst([
    join(HERE, 'node_modules/three/build/'),
  ]);
  const build = threeDir;
  const moduleFile = await findFirst([
    join(build, 'three.module.js'),
    join(build, 'three.module.min.js'),
  ]);
  const moduleName = basename(moduleFile);
  const jsm = join(HERE, 'node_modules/three/examples/jsm');

  await mkdir(vendored, { recursive: true });

  const moduleSrc = await readFile(moduleFile, 'utf8');
  await writeFile(join(vendored, moduleName), moduleSrc, 'utf8');
  for (const match of moduleSrc.matchAll(/from\s+['"]\.\/([^'"]+)['"]/g)) {
    const chunk = join(build, match[1]);
    if (existsSync(chunk)) await copyFile(chunk, join(vendored, match[1]));
  }

  const loaderSrc = join(jsm, 'loaders/GLTFLoader.js');
  if (!existsSync(loaderSrc)) throw new Error(`GLTFLoader.js not found at ${loaderSrc}`);
  await rewriteCopy(
    loaderSrc,
    join(vendored, 'GLTFLoader.js'),
    [
      [/from\s+['"]three['"]/g, `from './${moduleName}'`],
      [/from\s+['"]\.\.\/utils\//g, "from './utils/"],
    ]
  );

  const loaderText = await readFile(loaderSrc, 'utf8');
  for (const match of loaderText.matchAll(/from\s+['"]\.\.\/utils\/([^'"]+)['"]/g)) {
    const util = join(jsm, 'utils', match[1]);
    if (!existsSync(util)) throw new Error(`GLTFLoader dep missing: ${util}`);
    await rewriteCopy(
      util,
      join(vendored, 'utils', match[1]),
      [[/from\s+['"]three['"]/g, `from '../${moduleName}'`]]
    );
  }
  return vendored;
}

function serve(root, glbPath) {
  const server = createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://127.0.0.1');
      let file;
      if (u.pathname === '/glb') file = glbPath;
      else file = join(root, decodeURIComponent(u.pathname));
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(body);
    } catch (e) {
      res.writeHead(404, { 'content-type': 'text/plain' });
      res.end(String(e));
    }
  });
  return new Promise((resolveListen) => {
    server.listen(0, '127.0.0.1', () => resolveListen(server));
  });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log('usage: node run_web_import.mjs --file <glb> [--rig skinned|rigid] [--json out.json]');
    return 0;
  }
  if (!args.file) { console.error('FAIL: --file is required'); return 1; }

  const glbPath = resolve(args.file);
  if (!existsSync(glbPath)) { console.error(`FAIL: no such file ${glbPath}`); return 1; }

  let chromium;
  try {
    ({ chromium } = await import('playwright'));
  } catch {
    console.log('BLOCKED: playwright is not installed. Run `npm install` in verify/web first.');
    return 3;
  }
  let browser;
  try {
    browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
  } catch (e) {
    console.log(`BLOCKED: cannot launch Chromium (${e.message.split('\n')[0]}). ` +
      'Run `npx playwright install chromium` first.');
    return 3;
  }

  try {
    await vendor();
    const server = await serve(HERE, glbPath);
    const port = server.address().port;
    const page = await browser.newPage();
    page.on('console', (m) => { if (m.type() === 'error') console.error(`[page] ${m.text()}`); });
    page.on('pageerror', (e) => console.error(`[pageerror] ${e.message}`));

    const url = `http://127.0.0.1:${port}/index.html?glb=/glb&rig=${encodeURIComponent(args.rig || 'any')}`;
    console.log(`three.js import check: ${basename(glbPath)} (expected rig_mode ${args.rig || 'any'})`);
    await page.goto(url, { waitUntil: 'domcontentloaded' });

    const timeout = args.timeout || 180000;
    const reported = await page.waitForFunction(
      () => window.__AGENTRIG_RESULT__ !== undefined, null, { timeout }
    ).then(() => true).catch((e) => ({ ok: false, errors: [`page never reported a result: ${e.message}`] }));

    // waitForFunction resolves to the predicate's own return value (a boolean),
    // so the page-side verdict is evaluated separately.
    const result = reported === true
      ? await page.evaluate(() => window.__AGENTRIG_RESULT__)
      : reported;

    result.file = basename(glbPath);
    result.expected_rig_mode = args.rig || 'any';

    const lines = [
      `  rig_mode      ${result.rig_mode || '-'}`,
      `  meshes        ${result.meshes ?? '-'} (skinned: ${result.skinned_meshes ?? '-'}, bones: ${result.bones ?? '-'})`,
      `  animations    ${result.clip_count ?? '-'}`,
      `  bone samples  ${result.bone_samples ?? '-'}`,
      `  moved         ${result.bone_changes ?? '-'}/${result.bone_changes_possible ?? '-'}`,
    ];
    console.log(lines.join('\n'));
    for (const c of result.clips || []) {
      if (c.note) { console.log(`    - ${c.name}: ${c.note}`); continue; }
      console.log(`    - ${c.name}: ${c.moved}/${c.possible} samples moved over ${c.duration?.toFixed?.(2) ?? c.duration}s`);
    }
    for (const e of result.errors || []) console.log(`  !! ${e}`);
    console.log(result.ok
      ? `PASS ${result.file}: three.js imported it and it animates`
      : `FAIL ${result.file}`);

    if (args.json) {
      await mkdir(resolve(args.json, '..'), { recursive: true });
      await writeFile(resolve(args.json), JSON.stringify(result, null, 2) + '\n', 'utf8');
    }
    return result.ok ? 0 : 1;
  } finally {
    await browser.close().catch(() => {});
  }
}

const code = await main();
process.exit(code);