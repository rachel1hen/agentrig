// Shared three.js page harness: the vendored module bundle and the static server
// both web oracles need. Extracted from run_web_import.mjs so the castle view
// capture drives the identical bootstrap — one vendoring implementation, one
// server, no drift between the two oracles.

import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { basename, dirname, extname, join } from 'node:path';

const MIME = {
  '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript',
  '.json': 'application/json', '.png': 'image/png', '.glb': 'model/gltf-binary',
};

export async function findFirst(paths) {
  for (const p of paths) if (existsSync(p)) return p;
  throw new Error(`none of these exist: ${paths.join(', ')}`);
}

export async function rewriteCopy(src, dest, rules) {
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
export async function vendor(here) {
  const vendored = join(here, 'vendor');
  const build = await findFirst([join(here, 'node_modules/three/build/')]);
  const moduleFile = await findFirst([
    join(build, 'three.module.js'),
    join(build, 'three.module.min.js'),
  ]);
  const moduleName = basename(moduleFile);
  const jsm = join(here, 'node_modules/three/examples/jsm');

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
    if (!existsSync(util)) continue;
    await rewriteCopy(
      util,
      join(vendored, 'utils', match[1]),
      [[/from\s+['"]three['"]/g, `from '../${moduleName}'`]]
    );
  }
  return vendored;
}

export function serve(root, glbPath) {
  const server = createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://127.0.0.1');
      const file = u.pathname === '/glb' ? glbPath : join(root, decodeURIComponent(u.pathname));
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

export async function launchBrowser() {
  const { chromium } = await import('playwright');
  return chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
}
export async function readManifestFx(glbPath) {
  const candidates = [
    join(dirname(glbPath), 'manifest.yml'),
    join(dirname(dirname(glbPath)), 'manifest.yml'),
  ];
  for (const mpath of candidates) {
    if (!existsSync(mpath)) continue;
    try {
      const txt = await readFile(mpath, 'utf8');
      const sec = txt.match(/(?:^|\n)render_fx:\s*\n((?:[ \t]+[^\n]*\n?)*)/);
      if (!sec) continue;
      const out = {};
      for (const line of sec[1].split('\n')) {
        const kv = line.match(/^\s+([a-z0-9_]+)\s*:\s*([^#\n]+?)\s*(?:#.*)?$/i);
        if (!kv) continue;
        const k = kv[1];
        const v = kv[2].trim().toLowerCase();
        if (v === 'true') out[k] = true;
        else if (v === 'false') out[k] = false;
        else out[k] = kv[2].trim().replace(/^['"]|['"]$/g, '');
      }
      if (Object.keys(out).length > 0) return out;
    } catch {
      // Ignore unreadable manifest and fall back to default profile
    }
  }
  return null;
}
