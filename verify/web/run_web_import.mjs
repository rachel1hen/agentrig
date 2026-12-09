// Drive verify/web/index.html in headless Chromium via Playwright and turn its
// verdict into a JSON report.
//
//   node run_web_import.mjs --file out/biped/biped.glb --rig skinned \
//       --json out/biped/import.web.json
//
// Exit codes match the rest of the harness: 0 pass, 1 fail, 3 blocked
// (Playwright or its Chromium is not installed).

import { writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join, resolve, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { vendor, serve, launchBrowser } from './harness.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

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

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log('usage: node run_web_import.mjs --file <glb> [--rig skinned|rigid] [--json out.json]');
    return 0;
  }
  if (!args.file) { console.error('FAIL: --file is required'); return 1; }

  const glbPath = resolve(args.file);
  if (!existsSync(glbPath)) { console.error(`FAIL: no such file ${glbPath}`); return 1; }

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