#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { createBoneDryWasm } from "../lib/runtime.mjs";

const PKG_VERSION = JSON.parse(
  fs.readFileSync(new URL("../package.json", import.meta.url), "utf8")
).version;

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error(
    `BoneDry WASM CLI ${PKG_VERSION}\nUsage:\n  bonedry spec [--core | --2d | --gamedev | --robotics | --full | --gbnf]\n  bonedry addons\n  bonedry eval [--strict] [--deny-warnings] [--out <path> ...] [script.bd | -]\n  bonedry inspect <script.bd>\n  bonedry --version`
  );
  process.exit(1);
}

if (args[0] === "--version" || args[0] === "-V") {
  console.log(`bonedry-wasm ${PKG_VERSION}`);
  process.exit(0);
}

const rt = await createBoneDryWasm();
const cmd = args[0];

if (cmd === "spec") {
  const isGbnf = args.includes("--gbnf");
  const topicFlag = args.slice(1).find((a) => ["--core", "--2d", "--gamedev", "--robotics", "--full"].includes(a));
  const { resp } = rt.callJson(
    isGbnf ? { cmd: "spec_gbnf" } : { cmd: "spec", ...(topicFlag ? { topic: topicFlag } : {}) }
  );
  process.stdout.write(resp.text);
  process.exit(0);
}

if (cmd === "addons") {
  const { resp } = rt.callJson({ cmd: "addons" });
  console.log(JSON.stringify(resp.result, null, 2));
  process.exit(0);
}

if (cmd === "eval" || cmd === "inspect") {
  let strict = false;
  let denyWarnings = false;
  const outs = [];
  let streamStdout = false;
  let outFormat = "glb";
  let inMesh = null;
  let inlineCode = null;
  let scriptPath = null;
  for (let i = 1; i < args.length; i++) {
    if (args[i] === "--strict") {
      strict = true;
    } else if (args[i] === "--deny-warnings") {
      denyWarnings = true;
    } else if (args[i] === "--json") {
      // JSON telemetry is default
    } else if (args[i] === "--eval" || args[i] === "-e") {
      inlineCode = args[++i];
    } else if (args[i] === "--in" || args[i] === "-i") {
      inMesh = args[++i];
    } else if (args[i] === "--format" || args[i] === "-f") {
      outFormat = args[++i].replace(/^\./, "");
    } else if (args[i] === "--out" || args[i] === "-o") {
      const target = args[++i];
      if (target === "-") streamStdout = true;
      else outs.push(target);
    } else if (args[i] !== "-") {
      scriptPath = args[i];
    }
  }

  let stdinConsumed = false;
  if (inMesh !== null) {
    let bytes;
    try {
      if (inMesh === "-") {
        stdinConsumed = true;
        bytes = fs.readFileSync(0);
      } else {
        bytes = fs.readFileSync(inMesh);
      }
    } catch (e) {
      console.error(`failed to read input mesh '${inMesh}': ${e.message}`);
      process.exit(3);
    }
    rt.mountFile("-", bytes);
    rt.mountFile("stdin.glb", bytes);
    if (inMesh !== "-") rt.mountFile(inMesh, bytes);
  }

  let code;
  if (inlineCode !== null) {
    code = inlineCode;
  } else if (scriptPath) {
    try {
      code = fs.readFileSync(scriptPath, "utf8");
    } catch (e) {
      console.error(`failed to read '${scriptPath}': ${e.message}`);
      process.exit(3);
    }
  } else if (!stdinConsumed) {
    code = fs.readFileSync(0, "utf8");
  } else {
    console.error("error: --in - consumes stdin; pass script via -e <code> or <script.bd>");
    process.exit(1);
  }

  const scriptDir = scriptPath ? path.dirname(path.resolve(scriptPath)) : process.cwd();
  rt.autoMountFromCode(code, scriptDir);
  const effectiveOuts = streamStdout ? [...outs, `stdout.${outFormat}`] : outs;
  const { resp, artifacts } = rt.callJson({
    cmd: "eval",
    code,
    strict,
    deny_warnings: denyWarnings,
    out: effectiveOuts,
  });
  if (!resp.ok) {
    console.error(`error: ${resp.error}`);
    if (String(resp.error).startsWith("strict lint failed:")) process.exit(2);
    process.exit(1);
  }

  const diskArtifacts = streamStdout
    ? artifacts.filter((a) => a.path !== `stdout.${outFormat}`)
    : artifacts;
  rt.writeArtifactsToDisk(diskArtifacts);

  if (streamStdout) {
    const primary = artifacts.find((a) => a.path === `stdout.${outFormat}`);
    if (!primary) {
      console.error(`error: no artifact produced for format '${outFormat}'`);
      process.exit(1);
    }
    process.stdout.write(primary.bytes);
    console.error(JSON.stringify(resp.result));
  } else if (cmd === "inspect") {
    const ins = rt.callJson({ cmd: "inspect" });
    console.log(JSON.stringify(ins.resp.result, null, 2));
  } else {
    console.log(JSON.stringify(resp.result, null, 2));
  }
  process.exit(0);
}

console.error(`unknown subcommand '${cmd}'`);
process.exit(1);
