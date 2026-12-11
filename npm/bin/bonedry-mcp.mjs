#!/usr/bin/env node
import fs from "node:fs";
import readline from "node:readline";
import { createBoneDryWasm } from "../lib/runtime.mjs";

const PKG_VERSION = JSON.parse(
  fs.readFileSync(new URL("../package.json", import.meta.url), "utf8")
).version;

const rt = await createBoneDryWasm();
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req;
  try {
    req = JSON.parse(trimmed);
  } catch (e) {
    process.stdout.write(
      JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32700, message: String(e) } }) + "\n"
    );
    return;
  }

  const id = req.id;
  const method = req.method ?? "";
  const params = req.params ?? {};

  if (method === "notifications/initialized") return;

  let response;
  if (method === "initialize") {
    response = {
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "bonedry-wasm", version: PKG_VERSION },
      },
    };
  } else if (method === "tools/list") {
    const { resp } = rt.callJson({ cmd: "tools_list" });
    response = { jsonrpc: "2.0", id, result: resp.result };
  } else if (method === "tools/call") {
    if (params.name === "eval" && typeof params.arguments?.code === "string") {
      rt.autoMountFromCode(params.arguments.code);
    }
    const { resp, artifacts } = rt.callJson({ cmd: "mcp_tool", params });
    if (artifacts.length > 0) {
      rt.writeArtifactsToDisk(artifacts);
    }
    response = resp.ok
      ? { jsonrpc: "2.0", id, result: resp.result }
      : { jsonrpc: "2.0", id, error: { code: -32000, message: resp.error } };
  } else {
    response = { jsonrpc: "2.0", id, error: { code: -32601, message: `unknown method '${method}'` } };
  }

  if (id !== undefined) {
    process.stdout.write(JSON.stringify(response) + "\n");
  }
});
