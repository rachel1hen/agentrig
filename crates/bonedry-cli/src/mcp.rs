use crate::engine::BoneDryEngine;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

/// Run Forma-parity 4-tool stdio JSON-RPC 2.0 MCP server (`eval`, `inspect`, `tx`, `export`).
pub fn run_stdio_mcp() -> Result<(), String> {
    let mut engine = BoneDryEngine::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = writeln!(stdout, "{err_resp}");
                let _ = stdout.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req["method"].as_str().unwrap_or("");
        let params = &req["params"];

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "bonedry", "version": env!("CARGO_PKG_VERSION") }
            })),
            "notifications/initialized" => continue,
            "ping" => Ok(json!({})),
            "tools/list" => Ok(tools_list_schema()),
            "tools/call" => handle_tool_call(&mut engine, params),
            _ => Err(format!("unknown method '{method}'")),
        };

        if let Some(req_id) = id {
            let resp = match result {
                Ok(val) => json!({ "jsonrpc": "2.0", "id": req_id, "result": val }),
                Err(msg) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32000, "message": msg }
                }),
            };
            let _ = writeln!(stdout, "{resp}");
            let _ = stdout.flush();
        }
    }
    Ok(())
}

const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Evaluate 3D or 2D BoneDry-Pipe rigging/physics/kinematics/RL script transactionally (optional fused out=[.glb,.png,.telemetry.png,.spritesheet.png,.svg,.anim.svg,.bd2d.json,.spine.json,.godot2d.tscn,.unity2d.json,.puffer.py,.puffer2d.py,.mjcf,.urdf,.usda,.ue.glb,.godot.glb,.godot.tscn,.unity.glb]).","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"strict":{"type":"boolean","default":true},"deny_warnings":{"type":"boolean","default":false},"out":{"type":"array","items":{"type":"string"}}},"required":["code"]}},{"name":"inspect","description":"Read current rig links, exact mass/inertia, joints, closed loops, clips, checkpoints, and enabled addons.","inputSchema":{"type":"object","properties":{}}},{"name":"tx","description":"Instant O(1) CoW transactional state control.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export active rig and clip to .glb, .png, .telemetry.png, .puffer.py, .mjcf, .urdf, .usda, .ue.glb, .godot.glb, .godot.tscn, .godot2d.tscn, .unity.glb, .unity2d.json, or .spine.json. Accepts out=[...], paths=[...], or path=\"...\".","inputSchema":{"type":"object","properties":{"out":{"type":"array","items":{"type":"string"}},"paths":{"type":"array","items":{"type":"string"}},"path":{"type":"string"}}}}]}"#;

pub fn tools_list_schema() -> Value {
    serde_json::from_str(TOOLS_LIST_JSON).expect("valid static MCP tools schema")
}

pub fn handle_tool_call(engine: &mut BoneDryEngine, params: &Value) -> Result<Value, String> {
    let name = params["name"].as_str().unwrap_or("");
    let args = &params["arguments"];
    let payload: Result<Value, String> = match name {
        "eval" => {
            let code = args["code"].as_str().ok_or("eval requires 'code'")?;
            let strict = args["strict"].as_bool().unwrap_or(false);
            let prev_deny = engine.deny_warnings;
            engine.deny_warnings = args["deny_warnings"].as_bool().unwrap_or(false);
            let outs: Vec<PathBuf> = args["out"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(PathBuf::from))
                        .collect()
                })
                .unwrap_or_default();
            let res = engine.eval_script(code, strict, &outs, None);
            engine.deny_warnings = prev_deny;
            let out = res?;
            serde_json::to_value(out).map_err(|e| e.to_string())
        }
        "inspect" => Ok(engine.inspect_json()),
        "tx" => {
            let action = args["action"].as_str().ok_or("tx requires 'action'")?;
            match action {
                "checkpoint" => {
                    let tag = args["tag"].as_str().unwrap_or("default");
                    engine.store.checkpoint(tag);
                    Ok(json!({ "ok": true, "checkpoint": tag }))
                }
                "rollback" => {
                    let tag = args["tag"].as_str().ok_or("rollback requires 'tag'")?;
                    engine.store.rollback(tag)?;
                    Ok(json!({ "ok": true, "rolled_back_to": tag }))
                }
                "undo" => {
                    engine.store.undo()?;
                    Ok(json!({ "ok": true }))
                }
                "reset" => {
                    engine.store.reset();
                    engine.last_lint = None;
                    engine.last_telemetry = None;
                    engine.captured_outputs.clear();
                    engine.virtual_inputs.clear();
                    Ok(json!({ "ok": true }))
                }
                other => Err(format!("unknown tx action '{other}'")),
            }
        }
        "export" => {
            let mut outs: Vec<PathBuf> = Vec::new();
            if let Some(arr) = args["out"].as_array().or_else(|| args["paths"].as_array()) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        outs.push(PathBuf::from(s));
                    }
                }
            }
            if let Some(single) = args["path"].as_str() {
                outs.push(PathBuf::from(single));
            }
            if outs.is_empty() {
                return Err("export requires 'out', 'paths', or 'path'".into());
            }
            let paths = engine.export_paths(&outs, None)?;
            Ok(json!({ "exported": paths }))
        }
        other => Err(format!("unknown tool '{other}'")),
    };

    match payload {
        Ok(val) => Ok(json!({
            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }]
        })),
        Err(msg) => Ok(json!({
            "isError": true,
            "content": [{ "type": "text", "text": msg }]
        })),
    }
}
