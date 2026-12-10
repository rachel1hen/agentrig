use bonedry_cli::{mcp, BoneDryEngine};
use bonedry_core::dsl::{render_gbnf, render_spec, SpecTopic};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

fn print_usage() {
    eprintln!(
        concat!(
            "BoneDry ",
            env!("CARGO_PKG_VERSION"),
            " — Headless Rigging, Kinematics & Procedural Animation Engine\n\
         Usage:\n\
         \tbonedry spec [--core | --2d | --gamedev | --robotics | --full | --gbnf]\n\
         \tbonedry eval [--strict] [--deny-warnings] [--json] [--in <mesh.glb | ->] [-e <code>] [--out <path | -> ...] [--format <glb|png|mjcf|urdf|usda>] [script.bd | -]\n\
         \tbonedry watch [--strict] [--deny-warnings] [--interval <ms>] [--once] [--in <mesh.glb>] [--out <path> ...] <script.bd>\n\
         \tbonedry inspect [--in <mesh.glb | ->] [-e <code>] [script.bd | -]\n\
         \tbonedry addons\n\
         \tbonedry mcp\n\
         \tbonedry --version\n\
         Exit codes: 0=ok, 1=parse/eval error, 2=strict lint fail, 3=I/O error"
        )
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    match args[0].as_str() {
        "--version" | "-V" => {
            println!("bonedry {}", env!("CARGO_PKG_VERSION"));
        }
        "spec" => {
            if args.iter().any(|a| a == "--gbnf") {
                print!("{}", render_gbnf());
            } else {
                let topic = args
                    .iter()
                    .skip(1)
                    .find_map(|a| SpecTopic::from_flag(a))
                    .unwrap_or(SpecTopic::Core);
                print!("{}", render_spec(topic));
            }
        }
        "addons" => {
            let engine = BoneDryEngine::new();
            let json = serde_json::to_string_pretty(engine.registry.manifests()).unwrap();
            println!("{json}");
        }
        "mcp" => {
            if let Err(e) = mcp::run_stdio_mcp() {
                eprintln!("mcp error: {e}");
                process::exit(1);
            }
        }
        "watch" => {
            let mut strict = false;
            let mut deny_warnings = false;
            let mut once = false;
            let mut interval_ms: u64 = 150;
            let mut outs: Vec<PathBuf> = Vec::new();
            let mut in_mesh: Option<PathBuf> = None;
            let mut script_path: Option<PathBuf> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--strict" => strict = true,
                    "--deny-warnings" => deny_warnings = true,
                    "--once" => once = true,
                    "--interval" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--interval requires milliseconds");
                            process::exit(1);
                        }
                        interval_ms = args[i].parse().unwrap_or(150).max(25);
                    }
                    "--in" | "-i" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--in requires a file path");
                            process::exit(1);
                        }
                        in_mesh = Some(PathBuf::from(&args[i]));
                    }
                    "--out" | "-o" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--out requires a path");
                            process::exit(1);
                        }
                        outs.push(PathBuf::from(&args[i]));
                    }
                    other => script_path = Some(PathBuf::from(other)),
                }
                i += 1;
            }

            let Some(script) = script_path else {
                eprintln!("watch requires <script.bd>");
                process::exit(1);
            };
            let base_dir = script
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(PathBuf::from);

            let mut last_mtime: Option<SystemTime> = None;
            let mut last_mesh_mtime: Option<SystemTime> = None;
            eprintln!(
                "[watch] watching {} (poll {} ms, outs={})",
                script.display(),
                interval_ms,
                outs.len()
            );

            loop {
                let cur_mtime = fs::metadata(&script).and_then(|m| m.modified()).ok();
                let cur_mesh_mtime = in_mesh
                    .as_ref()
                    .and_then(|p| fs::metadata(p).and_then(|m| m.modified()).ok());
                let changed = last_mtime.is_none()
                    || cur_mtime != last_mtime
                    || cur_mesh_mtime != last_mesh_mtime;

                if changed {
                    last_mtime = cur_mtime;
                    last_mesh_mtime = cur_mesh_mtime;
                    let t0 = Instant::now();
                    match fs::read_to_string(&script) {
                        Ok(code) => {
                            let mut engine = BoneDryEngine::new();
                            engine.deny_warnings = deny_warnings;
                            if let Some(ref mp) = in_mesh {
                                if let Ok(bytes) = fs::read(mp) {
                                    engine.mount_file("-", bytes.clone());
                                    engine.mount_file(mp.to_string_lossy().to_string(), bytes);
                                }
                            }
                            match engine.eval_script(&code, strict, &outs, base_dir.as_deref()) {
                                Ok(out) => {
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    println!(
                                        "[watch] ok ({ms:.1} ms) links={} joints={} lint_clean={} exported={:?}",
                                        out.links,
                                        out.joints,
                                        out.lint.is_none(),
                                        out.exported
                                    );
                                }
                                Err(e) => {
                                    eprintln!("[watch] error: {e}");
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("[watch] read error for '{}': {e}", script.display());
                        }
                    }
                    if once {
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(interval_ms));
            }
        }
        "eval" | "inspect" => {
            let is_inspect = args[0] == "inspect";
            let mut strict = false;
            let mut deny_warnings = false;
            let mut outs: Vec<PathBuf> = Vec::new();
            let mut stream_stdout = false;
            let mut out_format = String::from("glb");
            let mut in_mesh: Option<String> = None;
            let mut inline_code: Option<String> = None;
            let mut script_path: Option<PathBuf> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--strict" => strict = true,
                    "--deny-warnings" => deny_warnings = true,
                    "--json" => {}
                    "--eval" | "-e" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("-e requires script code");
                            process::exit(1);
                        }
                        inline_code = Some(args[i].clone());
                    }
                    "--in" | "-i" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--in requires a path or '-'");
                            process::exit(1);
                        }
                        in_mesh = Some(args[i].clone());
                    }
                    "--format" | "-f" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--format requires an extension (glb, png, mjcf, urdf, usda, ...)");
                            process::exit(1);
                        }
                        out_format = args[i].trim_start_matches('.').to_string();
                    }
                    "--out" | "-o" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("--out requires a path or '-'");
                            process::exit(1);
                        }
                        if args[i] == "-" {
                            stream_stdout = true;
                        } else {
                            outs.push(PathBuf::from(&args[i]));
                        }
                    }
                    "-" => script_path = None,
                    other => script_path = Some(PathBuf::from(other)),
                }
                i += 1;
            }

            let mut engine = BoneDryEngine::new();
            engine.deny_warnings = deny_warnings;

            // Optional Forma/Hullyeah pipe input: `--in <path | ->` mounts binary `.glb` into VFS
            let mut stdin_consumed = false;
            if let Some(ref src) = in_mesh {
                let bytes = if src == "-" {
                    stdin_consumed = true;
                    let mut buf = Vec::new();
                    io::stdin().read_to_end(&mut buf).unwrap_or_else(|e| {
                        eprintln!("failed to read binary stdin: {e}");
                        process::exit(3);
                    });
                    buf
                } else {
                    fs::read(src).unwrap_or_else(|e| {
                        eprintln!("failed to read input mesh '{src}': {e}");
                        process::exit(3);
                    })
                };
                engine.mount_file("-", bytes.clone());
                engine.mount_file("stdin.glb", bytes.clone());
                if src != "-" {
                    engine.mount_file(src.clone(), bytes);
                }
            }

            let code = if let Some(c) = inline_code {
                c
            } else if let Some(ref p) = script_path {
                fs::read_to_string(p).unwrap_or_else(|e| {
                    eprintln!("failed to read '{}': {e}", p.display());
                    process::exit(3);
                })
            } else if !stdin_consumed {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                    eprintln!("failed to read stdin: {e}");
                    process::exit(3);
                });
                buf
            } else {
                eprintln!("error: --in - consumes stdin; pass script via -e <code> or <script.bd>");
                process::exit(1);
            };

            let base_dir = script_path
                .as_ref()
                .and_then(|p| p.parent())
                .filter(|p| !p.as_os_str().is_empty());

            match engine.eval_script(&code, strict, &outs, base_dir) {
                Ok(out) => {
                    if stream_stdout {
                        // Stream primary artifact bytes directly to stdout (Unix pipe friendly);
                        // emit JSON telemetry to stderr.
                        let prev_mem = engine.memory_only;
                        engine.memory_only = true;
                        let virtual_path = PathBuf::from(format!("stdout.{out_format}"));
                        match engine.export_paths(&[virtual_path], None) {
                            Ok(_) => {
                                let arts = engine.take_captured_outputs();
                                engine.memory_only = prev_mem;
                                if let Some(primary) = arts.first() {
                                    if let Err(e) = io::stdout().write_all(&primary.bytes) {
                                        eprintln!("failed to write stdout: {e}");
                                        process::exit(3);
                                    }
                                    let _ = io::stdout().flush();
                                    eprintln!("{}", serde_json::to_string(&out).unwrap());
                                } else {
                                    eprintln!("error: exporter produced no artifact for format '{out_format}'");
                                    process::exit(1);
                                }
                            }
                            Err(e) => {
                                engine.memory_only = prev_mem;
                                eprintln!("error: {e}");
                                process::exit(1);
                            }
                        }
                    } else if is_inspect {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&engine.inspect_json()).unwrap()
                        );
                    } else {
                        println!("{}", serde_json::to_string_pretty(&out).unwrap());
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    if e.starts_with("strict lint failed:") {
                        process::exit(2);
                    } else if e.starts_with("failed to read") || e.starts_with("failed to write") {
                        process::exit(3);
                    } else {
                        process::exit(1);
                    }
                }
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
