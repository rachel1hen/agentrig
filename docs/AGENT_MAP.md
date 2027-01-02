# AgentRig CodeGraph + Agent Map (Caveman AI Index)

Read this file + `README.md` FIRST on fresh context. Zero broad repo grep loops.

## 1. Repo Footprint

- Source files: **128** | Total LOC: **91993** | Rust share: **14915 LOC (16.2%)** | Graph edges: **108**

| Lang | Files | LOC | Share |
|---|---:|---:|---:|
| `python` | 87 | 72617 | 78.9% |
| `rust` | 22 | 14915 | 16.2% |
| `javascript` | 10 | 3210 | 3.5% |
| `shell` | 6 | 704 | 0.8% |
| `gdscript` | 2 | 361 | 0.4% |
| `csharp` | 1 | 186 | 0.2% |

## 2. Core Pipeline Data Flow

```text
Prompt / --reference-image
  ├─[neural/hybrid]─> verify/improve/local_gen3d.py + skill_3d_memory.py (UCB1 router -> reconstruct / TripoSR / SPAR3D / SF3D / Hunyuan3D)
  │                     └─> verify/improve/hybrid_front.py (front ref UV projection + procedural focal eye/horn parts) -> agentrig-kit polish
  └─[direct_mesh]───> verify/improve/blueprint_scaffold.py (optional Cloud->Local handoff + Caveman)
                        └─> verify/improve/assembly_line.py -> agentrig-kit sculpt + critic
        │
        ▼
verify/run_pipeline.py (glTF-Validator + critic --ref-image + metrics --foreground Sobel/head-crop + Blender + Godot 4 + Three.js)
        │
        ▼
verify/judge_vision.py (2-row 6-panel close-up ref_vs_render.png + head_match) -> verify/improve/run_improve.py
        └─[ref-fidelity gate fail]──> unlock preserve_source_mesh -> sweep.build_neural_refinement_variants -> improve-promote PR
```

## 3. Native Rust Binary (`kit/agentrig-kit`)

| Subcommand | Role |
|---|---|
| `reconstruct` | CPU single-image -> grounded PBR `.glb` sculptor guided by `skills/ar3w_weights.json` + `--evolve` stats |
| `route` | Contextual UCB1 + EMA backend selector (`--archetype`, `--device`, `--has-image`) on `ar3w_weights.json` |
| `evolve` | Persists verified quality, latency, `fg_iou`, signed volume, and reconstruction params into `ar3w_weights.json` |
| `sculpt` | Blueprint YAML/JSON -> `.glb` (11 SDF/CSG/botanical primitives, Loop subdiv, Taubin, 25 PBR presets) |
| `polish` | Weld marching-cubes seams, smooth normals, Taubin denoise, Mikktspace tangents |
| `graft` | Position/name-verified UV/tangent/PBR transfer onto mesh variants |
| `critic` | `<10ms` deterministic GLB geometry/skinning/grounding/symmetry audit + `--ref-image` visual fidelity gate |
| `schema` | `--compact` LLM blueprint cheat sheet or `--json-schema` |
| `graph` | CodeGraph `index` / `query <sym>` / `stats` across all repo languages |
| `caveman` | Token compressor for AI-to-AI plans/prompts (keeps code/paths/numbers/negations verbatim) |
| `metrics` | Pure-Rust PNG SSIM, PSNR, CIE76 Lab Delta-E, Silhouette IoU, Sobel edge & upper head-crop similarity (`--foreground`) |

## 4. High-Centrality Hotspots (`path:line`)

| Module | Lang | LOC | In/Out | Key Symbols |
|---|---|---:|---:|---|
| `verify/improve/blueprint_scaffold.py` | python | 10321 | 5/0 | _strip_injected_brief_annotations@138, _is_bust_head_subject@157, _clean_judge_question_text@169, _is_sports_car_subject@197, _is_botanical_tree_subject@214, _infer_leaf_style@225, _is_grounded_play_or_baby@237, _is_vehicle_subject@244 |
| `verify/test_improve.py` | python | 6413 | 0/2 | _ensure_fixture_recipes_root@31, _recipes_base@121, _latest_recipe@128, _echo_script@190, FakeJudge@213, log_message@214, do_POST@217, _fake_providers_yml@260 |
| `verify/improve/run_improve.py` | python | 3133 | 3/2 | beats_running_best@63, _rejudge_ratio@78, _t05@106, _resolve_reference_image@115, _pick_front_render@137, _deterministic_ref_eval@150, _ref_quality_adjustment@227, _compare_ref_metrics@240 |
| `verify/improve/providers.py` | python | 1616 | 7/0 | _handoff_mod@38, _model_param_billions@59, _is_small_text_model@86, _strip_thinking_prose@99, _extract_strict_json@112, ProviderError@144, Provider@151, endpoint@163 |
| `kit/agentrig-kit/src/geom.rs` | rust | 2119 | 4/1 | MeshData@6, v3_add@17, v3_sub@22, v3_scale@27, v3_dot@32, v3_cross@37, v3_len@46, v3_norm@51 |
| `kit/agentrig-kit/src/blueprint.rs` | rust | 814 | 7/0 | Blueprint@6, default_version@15, AssetMeta@20, default_category@30, default_scale_f32@34, MaterialSpec@39, default_preset@56, PartSpec@61 |
| `verify/test_scaffold_intelligence.py` | python | 3967 | 0/3 | _box_glb@495, _StubModel@688, _png_bytes@752, _Handler@766, _AsmStubModel@961, _AntModel@1140, _HeadRepairModel@1495, _make_watertight_box_glb@2086 |
| `verify/improve/surgical_repair.py` | python | 2043 | 2/1 | RepairAction@80, as_dict@88, _Ctx@98, index_of@113, boxes_of@119, body_parts@124, _name@132, _as_float@136 |
| `kit/agentrig-kit/src/main.rs` | rust | 2286 | 0/18 | blueprint@1, caveman@2, codegraph@3, critic@4, geom@5, glb@6, imgmetrics@7, pbr@8 |
| `kit/agentrig-kit/src/glb.rs` | rust | 1602 | 4/3 | GLB_MAGIC@10, CHUNK_JSON@11, CHUNK_BIN@12, GlbDoc@15, SculptSummary@22, PolishSummary@37, GraftSummary@50, zup_to_yup@64 |
| `kit/agentrig-kit/src/reconstruct.rs` | rust | 1816 | 2/6 | PriorBounds@14, default_height_z@29, PriorPalette@34, default_roughness@49, PriorTraits@54, ZSlicePrior@66, default_r@89, ReconstructionParams@94 |
| `verify/judge_vision.py` | python | 2019 | 3/0 | is_remote_endpoint@51, RateLimiter@57, configure@66, acquire@73, configure_rate_limit@106, acquire_rate_limit@114, JudgeError@119, load_api_key@123 |
| `verify/improve/skill_state.py` | python | 1551 | 3/1 | _retract_subject_failure_lessons@80, _drop_reference_specific@114, _is_noisy_oneoff@125, load@180, _canon_domain@227, _lesson_matches_domain@242, lessons_text@272, _trim_word_boundary@293 |
| `verify/video/storyboard.py` | python | 521 | 7/0 | latest_model_glb@40, resolve_resolution@61, load_storyboard@70, validate_storyboard@86, _fmt_srt_time@225, export_srt@234, sample_diagnostic_times@248, demo_storyboard@256 |
| `verify/improve/skill_3d_memory.py` | python | 1773 | 3/0 | safe_load_yaml@85, safe_dump_yaml@101, _slugify@107, _rgb_to_hex@112, _clamp_pbr_rgb@117, _tokenize@127, _expand_semantic_tokens@132, _paeth_predictor@140 |
| `os/agentos-ai/src/gguf.rs` | rust | 309 | 3/0 | GGUF_MAGIC@10, DEFAULT_ALIGNMENT@11, GgmlType@15, from_u32@27, block_elems@40, block_bytes@49, MetaValue@64, as_u32@82 |
| `kit/agentrig-kit/src/imgmetrics.rs` | rust | 731 | 4/0 | ImageMetrics@8, ForegroundMetrics@18, round_dec@30, paeth@35, decode_png_rgba_bytes@52, decode_png_rgb_bytes@198, load_png_rgba@204, load_png_rgb@213 |
| `verify/meshkit/geom.py` | python | 1052 | 2/1 | MeshPart@50, _rot_matrix@62, _normalize@73, _weld_canonical_vertices@83, _build_canonical_topology@92, _subdivide_loop_arrays@138, _taubin_smooth_arrays@217, compute_smooth_normals@246 |

## 5. Module Index by Subsystem

### `bench/` (1 files)
- `bench/run_kit_perf.py` (93L): _time@29, _git@43, main@50

### `kit/agentrig-kit/` (10 files)
- `kit/agentrig-kit/src/blueprint.rs` (814L): Blueprint@6, default_version@15, AssetMeta@20, default_category@30
- `kit/agentrig-kit/src/caveman.rs` (568L): CavemanMode@4, parse@11, as_str@20, CavemanStats@30
- `kit/agentrig-kit/src/codegraph.rs` (823L): SymbolDef@7, FileNode@15, DepEdge@24, LangStat@31
- `kit/agentrig-kit/src/critic.rs` (1124L): CriticFinding@10, PartMetrics@19, CriticReport@31, mat4_identity@57
- `kit/agentrig-kit/src/geom.rs` (2119L): MeshData@6, v3_add@17, v3_sub@22, v3_scale@27
- `kit/agentrig-kit/src/glb.rs` (1602L): GLB_MAGIC@10, CHUNK_JSON@11, CHUNK_BIN@12, GlbDoc@15
- `kit/agentrig-kit/src/imgmetrics.rs` (731L): ImageMetrics@8, ForegroundMetrics@18, round_dec@30, paeth@35
- `kit/agentrig-kit/src/main.rs` (2286L): blueprint@1, caveman@2, codegraph@3, critic@4
- `kit/agentrig-kit/src/pbr.rs` (356L): BakedPbr@7, PresetDef@16, preset_def@25, hash2@57
- `kit/agentrig-kit/src/reconstruct.rs` (1816L): PriorBounds@14, default_height_z@29, PriorPalette@34, default_roughness@49

### `os/agentos-ai/` (5 files)
- `os/agentos-ai/src/gguf.rs` (309L): GGUF_MAGIC@10, DEFAULT_ALIGNMENT@11, GgmlType@15, from_u32@27
- `os/agentos-ai/src/lib.rs` (8L): gguf@5, quant@6, transformer@7, volume@8
- `os/agentos-ai/src/quant.rs` (359L): SimdCaps@11, tier_name@19, f16_to_f32@32, f32_to_f16@60
- `os/agentos-ai/src/transformer.rs` (705L): sqrtf@18, expf@31, INV_LN2@34, LN2@35
- `os/agentos-ai/src/volume.rs` (102L): VOLUME_MAGIC@16, VOLUME_HEADER_SIZE@17, SECTOR_SIZE@18, WorkloadMode@21

### `os/agentos-kernel/` (7 files)
- `os/agentos-kernel/build.rs` (10L): main@1
- `os/agentos-kernel/src/arch.rs` (283L): qemu_exit@63, IdtEntry@79, fn@90, set_handler@94
- `os/agentos-kernel/src/boot.rs` (147L)
- `os/agentos-kernel/src/main.rs` (237L): arch@8, boot@9, memory@10, serial@11
- `os/agentos-kernel/src/memory.rs` (200L): PVH_MAGIC@7, HVM_MEMMAP_TYPE_RAM@8, MAX_MAPPED_PHYS@9, HEAP_SIZE@10
- `os/agentos-kernel/src/serial.rs` (61L): COM1@6, init@8, write_byte@22, SerialWriter@32
- `os/agentos-kernel/src/virtio_blk.rs` (255L): PCI_CFG_ADDR@10, PCI_CFG_DATA@11, VIRTIO_VENDOR@12, VIRTIO_BLK_LEGACY@13

### `os/scripts/` (3 files)
- `os/scripts/debloat_runner.sh` (28L)
- `os/scripts/pack_and_run.py` (251L): _f32_to_f16@22, _quantize_q8_0@27, _quantize_q4_0@40, build_selftest_gguf@54
- `os/scripts/reference_logits.py` (93L): weights@25, norm_weights@30, mat@35, rmsnorm@39

### `scripts/` (4 files)
- `scripts/agentrig_generate_castle.py` (327L): _to_png@48, _patch_banner_height@64, _score_candidate@81, _evaluate_candidate@107
- `scripts/normalize_glb.py` (481L): _align4@38, load_glb@45, write_glb@65, _read_accessor@84
- `scripts/render_readme_art.py` (1248L): s@58, font@65, make_canvas@79, draw_panel@95
- `scripts/run_all_pipelines_and_evolve.py` (432L): discover_active_recipes@30, run_all_and_evolve@54, main@408

### `scripts/runners/` (4 files)
- `scripts/runners/hunyuan3d21_runner.py` (361L): _ensure_rgba@23, _patch_mesh_utils_bpy@44, _unsafe_torch_load@61, _lowram_from_single_file@75
- `scripts/runners/spar3d_sf3d_fast.py` (135L): _configure_cpu_env@23, build_parser@31, _export_ar3w@47, main@76
- `scripts/runners/trellis2_runner.py` (430L): _ensure_rgba@26, _mem_stat@60, _BlockDiagMask@78, _sdpa_mea@89
- `scripts/runners/triposr_fast.py` (452L): _configure_cpu_env@23, _detect_ram_gib@31, pick_chunk_size@51, build_parser@61

### `scripts/templates/` (1 files)
- `scripts/templates/castle_v1/mesh.py` (48L): repo_root@18, main@29

### `verify/` (29 files)
- `verify/blender_asset_pipeline.py` (1559L): normalize_auto_rig_archetype@108, compute_lod_budgets@134, _rotate_tpl_frac@144, fit_skeleton_to_bounds@153
- `verify/blender_import_check.py` (129L): check@29, main@122
- `verify/blender_mcp_bridge.py` (787L): allowed_roots@70, validate_blender_code_ast@191, _find_kit_bin@223, _derive_asset_name@234
- `verify/glb_graft.py` (341L): _read_png_bytes@27, _extract_source_parts@46, _write_glb_chunks@74, _triplanar_uvs@90
- `verify/glb_materials.py` (250L): _load_styles@78, _luminance@90, _apply@94, read_glb@103
- `verify/glb_validate.py` (468L): GlbError@44, parse_glb@48, _accessor_slice@101, _check_indices@147
- `verify/image_metrics.py` (514L): _find_kit_bin@23, _run_rust_metrics@36, _paeth@65, _decode_png_rgb_pure@73
- `verify/judge_agreement.py` (125L): _norm@26, cohen_kappa@33, answers_from_report@44, compare@57
- `verify/judge_vision.py` (2019L): is_remote_endpoint@51, RateLimiter@57, configure@66, acquire@73
- `verify/perf_log.py` (222L): _busy_seconds@26, _usage@36, _model_server_usage@49, Recorder@73
- `verify/run_local_import.py` (148L): find_blender@30, run@62, import_one@80, main@98
- `verify/run_pipeline.py` (1140L): find_engine@38, _find_blender_bin@43, find_kit_bin@55, resolve_mesh_blueprint@78
- `verify/run_unity_import.py` (155L): find_unity@44, probe_licence@60, main@83
- `verify/sandbox_exec.py` (215L): SandboxUnavailable@37, scrubbed_env@41, _sb_quote@53, _macos_profile@57
- `verify/scene_precheck.py` (455L): _parse_glb_json@29, inspect_glb_geometry@50, inspect_glb_trimesh@121, programmatic_precheck@234
- `verify/test_cloud_local_handoff.py` (271L): _FakeModel@24, _Prov@30, complete@38, cloud_fn@77
- `verify/test_evolving_skill_mcp.py` (683L): check@25
- `verify/test_glb_validate.py` (160L): write_good@33, patch_accessor@39, expect_pass@72, expect_fail@82
- `verify/test_improve.py` (6413L): _ensure_fixture_recipes_root@31, _recipes_base@121, _latest_recipe@128, _echo_script@190
- `verify/test_judge_validity.py` (191L): check@25, _judge@31, _tree_manifest@59, flaky@127
- `verify/test_local_gen3d_t4.py` (234L): _make_png@32, _ck@33, _write_unscaled_castle_glb@42, main@224
- `verify/test_low_cpu.py` (252L): check@30, fingerprint@84, rejudge@88, _variant@139
- `verify/test_ratchet.py` (558L): check@38, P@86, V@91, _make_variant_tree@133
- `verify/test_rust_accelerators.py` (115L): _make_png@20, chunk@30, main@107

### `verify/fixtures/` (1 files)
- `verify/fixtures/make_dummy_rig.py` (139L): build@23, push@57, accessor@71

### `verify/godot/` (3 files)
- `verify/godot/castle_measure.gd` (293L): _initialize@27, _collect@75, _count_nodes@82, _measure@89
- `verify/godot/check_log.py` (126L): _is_benign_godot_headless_pair@38, find_real_errors@57, _self_test@79, main@110
- `verify/godot/verify_import.gd` (68L): _initialize@8, _walk@56

### `verify/improve/` (30 files)
- `verify/improve/__init__.py` (7L)
- `verify/improve/assembly_line.py` (2573L): _has_props@38, _is_nonwheeled_craft@58, _is_grounded_play_or_baby@84, plan_assembly_stations@91
- `verify/improve/blueprint_scaffold.py` (10321L): _strip_injected_brief_annotations@138, _is_bust_head_subject@157, _clean_judge_question_text@169, _is_sports_car_subject@197
- `verify/improve/castle.py` (646L): _discover_example_scripts@233, skill_pack@252, resolve_benchmark@281, author@326
- `verify/improve/cloud_local_handoff.py` (635L): split_cloud_local_enabled@43, build_local_worker_system@49, apply_local_worker_instructions@86, _find_kit_bin@166
- `verify/improve/coordinate_audit.py` (479L): _as_float@71, _loft_station_radii@78, summarize_blueprint_coordinates@98, select_architect_model@276
- `verify/improve/decide.py` (313L): _as_json@21, _fallback@37, _rows@43, triage@91
- `verify/improve/hybrid_front.py` (2180L): _align4_bytes@31, load_glb_raw@37, write_glb_raw@59, _read_accessor@78
- `verify/improve/local_gen3d.py` (804L): _import_3d_memory@32, ComputeProfile@60, to_dict@73, Gen3DResult@78
- `verify/improve/measure_baseline.py` (146L): _run_measured@32, _hashes@44, _pixel_difference@48, measure_gate@57
- `verify/improve/part_climb.py` (937L): _norm_key@30, _dedupe@34, discover_parts@49, load_ledger@118
- `verify/improve/persist_skill.sh` (81L): load@23, commit@58
- `verify/improve/providers.py` (1616L): _handoff_mod@38, _model_param_billions@59, _is_small_text_model@86, _strip_thinking_prose@99
- `verify/improve/ref_image.py` (941L): _detect_image_magic@45, _save_normalized_png@65, download_reference_url@114, _fetch_nvidia_nim_t2i@153
- `verify/improve/reward_models.py` (984L): parse_cosmos_binary_verdict@79, _discover_cosmos_model@136, score_with_cosmos_reason@159, score_with_local_hpsv2@228
- `verify/improve/rewrite.py` (693L): registry_constraints@35, skill_craft_context@59, validate_mesh_python_ast@138, judge_feedback@192
- `verify/improve/rig_styles.py` (763L): _v_add@33, _v_sub@37, _v_scale@41, _v_dot@45
- `verify/improve/run_improve.py` (3133L): beats_running_best@63, _rejudge_ratio@78, _t05@106, _resolve_reference_image@115
- `verify/improve/run_skill_cycle.py` (267L): _recipe_id_from_report@31, _discover_packs@47, _winner_score@66, _checkpoint@73
- `verify/improve/setup_llamacpp.sh` (297L): is_valid_gguf@60, add_mirror@120, resolve_repo_files@172, fetch_gguf@210
- `verify/improve/setup_triposr.sh` (82L)
- `verify/improve/skill_3d_memory.py` (1773L): safe_load_yaml@85, safe_dump_yaml@101, _slugify@107, _rgb_to_hex@112
- `verify/improve/skill_eval.py` (798L): estimate_tokens@41, skill_content_hash@47, load_evals@51, _write_tiny_png@58
- `verify/improve/skill_state.py` (1551L): _retract_subject_failure_lessons@80, _drop_reference_specific@114, _is_noisy_oneoff@125, load@180

### `verify/meshkit/` (4 files)
- `verify/meshkit/__init__.py` (61L)
- `verify/meshkit/geom.py` (1052L): MeshPart@50, _rot_matrix@62, _normalize@73, _weld_canonical_vertices@83
- `verify/meshkit/glb_io.py` (262L): _zup_to_yup@15, compute_tangents@26, _GlbBin@78, _align4@84
- `verify/meshkit/textures.py` (574L): PbrMaterial@13, list_presets@207, encode_rgba_png@212, chunk@220

### `verify/unity/` (2 files)
- `verify/unity/AgentRigImportCheck.cs` (186L): AgentRigImportCheck@23, Request@29, ClampedClip@36, Result@48
- `verify/unity/ci_run.sh` (59L)

### `verify/video/` (14 files)
- `verify/video/__init__.py` (1L)
- `verify/video/audio_synth.py` (564L): _has_py_module@41, detect_audio_backends@48, _write_pcm16_wav@77, synthesize_note_timeline@100
- `verify/video/custom_film.py` (787L): _init_custom_worker@36, _render_custom_frame_worker@42, _resolve_workers@48, validate_film_code_ast@111
- `verify/video/deliver_check.py` (366L): detect_ffmpeg_tools@35, probe_streams@42, check_decode_integrity@95, parse_ebur128_output@118
- `verify/video/director_3d.py` (490L): _resolve_workers@31, validate_3d_assets@56, build_3d_shot_plan@86, generate_blender_director_script@150
- `verify/video/engines.py` (397L): detect_video_engines@32, generate_remotion_project@53, render_remotion@204, generate_manim_scene@228
- `verify/video/film_worker.py` (35L): main@19
- `verify/video/plan_movie.py` (1055L): discover_available_casts@60, resolve_cast_glb@78, infer_hdri@114, inspect_glb_clips@127
- `verify/video/render_2d.py` (742L): _resolve_workers@27, _ease_out_cubic@37, _active_caption@42, _active_shot@51
- `verify/video/run_video.py` (213L): run_video_pipeline@39, main@183
- `verify/video/scene_builder.py` (871L): discover_available_casts@234, inspect_glb_clips@251, infer_environment@273, _pick_clip@290
- `verify/video/storyboard.py` (521L): latest_model_glb@40, resolve_resolution@61, load_storyboard@70, validate_storyboard@86
- `verify/video/test_video_skill.py` (411L): _write_minimal_glb@29, pack_f32@50, _check_custom_film_sandbox@114, render@122
- `verify/video/video_skill_state.py` (453L): default_video_state@56, load_video_state@95, save_video_state@114, _lesson_id@127

### `verify/web/` (10 files)
- `verify/web/castle_shots.mjs` (115L): parseArgs@21, main@34
- `verify/web/castle_shots_page.mjs` (259L): _studioGradient@26, pickClearInteriorPoint@54
- `verify/web/check.mjs` (181L): say@24, channelsOf@31, snapshot@45, movedCount@54
- `verify/web/fx_pipeline.mjs` (898L): resolveFxConfig@142, _injectShaderMarkers@184, enhancePbrMaterials@277, createCascadedShadowRig@407
- `verify/web/harness.mjs` (125L): findFirst@16, rewriteCopy@21, vendor@33, serve@76
- `verify/web/render_shots.mjs` (218L): parseArgs@21, stitchSheet@36, main@106
- `verify/web/render_video_3d.mjs` (246L): defaultWorkers@24, parseArgs@29, serveVideoStage@44, readCached@47
- `verify/web/run_web_import.mjs` (106L): parseArgs@18, main@31
- `verify/web/shots_page.mjs` (209L): _studioGradient@17
- `verify/web/video_stage_page.mjs` (853L): lerpAngleDeg@29, groundHeightAt@34, detectSoftwareGl@47, buildProceduralEnvMap@61

## 6. Critical Invariants + Env Vars

- Coordinate space: `+X` forward, `+Y` left/right, `+Z` up; `Z=0.0` floor contact; `max(rgb) >= 0.24` dark materials.
- Explicit `--reference-image` FAIL loudly if HTTP fetch fails (no silent fallback).
- `AGENTRIG_SPLIT_CLOUD_LOCAL=1`: Cloud Reasoner writes Caveman-compressed plan -> Local 4B worker (`4096` ctx, zero `<think>`) compiles output -> deterministic validator + cloud fallback.
- `AGENTRIG_KIT_BIN`: override compiled Rust binary path. `AGENTRIG_CAVEMAN_MODE=full|ultra|lite` (default `full`).
- CI rule (`CLAUDE.md`): never push twice rapidly on same branch (`cancel-in-progress: true` on `push`; `workflow_dispatch` uses `github.run_id`).
