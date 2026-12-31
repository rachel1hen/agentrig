# AgentRig CodeGraph + Agent Map (Caveman AI Index)

Read this file + `README.md` FIRST on fresh context. Zero broad repo grep loops.

## 1. Repo Footprint

- Source files: **111** | Total LOC: **76309** | Rust share: **11904 LOC (15.6%)** | Graph edges: **82**

| Lang | Files | LOC | Share |
|---|---:|---:|---:|
| `python` | 72 | 60911 | 79.8% |
| `rust` | 21 | 11904 | 15.6% |
| `javascript` | 9 | 2259 | 3.0% |
| `shell` | 6 | 688 | 0.9% |
| `gdscript` | 2 | 361 | 0.5% |
| `csharp` | 1 | 186 | 0.2% |

## 2. Core Pipeline Data Flow

```text
Prompt / --reference-image
  ├─[neural path]──> verify/improve/local_gen3d.py (TripoSR fast / Hunyuan3D / TRELLIS.2)
  │                     └─> verify/improve/hybrid_front.py -> agentrig-kit polish (Rust)
  └─[direct_mesh]──> verify/improve/blueprint_scaffold.py (optional Cloud->Local handoff + Caveman)
                        └─> verify/improve/assembly_line.py -> agentrig-kit sculpt + critic (Rust)
        │
        ▼
verify/run_pipeline.py (glTF-Validator + image_metrics/agentrig-kit metrics + Blender + Godot 4 + Three.js + Playwright)
        │
        ▼
verify/judge_vision.py (canary-guarded VLM, ref_vs_render strip) -> verify/improve/run_improve.py -> improve-promote PR
```

## 3. Native Rust Binary (`kit/agentrig-kit`)

| Subcommand | Role |
|---|---|
| `sculpt` | Blueprint YAML/JSON -> `.glb` (11 SDF/CSG/botanical primitives, Loop subdiv, Taubin, 21 PBR presets) |
| `polish` | Weld marching-cubes seams, smooth normals, Taubin denoise, Mikktspace tangents |
| `graft` | Position/name-verified UV/tangent/PBR transfer onto mesh variants |
| `critic` | `<10ms` deterministic GLB geometry/skinning/grounding/symmetry audit |
| `schema` | `--compact` LLM blueprint cheat sheet or `--json-schema` |
| `graph` | CodeGraph `index` / `query <sym>` / `stats` across all repo languages |
| `caveman` | Token compressor for AI-to-AI plans/prompts (keeps code/paths/numbers/negations verbatim) |
| `metrics` | Pure-Rust PNG SSIM, PSNR, CIE76 Lab Delta-E, Silhouette IoU (`image_metrics.py` accelerator) |

## 4. High-Centrality Hotspots (`path:line`)

| Module | Lang | LOC | In/Out | Key Symbols |
|---|---|---:|---:|---|
| `verify/improve/blueprint_scaffold.py` | python | 9603 | 4/0 | _strip_injected_brief_annotations@133, _is_sports_car_subject@159, _is_botanical_tree_subject@176, _infer_leaf_style@187, _is_grounded_play_or_baby@199, _is_vehicle_subject@206, slugify_asset@219, classify_archetype@235 |
| `verify/test_improve.py` | python | 6283 | 0/2 | _ensure_fixture_recipes_root@31, _recipes_base@121, _latest_recipe@128, _echo_script@190, FakeJudge@213, log_message@214, do_POST@217, _fake_providers_yml@260 |
| `verify/improve/providers.py` | python | 1610 | 6/0 | _handoff_mod@38, _model_param_billions@59, _is_small_text_model@86, _strip_thinking_prose@99, _extract_strict_json@112, ProviderError@144, Provider@151, endpoint@163 |
| `kit/agentrig-kit/src/geom.rs` | rust | 2119 | 3/1 | MeshData@6, v3_add@17, v3_sub@22, v3_scale@27, v3_dot@32, v3_cross@37, v3_len@46, v3_norm@51 |
| `kit/agentrig-kit/src/blueprint.rs` | rust | 798 | 6/0 | Blueprint@6, default_version@15, AssetMeta@20, default_category@30, default_scale_f32@34, MaterialSpec@39, default_preset@56, PartSpec@61 |
| `verify/improve/surgical_repair.py` | python | 2043 | 2/1 | RepairAction@80, as_dict@88, _Ctx@98, index_of@113, boxes_of@119, body_parts@124, _name@132, _as_float@136 |
| `verify/improve/run_improve.py` | python | 2447 | 1/2 | beats_running_best@62, _rejudge_ratio@77, _regressed_passing_question@92, recipe_dir@129, _ver_sort_key@134, discover_recipes@140, resolve_recipe_selector@186, detect_scaffold_request@229 |
| `verify/test_scaffold_intelligence.py` | python | 3325 | 0/2 | _box_glb@494, _StubModel@687, _png_bytes@751, _Handler@765, _AsmStubModel@960, _AntModel@1139, _HeadRepairModel@1494, _make_watertight_box_glb@2085 |
| `kit/agentrig-kit/src/glb.rs` | rust | 1601 | 3/3 | GLB_MAGIC@10, CHUNK_JSON@11, CHUNK_BIN@12, GlbDoc@15, SculptSummary@22, PolishSummary@37, GraftSummary@50, zup_to_yup@64 |
| `kit/agentrig-kit/src/main.rs` | rust | 1598 | 0/16 | blueprint@1, caveman@2, codegraph@3, critic@4, geom@5, glb@6, imgmetrics@7, pbr@8 |
| `verify/video/storyboard.py` | python | 521 | 7/0 | latest_model_glb@40, resolve_resolution@61, load_storyboard@70, validate_storyboard@86, _fmt_srt_time@225, export_srt@234, sample_diagnostic_times@248, demo_storyboard@256 |
| `os/agentos-ai/src/gguf.rs` | rust | 309 | 3/0 | GGUF_MAGIC@10, DEFAULT_ALIGNMENT@11, GgmlType@15, from_u32@27, block_elems@40, block_bytes@49, MetaValue@64, as_u32@82 |
| `verify/judge_vision.py` | python | 1839 | 1/0 | is_remote_endpoint@47, RateLimiter@53, configure@62, acquire@69, configure_rate_limit@102, acquire_rate_limit@110, JudgeError@115, load_api_key@119 |
| `verify/meshkit/geom.py` | python | 1052 | 2/1 | MeshPart@50, _rot_matrix@62, _normalize@73, _weld_canonical_vertices@83, _build_canonical_topology@92, _subdivide_loop_arrays@138, _taubin_smooth_arrays@217, compute_smooth_normals@246 |
| `kit/agentrig-kit/src/codegraph.rs` | rust | 819 | 2/0 | SymbolDef@7, FileNode@15, DepEdge@24, LangStat@31, Hotspot@39, GraphIndex@50, QueryMatch@63, QueryResult@73 |
| `verify/improve/rewrite.py` | python | 682 | 3/1 | registry_constraints@30, skill_craft_context@53, validate_mesh_python_ast@132, judge_feedback@181, parse_python@209, apply_python_patches@230, build_mesh_prompt@270, propose_mesh@318 |
| `verify/test_surgical_repair.py` | python | 1212 | 0/2 | check@45, stubby_quadruped@57, clean_articulated@101, _load_recipe_blueprint@139, _leg_positions@147, _at_positions@156, _relative_offsets@164, harmful@301 |
| `os/agentos-ai/src/transformer.rs` | rust | 512 | 1/3 | sqrtf@18, expf@31, INV_LN2@34, LN2@35, powf_pos@45, lnf@54, sincosf@66, TWO_PI@67 |

## 5. Module Index by Subsystem

### `kit/agentrig-kit/` (9 files)
- `kit/agentrig-kit/src/blueprint.rs` (798L): Blueprint@6, default_version@15, AssetMeta@20, default_category@30
- `kit/agentrig-kit/src/caveman.rs` (568L): CavemanMode@4, parse@11, as_str@20, CavemanStats@30
- `kit/agentrig-kit/src/codegraph.rs` (819L): SymbolDef@7, FileNode@15, DepEdge@24, LangStat@31
- `kit/agentrig-kit/src/critic.rs` (1024L): CriticFinding@9, PartMetrics@18, CriticReport@30, mat4_identity@51
- `kit/agentrig-kit/src/geom.rs` (2119L): MeshData@6, v3_add@17, v3_sub@22, v3_scale@27
- `kit/agentrig-kit/src/glb.rs` (1601L): GLB_MAGIC@10, CHUNK_JSON@11, CHUNK_BIN@12, GlbDoc@15
- `kit/agentrig-kit/src/imgmetrics.rs` (600L): ImageMetrics@8, ForegroundMetrics@18, round_dec@28, paeth@33
- `kit/agentrig-kit/src/main.rs` (1598L): blueprint@1, caveman@2, codegraph@3, critic@4
- `kit/agentrig-kit/src/pbr.rs` (339L): BakedPbr@7, PresetDef@16, preset_def@25, hash2@53

### `os/agentos-ai/` (5 files)
- `os/agentos-ai/src/gguf.rs` (309L): GGUF_MAGIC@10, DEFAULT_ALIGNMENT@11, GgmlType@15, from_u32@27
- `os/agentos-ai/src/lib.rs` (8L): gguf@5, quant@6, transformer@7, volume@8
- `os/agentos-ai/src/quant.rs` (351L): SimdCaps@11, tier_name@19, f16_to_f32@32, f32_to_f16@60
- `os/agentos-ai/src/transformer.rs` (512L): sqrtf@18, expf@31, INV_LN2@34, LN2@35
- `os/agentos-ai/src/volume.rs` (102L): VOLUME_MAGIC@16, VOLUME_HEADER_SIZE@17, SECTOR_SIZE@18, WorkloadMode@21

### `os/agentos-kernel/` (7 files)
- `os/agentos-kernel/build.rs` (10L): main@1
- `os/agentos-kernel/src/arch.rs` (263L): qemu_exit@51, IdtEntry@66, fn@77, set_handler@81
- `os/agentos-kernel/src/boot.rs` (147L)
- `os/agentos-kernel/src/main.rs` (237L): arch@8, boot@9, memory@10, serial@11
- `os/agentos-kernel/src/memory.rs` (192L): PVH_MAGIC@7, HVM_MEMMAP_TYPE_RAM@8, MAX_MAPPED_PHYS@9, HEAP_SIZE@10
- `os/agentos-kernel/src/serial.rs` (59L): COM1@6, init@8, write_byte@21, SerialWriter@30
- `os/agentos-kernel/src/virtio_blk.rs` (248L): PCI_CFG_ADDR@10, PCI_CFG_DATA@11, VIRTIO_VENDOR@12, VIRTIO_BLK_LEGACY@13

### `os/scripts/` (2 files)
- `os/scripts/debloat_runner.sh` (28L)
- `os/scripts/pack_and_run.py` (251L): _f32_to_f16@22, _quantize_q8_0@27, _quantize_q4_0@40, build_selftest_gguf@54

### `scripts/` (3 files)
- `scripts/agentrig_generate_castle.py` (327L): _to_png@48, _patch_banner_height@64, _score_candidate@81, _evaluate_candidate@107
- `scripts/normalize_glb.py` (481L): _align4@38, load_glb@45, write_glb@65, _read_accessor@84
- `scripts/render_readme_art.py` (1248L): s@58, font@65, make_canvas@79, draw_panel@95

### `scripts/runners/` (3 files)
- `scripts/runners/hunyuan3d21_runner.py` (361L): _ensure_rgba@23, _patch_mesh_utils_bpy@44, _unsafe_torch_load@61, _lowram_from_single_file@75
- `scripts/runners/trellis2_runner.py` (430L): _ensure_rgba@26, _mem_stat@60, _BlockDiagMask@78, _sdpa_mea@89
- `scripts/runners/triposr_fast.py` (197L): _configure_cpu_env@23, _detect_ram_gib@31, pick_chunk_size@51, build_parser@61

### `scripts/templates/` (1 files)
- `scripts/templates/castle_v1/mesh.py` (48L): repo_root@18, main@29

### `verify/` (21 files)
- `verify/blender_asset_pipeline.py` (686L): compute_lod_budgets@76, fit_skeleton_to_bounds@86, _map@99, detect_unirig@139
- `verify/blender_import_check.py` (129L): check@29, main@122
- `verify/blender_mcp_bridge.py` (254L): validate_blender_code_ast@94, dispatch_tool@119, handle_jsonrpc_message@190, serve_stdio@231
- `verify/glb_graft.py` (336L): _read_png_bytes@27, _extract_source_parts@46, _write_glb_chunks@74, _triplanar_uvs@90
- `verify/glb_materials.py` (250L): _load_styles@78, _luminance@90, _apply@94, read_glb@103
- `verify/glb_validate.py` (468L): GlbError@44, parse_glb@48, _accessor_slice@101, _check_indices@147
- `verify/image_metrics.py` (447L): _find_kit_bin@23, _run_rust_metrics@36, _paeth@65, _decode_png_rgb_pure@73
- `verify/judge_vision.py` (1839L): is_remote_endpoint@47, RateLimiter@53, configure@62, acquire@69
- `verify/run_local_import.py` (148L): find_blender@30, run@62, import_one@80, main@98
- `verify/run_pipeline.py` (995L): find_engine@37, _find_blender_bin@42, find_kit_bin@54, resolve_mesh_blueprint@77
- `verify/run_unity_import.py` (155L): find_unity@44, probe_licence@60, main@83
- `verify/scene_precheck.py` (455L): _parse_glb_json@29, inspect_glb_geometry@50, inspect_glb_trimesh@121, programmatic_precheck@234
- `verify/test_cloud_local_handoff.py` (271L): _FakeModel@24, _Prov@30, complete@38, cloud_fn@77
- `verify/test_glb_validate.py` (160L): write_good@33, patch_accessor@39, expect_pass@72, expect_fail@82
- `verify/test_improve.py` (6283L): _ensure_fixture_recipes_root@31, _recipes_base@121, _latest_recipe@128, _echo_script@190
- `verify/test_local_gen3d_t4.py` (234L): _make_png@32, _ck@33, _write_unscaled_castle_glb@42, main@224
- `verify/test_ratchet.py` (369L): check@37, P@85, V@90, _make_variant_tree@132
- `verify/test_rust_accelerators.py` (115L): _make_png@20, chunk@30, main@107
- `verify/test_scaffold_intelligence.py` (3325L): _box_glb@494, _StubModel@687, _png_bytes@751, _Handler@765
- `verify/test_surgical_repair.py` (1212L): check@45, stubby_quadruped@57, clean_articulated@101, _load_recipe_blueprint@139
- `verify/workbench_render.py` (543L): find_blender@34, _detect_physical_cores@57, build_workbench_script@72, _set_workbench_clay@146

### `verify/fixtures/` (1 files)
- `verify/fixtures/make_dummy_rig.py` (139L): build@23, push@57, accessor@71

### `verify/godot/` (3 files)
- `verify/godot/castle_measure.gd` (293L): _initialize@27, _collect@75, _count_nodes@82, _measure@89
- `verify/godot/check_log.py` (126L): _is_benign_godot_headless_pair@38, find_real_errors@57, _self_test@79, main@110
- `verify/godot/verify_import.gd` (68L): _initialize@8, _walk@56

### `verify/improve/` (28 files)
- `verify/improve/__init__.py` (7L)
- `verify/improve/assembly_line.py` (2573L): _has_props@38, _is_nonwheeled_craft@58, _is_grounded_play_or_baby@84, plan_assembly_stations@91
- `verify/improve/blueprint_scaffold.py` (9603L): _strip_injected_brief_annotations@133, _is_sports_car_subject@159, _is_botanical_tree_subject@176, _infer_leaf_style@187
- `verify/improve/castle.py` (628L): _discover_example_scripts@215, skill_pack@234, resolve_benchmark@263, author@308
- `verify/improve/cloud_local_handoff.py` (635L): split_cloud_local_enabled@43, build_local_worker_system@49, apply_local_worker_instructions@86, _find_kit_bin@166
- `verify/improve/coordinate_audit.py` (479L): _as_float@71, _loft_station_radii@78, summarize_blueprint_coordinates@98, select_architect_model@276
- `verify/improve/decide.py` (313L): _as_json@21, _fallback@37, _rows@43, triage@91
- `verify/improve/hybrid_front.py` (1129L): _align4_bytes@31, load_glb_raw@37, write_glb_raw@59, _read_accessor@78
- `verify/improve/local_gen3d.py` (615L): ComputeProfile@46, to_dict@59, Gen3DResult@64, to_dict@75
- `verify/improve/part_climb.py` (931L): _norm_key@28, _dedupe@32, discover_parts@47, load_ledger@116
- `verify/improve/persist_skill.sh` (81L): load@23, commit@58
- `verify/improve/providers.py` (1610L): _handoff_mod@38, _model_param_billions@59, _is_small_text_model@86, _strip_thinking_prose@99
- `verify/improve/ref_image.py` (935L): _detect_image_magic@45, _save_normalized_png@59, download_reference_url@108, _fetch_nvidia_nim_t2i@147
- `verify/improve/reward_models.py` (983L): parse_cosmos_binary_verdict@79, _discover_cosmos_model@136, score_with_cosmos_reason@158, score_with_local_hpsv2@227
- `verify/improve/rewrite.py` (682L): registry_constraints@30, skill_craft_context@53, validate_mesh_python_ast@132, judge_feedback@181
- `verify/improve/rig_styles.py` (763L): _v_add@33, _v_sub@37, _v_scale@41, _v_dot@45
- `verify/improve/run_improve.py` (2447L): beats_running_best@62, _rejudge_ratio@77, _regressed_passing_question@92, recipe_dir@129
- `verify/improve/run_skill_cycle.py` (267L): _recipe_id_from_report@31, _discover_packs@47, _winner_score@66, _checkpoint@73
- `verify/improve/setup_llamacpp.sh` (297L): is_valid_gguf@60, add_mirror@120, resolve_repo_files@172, fetch_gguf@210
- `verify/improve/setup_triposr.sh` (66L)
- `verify/improve/skill_eval.py` (680L): estimate_tokens@40, skill_content_hash@46, load_evals@50, _write_tiny_png@57
- `verify/improve/skill_state.py` (1075L): _is_noisy_oneoff@69, load@124, _canon_domain@163, _lesson_matches_domain@178
- `verify/improve/start_llamacpp.sh` (157L): detect_physical_cores@40
- `verify/improve/surgical_repair.py` (2043L): RepairAction@80, as_dict@88, _Ctx@98, index_of@113

### `verify/meshkit/` (4 files)
- `verify/meshkit/__init__.py` (61L)
- `verify/meshkit/geom.py` (1052L): MeshPart@50, _rot_matrix@62, _normalize@73, _weld_canonical_vertices@83
- `verify/meshkit/glb_io.py` (262L): _zup_to_yup@15, compute_tangents@26, _GlbBin@78, _align4@84
- `verify/meshkit/textures.py` (574L): PbrMaterial@13, list_presets@207, encode_rgba_png@212, chunk@220

### `verify/unity/` (2 files)
- `verify/unity/AgentRigImportCheck.cs` (186L): AgentRigImportCheck@23, Request@29, ClampedClip@36, Result@48
- `verify/unity/ci_run.sh` (59L)

### `verify/video/` (13 files)
- `verify/video/__init__.py` (1L)
- `verify/video/audio_synth.py` (564L): _has_py_module@41, detect_audio_backends@48, _write_pcm16_wav@77, synthesize_note_timeline@100
- `verify/video/custom_film.py` (699L): _init_custom_worker@32, _render_custom_frame_worker@38, _resolve_workers@44, validate_film_code_ast@103
- `verify/video/deliver_check.py` (366L): detect_ffmpeg_tools@35, probe_streams@42, check_decode_integrity@95, parse_ebur128_output@118
- `verify/video/director_3d.py` (490L): _resolve_workers@31, validate_3d_assets@56, build_3d_shot_plan@86, generate_blender_director_script@150
- `verify/video/engines.py` (397L): detect_video_engines@32, generate_remotion_project@53, render_remotion@204, generate_manim_scene@228
- `verify/video/plan_movie.py` (1055L): discover_available_casts@60, resolve_cast_glb@78, infer_hdri@114, inspect_glb_clips@127
- `verify/video/render_2d.py` (742L): _resolve_workers@27, _ease_out_cubic@37, _active_caption@42, _active_shot@51
- `verify/video/run_video.py` (213L): run_video_pipeline@39, main@183
- `verify/video/scene_builder.py` (871L): discover_available_casts@234, inspect_glb_clips@251, infer_environment@273, _pick_clip@290
- `verify/video/storyboard.py` (521L): latest_model_glb@40, resolve_resolution@61, load_storyboard@70, validate_storyboard@86
- `verify/video/test_video_skill.py` (370L): _write_minimal_glb@29, pack_f32@50, main@114
- `verify/video/video_skill_state.py` (453L): default_video_state@56, load_video_state@95, save_video_state@114, _lesson_id@127

### `verify/web/` (9 files)
- `verify/web/castle_shots.mjs` (112L): parseArgs@21, main@33
- `verify/web/castle_shots_page.mjs` (254L): _studioGradient@18, pickClearInteriorPoint@46
- `verify/web/check.mjs` (181L): say@24, channelsOf@31, snapshot@45, movedCount@54
- `verify/web/harness.mjs` (97L): findFirst@16, rewriteCopy@21, vendor@33, serve@76
- `verify/web/render_shots.mjs` (214L): parseArgs@21, stitchSheet@35, main@105
- `verify/web/render_video_3d.mjs` (246L): defaultWorkers@24, parseArgs@29, serveVideoStage@44, readCached@47
- `verify/web/run_web_import.mjs` (106L): parseArgs@18, main@31
- `verify/web/shots_page.mjs` (223L): _studioGradient@9
- `verify/web/video_stage_page.mjs` (826L): lerpAngleDeg@22, groundHeightAt@27, detectSoftwareGl@40, buildProceduralEnvMap@54

## 6. Critical Invariants + Env Vars

- Coordinate space: `+X` forward, `+Y` left/right, `+Z` up; `Z=0.0` floor contact; `max(rgb) >= 0.24` dark materials.
- Explicit `--reference-image` FAIL loudly if HTTP fetch fails (no silent fallback).
- `AGENTRIG_SPLIT_CLOUD_LOCAL=1`: Cloud Reasoner writes Caveman-compressed plan -> Local 4B worker (`4096` ctx, zero `<think>`) compiles output -> deterministic validator + cloud fallback.
- `AGENTRIG_KIT_BIN`: override compiled Rust binary path. `AGENTRIG_CAVEMAN_MODE=full|ultra|lite` (default `full`).
- CI rule (`CLAUDE.md`): never push twice rapidly on same branch (`cancel-in-progress: true` on `push`; `workflow_dispatch` uses `github.run_id`).
