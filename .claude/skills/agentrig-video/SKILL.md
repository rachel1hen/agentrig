---
name: agentrig-video
description: Modular 100% local CPU/GPU short-film & motion sub-skill built on `agentrig`, combining `make-the-film`'s 5-step causal production loop with 2D explainers, composable scenes, tutorials, Remotion, Manim, Rive, procedural `custom_code`, and animated multi-shot 3D shorts with Kokoro-82M / edge-tts and Rhubarb ARKit lip-sync.
requires:
  - agentrig
---

# AgentRig Video (`agentrig-video`) — Modular Short-Film Sub-Skill

`agentrig-video` composes on top of core **`agentrig`** (`requires: [agentrig]`) without adding video bloat to 3D authoring. It fuses **`JamesDimachkie/make-the-film`**'s end-to-end filmmaking discipline (Apache-2.0) with AgentRig's 100% local CPU/GPU renderers and self-evolving verification loop.

- **100% Local-First:** Zero paid cloud video/3D/TTS APIs are ever required.
- **Composable 3D Contract:** Every GLB in `3d_storyboard` passes `verify/scene_precheck.py` + `verify/image_metrics.py`.
- **What Counts:** Make the film about something animate where things act, react, and change one another — never a passive turntable.

## Supported Modes & Engines

| Mode | Best For | Engine & Artifacts |
|---|---|---|
| `3d_storyboard` | Multi-shot animated 3D shorts (camera keyframes, optical DOF rack-focus, HDRI, ARKit lip-sync) | `verify/video/director_3d.py` + `verify/web/render_video_3d.mjs` + `blender_render_3d.py` |
| `custom_code` | Self-contained AST-sandboxed Python/NumPy/Pillow procedural films + synced stereo audio on one clock | `verify/video/custom_film.py` -> editable `film_renderer.py` + raw RGB pipe to `ffmpeg` |
| `2d_explainer` | Editorial character shorts (paper grain, kinetic typography, UI cards) | `verify/video/render_2d.py` + Playwright SVG |
| `2d_tutorial` | Beat-synced music/piano tutorials (numbered keys, animated finger) | `verify/video/render_2d.py` + FluidSynth / harmonic WAV |
| `2d_scene` | Composable motion scenes (charts, node flows, cards, custom SVG) | `verify/video/render_2d.py` (`elements[]` + spring physics) |
| `remotion` | React/TSX programmatic video (`npx skills add remotion-dev/skills`, Remocn) | `verify/video/engines.py` -> `remotion_project/` |
| `manim` | Mathematical/technical animations, vector morphs, formulas | `verify/video/engines.py` -> `manim_scene.py` |
| `rive` | Interactive `.riv` state-machine character rigs driven by visemes | `verify/video/engines.py` -> `rive_stage/rive_stage.html` |

## CPU Audio, Voiceover & Lip-Sync (`verify/video/audio_synth.py`)

- **TTS (`--tts-engine auto|kokoro|edge_tts|piper|espeak`):** Local **Kokoro-82M** (`af_heart`), free **`edge-tts`** (`.vtt` subtitles), or Piper / `espeak-ng` / deterministic cadence fallback.
- **Lip-Sync (`lipsync.json`):** **Rhubarb Lip Sync** (or PCM envelope fallback) mapping Preston-Blair visemes to **ARKit** blendshapes (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthSmileLeft/Right`).
- **Music & Synced Score:** **FluidSynth** + `.sf2` SoundFont, harmonic synthesis, or `custom_code`'s shared-clock stereo synthesizer (WAV capped at `<= -1.5 dBTP`).

## 5-Step Production Loop (`make-the-film` × AgentRig — Never Render Blind)

1. **Find What Happens (`causal_arc`):** State the film in two sentences — `"this happens, so that happens"` and what is different at the end. Open a real picture from the film within minutes (`verify/video/storyboard.py`).
2. **Proof Your Biggest Doubt:** Run a minimal proof test first (`--diagnostic-only` -> `contact_sheet.png`, `proof_frame.png`, and `verify/scene_precheck.py` for 3D casts) to confirm seams, framing, and forward motion before committing.
3. **Build to a Workprint (`--workprint`):** Render the full cut end-to-end with synced audio on the same clock at fast preview scale (`workprint.mp4`), keeping the workprint intact as your baseline.
4. **Look, Name, Change:** Inspect where films break — **first frame, last frame, both sides of every shot join, and fastest motion**. Name what a viewer would miss or misread, change the pose/camera/shot/mood causing it, and inspect again (`verify/image_metrics.py`).
5. **Deliver What You Saw (`verify/video/deliver_check.py`):** Render master `output.mp4`, hand over editable sources (`storyboard.json`, `film_renderer.py`, `blender_render_3d.py`), and verify TWO ways:
   - **By measurement:** `ffprobe` streams/length, `ffmpeg -v error -xerror -f null -` full decode, A/V sync delta, and `ebur128=peak=true` loudness + true-peak headroom on the **delivered AAC file**.
   - **By eye:** Decoded frames from `output.mp4` (`delivered_sheet-001.png` + break-point stills). Always report audio balance/feel honestly as **unheard**.

## References & Self-Evolution

- **[TOOLING.md](TOOLING.md):** Hardware budgets, 5-step heavier-means discipline, headless NVIDIA EGL ICD setup, tested `ffmpeg`/`ffprobe`/`ebur128` commands, and unheard-audio rules.
- **[examples/prompts.md](examples/prompts.md):** Open 1–2 sentence briefs & operational notes for `3d_storyboard`, `custom_code`, and `2d_scene`.
- **Self-Evolving Loop (`verify/video/video_skill_state.py`):** Distills durable lessons from `movie_report.json` into `skills/video_state.yml` and updates the block below behind an A/B regression gate (`verify/improve/skill_eval.py`).

## Quick Commands

```bash
# Diagnostic beat stills + contact_sheet.png (never render blind)
python3 verify/video/run_video.py --demo 3d_storyboard --diagnostic-only --outdir out/video_3d
python3 verify/video/run_video.py --demo custom_code --diagnostic-only --outdir out/video_custom

# Full 5-step prompt-to-movie pipeline (workprint -> critique -> master -> deliver_check.py)
python3 verify/video/plan_movie.py --prompt "A golden knight slashes forward" --mode 3d_storyboard --workprint --outdir out/movie

# Self-evolve skill rules from a run + verify hygiene & Open Agent Skills evals
python3 verify/video/video_skill_state.py --evolve-from out/movie --state skills/video_state.yml --sync-skill-doc
python3 verify/video/test_video_skill.py
```

<!-- AGENTRIG_VIDEO_SKILL_EVOLVED:START -->
## Evolved Production Rules (Auto-Updated via `video_skill_state.py`)

- Keep intermediate WAV peaks <= -1.5 dBTP and verify EBU R128 true peak on the delivered AAC MP4 (AAC overshoots WAV peaks).
- Anchor every short to a 2-sentence causal arc ('this happens, so that happens') and establish visible motion in frame one.
- Verify character attack/slash clips sweep forward (+X) across camera on decoded motion frames, never backward behind the shoulder.
- Inspect first frame, last frame, every shot join, and peak motion frames on a fast workprint before rendering the master.
- Run a fast low-res workprint pass with Step 4 camera/HDRI critique before rendering master so staging fixes land cleanly.
<!-- AGENTRIG_VIDEO_SKILL_EVOLVED:END -->
