---
name: agentrig-video
description: Modular 100% local CPU/GPU video & movie sub-skill built on top of `agentrig`. Composes 2D explainers, composable motion scenes, beat-synced tutorials, Remotion (+ Official Agent Skills / Remocn), Manim, Rive state-machine animations, and animated multi-shot 3D shorts with Kokoro-82M / edge-tts voiceovers and Rhubarb ARKit lip-sync.
requires:
  - agentrig
---

# AgentRig Video (`agentrig-video`) — Modular Sub-Skill

`agentrig-video` is a dedicated, opt-in **video & movie production sub-skill** that composes on top of core **`agentrig`** without adding video bloat to core 3D authoring.

- **100% Local-First (CPU + Optional Local GPU):** Zero paid cloud video/3D APIs (`MESHY_API_KEY`, `TRIPO_API_KEY`, Runway, ElevenLabs are never required).
- **Composable Contract (`requires: [agentrig]`):** Every 3D asset referenced in a `3d_storyboard` must first pass core `agentrig` validation (`verify/scene_precheck.py` + `verify/image_metrics.py`).

## Supported Modes & Movie Engines

| Mode | Best For | Engine & Artifacts |
|---|---|---|
| `2d_explainer` | Editorial character shorts (paper grain, kinetic serif+sans, UI cards) | `verify/video/render_2d.py` + Playwright SVG / fallback |
| `2d_tutorial` | Beat-accurate music/piano tutorials (numbered keys, cue cards, animated finger) | `verify/video/render_2d.py` + FluidSynth / harmonic WAV |
| `2d_scene` | General composable motion scenes (bar charts, node flows, badges, custom SVG, lip-synced characters) | `verify/video/render_2d.py` (`elements[]` + spring physics) |
| `remotion` | React/TSX programmatic video compositions (`npx skills add remotion-dev/skills`, Remocn) | `verify/video/engines.py` -> `remotion_project/` |
| `manim` | Mathematical/technical animations, vector morphs, formulas, diagrams | `verify/video/engines.py` -> `manim_scene.py` |
| `rive` | Interactive `.riv` vector state-machine character rigs driven by viseme curves | `verify/video/engines.py` -> `rive_stage/rive_stage.html` |
| `3d_storyboard` | Multi-shot animated 3D shorts (camera keyframes, optical DOF rack-focus, HDRI, ARKit lip-sync) | `verify/video/director_3d.py` + `verify/web/render_video_3d.mjs` + `blender_render_3d.py` |

## CPU Audio, Voiceover & Lip-Sync Pipeline (`verify/video/audio_synth.py`)

1. **Voiceover TTS (`--tts-engine auto|kokoro|edge_tts|piper|espeak`):**
   - **Kokoro-82M** (`kokoro` Python package): local 82M CPU neural TTS (near-studio narration, e.g. `voice: af_heart`).
   - **`edge-tts`** (`edge-tts` CLI): fast free neural TTS with native `.vtt` subtitle alignment (e.g. `voice: en-US-AndrewNeural`).
   - **Piper / `espeak-ng` / pure-Python cadence fallback**: keeps headless CI 100% hermetic.
2. **Lip-Sync Visemes (`lipsync.json`):**
   - Runs **Rhubarb Lip Sync** (`rhubarb`) on CPU when installed, or deterministic PCM RMS-envelope + phoneme fallback, mapping Preston-Blair visemes (`A..H, X`) to **ARKit blendshapes** (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthClose`, `mouthSmileLeft/Right`) for 2D characters, Rive rigs, Remotion compositions, and 3D avatars.
3. **Music & Soundtracks:** Uses **FluidSynth** + `.sf2` SoundFont when present, falling back to warm pure-Python harmonic piano/chime synthesis.

## 5-Step Verified Production Loop (Never Render Blind)

1. **Author & Validate Storyboard (`verify/video/storyboard.py`):** Define `mode`, `aspect` (`9:16`, `16:9`, `1:1`), `fps`, `duration_s`, `shots` (with `elements` or `camera`/`camera_end`/`dof_focus_m`/`f_stop`), `notes`, or `assets`.
2. **Audio + Lip-Sync + Captions:** Generate `audio.wav`, `lipsync.json`, and `captions.srt` before rendering any frames so mouth shapes and note hits stay locked to timestamps.
3. **Diagnostic Stills Pass (`--diagnostic-only`):** Render 6 evenly spaced beat stills and stitch `contact_sheet.png`. Inspect typography margins, contrast, camera framing, and GLB health (`scene_precheck.py`) BEFORE spending time on full frame rendering.
4. **Engine Bridge / Full Render (`verify/video/run_video.py`):**
   - 2D/Scene: Playwright SVG frames -> `ffmpeg` H.264 + AAC 192k MP4.
   - Remotion: `npx skills add remotion-dev/skills` + `npm run render` inside `remotion_project/`.
   - Manim: `manim -qh manim_scene.py AgentRigManimScene`.
   - Rive: drive `rive_stage.html` inputs (`isTalking`, `jawOpen`, `beatIndex`) via `lipsync.json`.
   - 3D: `verify/web/render_video_3d.mjs` (Three.js + Playwright) OR `blender --background --python blender_render_3d.py` (EEVEE/Cycles with physical `dof.use_dof`).
5. **Regression Verification:** Verify `contact_sheet.png` via core `agentrig`'s `verify/image_metrics.py` (`SSIM`, `PSNR`, `Lab ΔE`) and `verify/video/test_video_skill.py`.

## Quick Commands

```bash
# 1. Composable 2D motion scene diagnostic pass on CPU
python3 verify/video/run_video.py --demo 2d_scene --diagnostic-only --outdir out/video_scene

# 2. Remotion (+ Official Agent Skills / Remocn), Manim, or Rive scaffold + preview
python3 verify/video/run_video.py --demo remotion --diagnostic-only --outdir out/video_remotion
python3 verify/video/run_video.py --demo manim --diagnostic-only --outdir out/video_manim
python3 verify/video/run_video.py --demo rive --diagnostic-only --outdir out/video_rive

# 3. Animated multi-shot 3D storyboard (uses core agentrig GLB pre-check + Three.js/Blender)
python3 verify/video/run_video.py --demo 3d_storyboard --tts-engine kokoro --diagnostic-only --outdir out/video_3d

# 4. Run full sub-skill self-tests & Open Agent Skills evals
python3 verify/video/test_video_skill.py
python3 verify/improve/skill_eval.py eval --skill docs/agentrig-video/SKILL.md --evals docs/agentrig-video/evals/evals.json
```
