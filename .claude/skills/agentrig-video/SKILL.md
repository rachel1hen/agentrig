---
name: agentrig-video
description: CPU-friendly 2D editorial explainer, synced tutorial/music reel, and 3D storyboard video production sub-skill built on top of AgentRig assets, diagnostic contact-sheet QA, and self-evolving skill evals.
requires:
  - agentrig
---

# AgentRig Video Sub-Skill (`agentrig-video`)

`agentrig-video` is a modular **sub-skill** layered on top of **`agentrig`** (which stays focused on 3D authoring, rigging, PBR/LOD, and engine verification). Invoke `agentrig-video` whenever the user wants animated **MP4/Reels/Shorts videos** without bloating the core 3D `agentrig` skill.

## Core Rule: Diagnostic Stills First, Full MP4 Second

Never render 240–900 full frames blind. Every video follows the same closed QA loop:

1. **Author a declarative storyboard (`storyboard.yml` / `.json`):** Declare aspect ratio (`9:16` vertical Reels/Shorts, `16:9` widescreen, or `1:1`), `fps` (default `30`), `duration_s`, `mode`, `shots[]`, `captions[]`, and `audio` (or `notes[]` for beat-synced tutorials).
2. **Validate & synthesize audio first (`verify/video/storyboard.py`, `verify/video/audio_synth.py`):** Verify schema, timestamps, beat sync, and generate `.srt` subtitles + procedural WAV audio (or local TTS when installed).
3. **Render diagnostic beat stills + `contact_sheet.png`:** Capture 6–8 keyframe beats before full video encoding and inspect them with AgentRig's visual/deterministic checks (`verify/image_metrics.py`, `verify/judge_vision.py`) to catch clipped text, awkward poses, off-screen props, or mistimed captions.
4. **Render full frames & mux MP4 (`verify/video/run_video.py`):** Only after the diagnostic contact sheet passes, render all frames on CPU (Playwright/SVG/Canvas for 2D or Three.js/Blender for 3D) and encode H.264/AAC MP4 via `ffmpeg`.

---

## Supported CPU-First Video Modes

### 1. `2d_explainer` — Editorial 2D Illustrated Explainer Reels
Best for storytelling shorts, product explainers, and creator-style vertical reels:
- Warm editorial paper/stipple grain texture + bold sans & italic serif kinetic typography.
- Articulated 2D skeletal character (linked torso, head, eyes, expression, 2-bone pointing/waving arm—never detached limbs).
- Animated UI callout cards (video player cards, progress bars, skip/CTA badges) with smooth cubic easing.
- Rendered at 100% CPU speed via `verify/video/render_2d.py` (Playwright HTML5/SVG + pure-Python fallback).

### 2. `2d_tutorial` — Beat-Synced Music, Piano & Step-by-Step Tutorials
Best for piano/instrument tutorials, math/code walkthroughs, and step-by-step visual cards:
- Exact timestamped note/step timeline (`notes[]`) driving top numbered cue cards, progress dots, highlighted keys/diagrams, and an animated 2D pointer/hand.
- Zero audio-visual drift: `verify/video/audio_synth.py` synthesizes harmonic piano/bell PCM WAV audio from the exact same note timeline.

### 3. `3d_storyboard` — 3D Avatar & AgentRig Asset Shorts
Best for 3D explainer shorts (e.g., two talking characters, product turnarounds, camera rack-focus shots):
- Reuses **AgentRig-verified `.glb` assets** (from `recipes/` / `docs/assets/models/`) or a local library of pre-built CC0/Mixamo/ARKit-blendshape base human avatars — never tries to sculpt photoreal humans from scratch on CPU.
- `verify/video/director_3d.py` validates every referenced `.glb` with `verify/scene_precheck.py`, builds multi-shot camera keyframes (wide, close-up, orbit, optical bokeh/rack-focus DOF), sets Poly Haven HDRI / studio lighting, attaches AgentRig animation clips/expressions, renders diagnostic stills + `contact_sheet.png`, and emits the final `ffmpeg` MP4 mux pipeline.

---

## Commands

```bash
# 1. Run built-in 2D editorial explainer demo (diagnostic contact sheet + audio + optional MP4)
python3 verify/video/run_video.py --demo 2d_explainer --outdir out/video_explainer --diagnostic-only

# 2. Run built-in beat-synced 2D piano tutorial demo ("Carol of the Bells" motif + synced WAV)
python3 verify/video/run_video.py --demo 2d_tutorial --outdir out/video_piano --diagnostic-only

# 3. Run built-in 3D storyboard demo using an AgentRig-verified GLB
python3 verify/video/run_video.py --demo 3d_storyboard --outdir out/video_3d --diagnostic-only

# 4. Run full frame render + ffmpeg MP4 mux from a custom storyboard
python3 verify/video/run_video.py --storyboard my_reel.yml --outdir out/my_reel

# 5. Evaluate and /hillclimb this sub-skill using Open Agent Skills evals
python3 verify/improve/skill_eval.py eval \
  --skill docs/agentrig-video/SKILL.md \
  --evals docs/agentrig-video/evals/evals.json
```

---

## Self-Evolution & Quality Guardrails

- **Dedicated eval suite:** `docs/agentrig-video/evals/evals.json` (mirrored to `.claude/skills/agentrig-video/evals/evals.json`) tracks pass rate, score, and token budget independently from core `agentrig` via `verify/improve/skill_eval.py`.
- **100% local & CPU-first:** No paid hosted video or 3D APIs (`MESHY_API_KEY`, `TRIPO_API_KEY`, or remote video SaaS keys are never required).
- **Composable with `agentrig`:** Whenever a `3d_storyboard` needs a new 3D prop or character rig, delegate 3D authoring & verification to the core `agentrig` skill first, verify the `.glb` passes `scene_precheck.py` + `glb_validate.py`, and then direct it inside `agentrig-video`.
