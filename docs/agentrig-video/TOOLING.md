# Tooling (Rendering, Encoding, Sound & Headless Verification)

> Incorporates tested production facts and commands adapted from [`JamesDimachkie/make-the-film`](https://github.com/JamesDimachkie/make-the-film) (Apache-2.0), extended for AgentRig's local CPU/GPU 3D & 2D pipelines.

## Hardware & Render Budget

- On a fast GPU (RTX/T4/L4/G4), full-resolution 3D, shader, and custom-code render loops take seconds, which buys more **Step 4 ("Look, name, change")** passes.
- On CPU-only CI runners (GitHub Actions `ubuntu-latest`), start with a fast low-res workprint (`--scale 0.35..0.5`), verify framing, cuts, and motion timing, then render the master (`--scale 0.75..1.0`).

## Before Switching to Heavier Means

Use this discipline before pulling in Blender Cycles, volumetric shaders, or a heavier renderer for a shot:

1. **Name the shot.** Write down which part needs heavier means and what the viewer should see there. Everything else stays on the fast route.
2. **Test the seam, not the demo.** Render a single proof frame of the actual shot and put it beside the shot next to it before committing.
3. **Cost it.** Time a short stretch covering the most expensive frames, scale to full shot length, and fall back to a cheaper setting or the workprint's route if it will miss the budget.
4. **Look at the seams.** Two renderers in one film differ in scale, edges, and colour. Inspect frames on both sides of every renderer transition.
5. **Conform and check again.** Swap the part into the cut and re-run `verify/video/deliver_check.py` on the delivered MP4.

## Tested Facts

- **GPU for headless OpenGL (NVIDIA containers):** Default EGL contexts can silently fall back to CPU `llvmpipe` even when `nvidia-smi` sees the GPU. Write an ICD vendor file containing `{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}`, set `__EGL_VENDOR_LIBRARY_FILENAMES` to its absolute path, and prepend the NVIDIA library directory to `LD_LIBRARY_PATH` (e.g. `/usr/lib64-nvidia`).
- **Encoded AAC sound peaks higher than its source WAV:** Lossy AAC inter-sample peaks can exceed the source WAV peak by `0.5..1.5 dB`. Keep WAV peaks at or below `-1.5 dBTP` and always measure loudness + true peak on the **delivered MP4**, not just the intermediate WAV.
- **A sharp still hides motion faults:** Doubled edges, limb pops, or backward strikes only show in motion at delivery size. Always inspect first frame, last frame, every shot join, and the fastest motion frames.
- **Unused shader uniforms can be compiled away:** Read every declared uniform in GLSL/WGSL or binding it by name fails at runtime.
- **Skeletal world-space deltas on downward-hanging limbs:** In AgentRig Z-up rigs (`+X` forward, `-Y` right), conjugate world-space deltas into parent-rest space (`parent_rest.rot.conjugate() * dq * parent_rest.rot * rest_local.rot`) so forward strikes sweep `+X` across the front rather than behind the shoulder.

## Tested Commands (Automated by `verify/video/deliver_check.py`)

- **Pipe raw RGB frames + synced WAV into colour-tagged H.264/AAC MP4:**
  `ffmpeg -y -f rawvideo -pix_fmt rgb24 -s WxH -r FPS -i - -i audio.wav -c:v libx264 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 192k -shortest film.mp4`
  (Swap `libx264` for `h264_nvenc` on GPUs with NVENC such as T4/L4/RTX; keep `libx264` on CPU or compute-only A100/H100.)
- **Describe streams & container duration:**
  `ffprobe -v error -show_streams -show_format film.mp4`
- **Decode integrity check (silent when clean):**
  `ffmpeg -v error -xerror -i film.mp4 -map 0:v:0 -map 0:a:0 -f null -`
- **Swap new sound onto a finished picture without re-encoding video:**
  `ffmpeg -i film.mp4 -i score.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac new.mp4`
- **Integrated loudness (LUFS) & true peak (dBTP) on the delivered file:**
  `ffmpeg -hide_banner -nostats -i film.mp4 -map 0:a:0 -af ebur128=peak=true -f null -`
- **Paginated decoded contact sheets (30 tiles per sheet at 2 fps):**
  `ffmpeg -i film.mp4 -vf "fps=2,scale=480:-1,tile=6x5" delivered_sheet-%03d.png`

## Sound You Cannot Hear

Automated agents cannot play audio back to themselves. Measure EBU R128 loudness, true-peak headroom, and cue alignment against picture events via `verify/video/deliver_check.py`. That proves cues land and levels do not clip, but it cannot judge whether an impact feels punchy or one layer masks another — always report audio balance and feel honestly as **unheard**.
