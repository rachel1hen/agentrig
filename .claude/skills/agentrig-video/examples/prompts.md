# Example Film Prompts

> Adapted from [`JamesDimachkie/make-the-film`](https://github.com/JamesDimachkie/make-the-film) (Apache-2.0) and tailored for `agentrig-video` (`3d_storyboard`, `custom_code`, `2d_scene`, `2d_explainer`, `remotion`, `manim`).

Short, open briefs of one or two sentences work best. Name the subject, causal turn, or energy, and let the 5-step loop settle the staging and look.

## 3D Character & Miniature World (`3d_storyboard`)

> A golden sovereign knight stands guard in a warm sunset citadel, draws his sword for a crisp forward slash, and salutes as embers drift across the forge.

> A scaled wyvern dragon unfurls its wings atop a twilight spire, unleashes a sweeping roar, and settles into a coiled crouch.

## Procedural Custom-Code Film (`custom_code`)

> Make a fast-paced 10-second kinetic miniature world with an instant frame-one hook, physical cause-and-effect motion, and a crisp twist payoff.

> Make a 10-second hyper-satisfying seamless loop where a luminous pendulum strikes a ring of crystal chimes, sending ripples that resolve back into frame one.

## Launch Announcement & Motion Showreel (`2d_scene` / `custom_code` / `remotion`)

> Make a 15-second launch film announcing a local-first 3D rigging forge, starting immediately in motion and building to a single unmistakable reveal.

> Make a 12-second motion design piece where every beat turns into the next through a physical transformation rather than a hard cut.

## Operational Notes (Optional)

Append below a `---` divider when directing manually or via `AgentRig Movie`:

- **Custom renderer (`mode: custom_code`):** Build the film with self-contained Python/NumPy/Pillow code and synced stereo audio piped into `ffmpeg`.
- **Two-stage workprint (`workprint: true`):** Render a fast low-resolution workprint with synced sound first, critique break points (`first frame`, `last frame`, `shot joins`, `fastest motion`), and refine before rendering the master.
