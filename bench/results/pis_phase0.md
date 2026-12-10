# PIS RFC, Phase 0: does one fixed PIS setting beat smoothing alone?

**Verdict: FAIL. 0 of 24 settings pass; the best reaches 7 of 11 rigs, and 9 are needed.** Raw data is in [`pis_phase0.json`](pis_phase0.json). To reproduce (single-threaded, about 8.5 min on Apple Silicon):

```
cargo run --release -p bonedry-bind --example pis_phase0
```

**Criterion (fixed before the run):** a single PIS setting must, on at least 80% of rigs, do both of the following:
- clear the gate: global and high-motion amplitude ratios in `[0.95, 1.05]`, and fragility, ARAP and area distortion all drop;
- beat the gated smoothing-only baseline's fragility reduction by at least 5 points.

**Rigs (11):** these cover every skinned 3D rig BoneDry builds.
- Biped at the examples' binding settings (resolution 24/28/32/36, stiffness 0.55), plus the GVB defaults and a crisp variant (stiffness 0.9).
- Oak tree at the example's setting, the defaults, and stiffness 0.9.
- 2-bone twist arm at stiffness 0.35 and 0.95.

**Settings grid (24):** iterations {100, 500} × learning rate {0.01, 0.05} × smoothness weight {0, 0.5, 2} × attachment weight {0, 0.05}. All use 16 pose pairs at ±0.5 rad, Adam, gradient clipping, and checkpoint selection on validation pairs, as in the reference `PISRefiner`. The paper's defaults are `it500 lr0.05 sm2 at0`.

| PIS setting | gate pass | beats smoothing by >=5 pts | both | mean PIS frag red | mean (PIS - smoothing) | min global ratio |
|---|---|---|---|---|---|---|
| it100 lr0.01 sm0 at0 | 0/11 | 0/11 | 0/11 | -62.3% | -89.5 | 0.921 |
| it100 lr0.01 sm0 at0.05 | 0/11 | 0/11 | 0/11 | -3.1% | -30.4 | 0.993 |
| it100 lr0.01 sm0.5 at0 | 9/11 | 0/11 | 0/11 | 15.0% | -12.2 | 0.871 |
| it100 lr0.01 sm0.5 at0.05 | 9/11 | 0/11 | 0/11 | 18.0% | -9.3 | 0.902 |
| it100 lr0.01 sm2 at0 | 9/11 | 0/11 | 0/11 | 15.5% | -11.8 | 0.869 |
| it100 lr0.01 sm2 at0.05 | 9/11 | 0/11 | 0/11 | 16.6% | -10.7 | 0.878 |
| it100 lr0.05 sm0 at0 | 0/11 | 0/11 | 0/11 | -557.9% | -585.2 | 0.246 |
| it100 lr0.05 sm0 at0.05 | 0/11 | 0/11 | 0/11 | -5.0% | -32.2 | 0.990 |
| it100 lr0.05 sm0.5 at0 | 7/11 | 7/11 | 4/11 | 37.5% | +10.3 | 0.592 |
| it100 lr0.05 sm0.5 at0.05 | 9/11 | 0/11 | 0/11 | 25.0% | -2.3 | 0.869 |
| it100 lr0.05 sm2 at0 | 9/11 | 6/11 | 4/11 | 42.3% | +15.1 | 0.485 |
| it100 lr0.05 sm2 at0.05 | 9/11 | 5/11 | 3/11 | 34.9% | +7.7 | 0.699 |
| it500 lr0.01 sm0 at0 | 0/11 | 0/11 | 0/11 | -386.6% | -413.8 | 0.150 |
| it500 lr0.01 sm0 at0.05 | 0/11 | 0/11 | 0/11 | -3.8% | -31.1 | 0.991 |
| it500 lr0.01 sm0.5 at0 | 4/11 | 9/11 | 3/11 | 46.3% | +19.1 | 0.470 |
| it500 lr0.01 sm0.5 at0.05 | 9/11 | 0/11 | 0/11 | 26.3% | -1.0 | 0.875 |
| it500 lr0.01 sm2 at0 | 7/11 | 8/11 | 5/11 | 45.2% | +17.9 | 0.509 |
| it500 lr0.01 sm2 at0.05 | 8/11 | 7/11 | 5/11 | 36.2% | +9.0 | 0.761 |
| it500 lr0.05 sm0 at0 | 0/11 | 1/11 | 0/11 | -247.2% | -274.5 | 0.033 |
| it500 lr0.05 sm0 at0.05 | 0/11 | 0/11 | 0/11 | -0.7% | -27.9 | 0.988 |
| it500 lr0.05 sm0.5 at0 | 0/11 | 11/11 | 0/11 | 61.0% | +33.8 | 0.365 |
| it500 lr0.05 sm0.5 at0.05 | 9/11 | 2/11 | 2/11 | 27.2% | +0.0 | 0.875 |
| it500 lr0.05 sm2 at0 | 0/11 | 10/11 | 0/11 | 54.0% | +26.8 | 0.426 |
| it500 lr0.05 sm2 at0.05 | 8/11 | 9/11 | 7/11 | 37.2% | +10.0 | 0.763 |

Phase 0: FAIL: no fixed PIS setting clears the gate and beats smoothing by >= 5 points on >= 80% of rigs (0 of 24 settings pass)

## What the sweep shows

- **At the paper's defaults, PIS beats smoothing on fragility on every rig, but motion collapses on every rig.**
  - The PIS fragility reduction minus smoothing's is +26.8 points on average.
  - No rig passes the motion gate. Global amplitude ratios range from 0.81 to 0.96 on bipeds and trees, and fall to 0.59 and 0.43 on the twist arms.
  - Weight drains onto the fixed root, as the RFC reported. Its twist-arm motion ratio of 0.59 is reproduced exactly at stiffness 0.35.
- **The best setting, `it500 lr0.05 sm2 at0.05`, adds an attachment term that is not in the paper's defaults.**
  - It passes all 7 bipeds and trees it can, with motion between 0.96 and 0.98 and +6 to +9 points over smoothing.
  - It fails both twist arms, where motion still drains (0.78 and 0.76).
  - It misses the 5-point margin on the two finest-detail bipeds, by +3.4 and +4.7 points.
- **Without the smoothness term (`sm0`), PIS alone makes the exported weights worse.** Mean fragility rises by 62–558%, so the smoothness term does most of the useful work.
- **Smoothing alone already captures most of the gain.** On the bipeds at the examples' settings it cuts fragility by 44–64% while keeping motion at 0.997 or better. It declines on the twist arms, where no candidate lowers fragility, ARAP and area together.

## Caveats

- **The port has not been compared against the reference Python code.** That code needs PyTorch, which isn't installed here. The port's closed-form gradient matches finite differences to better than 1e-5 relative, and its loss, midpoint, softmax parameterization, Adam settings, clipping and checkpoint rule follow `pis_rebuttal_core.py`.
- **Poses use a SplitMix64 stream instead of torch's RNG.** The distribution is the same, but no individual draw matches the reference's runs.
- **The midpoint is computed differently.** The port uses the per-joint quaternion slerp(0.5) instead of 6 Newton steps of polar projection. Both give the geodesic midpoint for relative angles below π (the paper's Eq. 2).
- **Weights are pruned to the top 4 influences before scoring, because that is what ships in glTF.** The paper scores dense weights.

## Recommendation

Under the RFC's own rule, PIS should not become a default or recommended path, and the RFC is closed. The smoothing-only `refine_skin(gate=true)` that already shipped (#13) is the fallback.

`method="pis"` stays available as an opt-in experimental method. It is gated against the smoothing baseline, so it changes weights only when it wins. It is not mentioned in the spec.
