# NVIDIA NIM Free-Tier Configuration & Troubleshooting

AgentRig uses OpenAI-compatible NVIDIA NIM endpoints (`https://integrate.api.nvidia.com/v1`)
via `curl` file payloads (`verify/judge_vision.py`, `verify/improve/providers.py`).

## Roles & Provider Chain (`verify/improve/providers.yml`)

1. **Vision Judge (`judge` chain):**
   - **Primary:** `nvidia/nemotron-3.5-super-vl-120b-a12b` (`NVIDIA_API_KEY`, `chat_template_kwargs: {thinking: false}`).
   - **Auto NIM Vision Fallback (`model: auto_nvidia`):** Queries `/v1/models`, selects vision candidates matching `[vl, vision, cosmos-reason, pixtral, neva]`, and canary-probes up to 4 models if the primary returns 404 or exhausts 503 retries.
   - **Offline Fallback:** Runner-built `llama.cpp` + `Qwen2-VL-2B` (`127.0.0.1:8080`), then local Ollama (`ollama_vision`).
   - All judges must pass the manifest `judge_canary` first; otherwise status stays `INCONCLUSIVE`.
2. **Text Rewriter & Castle Author (`text`):**
   - Queries `/v1/models` (`discover: true`), ranks `prefer` -> `patterns` (`[step, minimax, glm, kimi, nemotron, qwen, llama, mistral]`), excludes non-generative/vision IDs (`NOT_TEXT`), health-probes up to 8 candidates (stopping after 3 healthy), and rotates across rounds.
   - Defaults to **`max_tokens=4096`** so detailed scripts are not cut off mid-output.
   - Retries 503/429 queue capacity errors (`20s`, `40s`) in-process without wasting model rotation.
   - Does **not** leak `judge[0]`'s `chat_template_kwargs` to non-Nemotron models unless explicitly set on the text role.
3. **Decider (`decider`):**
   - Triages rounds into `changes` notes (`max_tokens=1600`) fed directly into the next round's rewrites, and writes the summary paragraph (`max_tokens=900`). Ranking always follows numeric quality score.

## Probing Provisioned Models for Your Key

NIM `/v1/models` lists catalog IDs your key may not provision (404) or that are currently queued (503). Inspect your key in CI or with:

```bash
python verify/improve/which_models.py --providers verify/improve/providers.yml --role text
python verify/improve/which_models.py --providers verify/improve/providers.yml --role decider
python verify/improve/which_models.py --providers verify/improve/providers.yml --role judge
```
