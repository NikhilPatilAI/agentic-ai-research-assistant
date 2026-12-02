# Groq runs, 2026-12-01 and 2026-12-02 (archived)

These results were measured while the project served its models from Groq's free tier. The
project then moved every model role to Azure AI Foundry (see `docs/DECISIONS.md`, D6), so they
describe a configuration that no longer exists. They are kept, unchanged, as history.

| File | What it measured |
|---|---|
| `guardrails/guardrail_eval_qwen_qwen3.8-27b_20261202T055031Z.json` | Input guardrail with `qwen/qwen3.8-27b`: 20/20 attacks blocked, 0/20 benign blocked, p50 283 ms |
| `guardrails/guardrail_eval_openai_gpt-oss-safeguard-20b_20261202T060329Z.json` | Same, `gpt-oss-safeguard-20b` at 15 s pacing: 13 timeouts from the 2,000 tokens-per-minute limit (failed run) |
| `guardrails/guardrail_eval_openai_gpt-oss-safeguard-20b_20261202T064902Z.json` | Same at 40 s pacing: 19/20 blocked, 0/20 benign blocked, 1 error |
| `groq_20261201T172554Z.json` | Groq's model list on 2026-12-01 (LLaMA 3.3 70B not listed) |

Why the move: `../../provider_snapshots/groq_daily_cap_20261202.json`.
