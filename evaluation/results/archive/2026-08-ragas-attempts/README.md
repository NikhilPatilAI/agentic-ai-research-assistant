# Archived RAGAS attempts (August 2026)

These runs are kept for history. None of them is a result to quote.
The only completed run is the canonical one in [`../../opencode_zen/`](../../opencode_zen/README.md).

Archived on 2026-12-01 by moving files with `git mv` (history preserved). Nothing was deleted.

## Notes for readers

* **Same model as generator and judge.** Every run below used one model for both roles, except
  the two `allam-2-7b` runs, which judged `gpt-oss-20b` and both failed on rate limits.
* **Field name.** Older files contain a field called `valid_for_resume_claim`. It is the harness's
  strict reporting gate (at least 20 completed cases, tests passing, no fallbacks). The code now
  names it `valid_for_reporting`; archived files keep the old name unchanged.
* **Path redaction.** On 2026-12-01 absolute local paths in recorded commands were replaced with
  repo-relative paths. No other field changed. See [`redaction_log.json`](../redaction_log.json).

## Index

| Run (relative path) | Started (UTC) | Mode | Cases done | Generator | Judge | Why archived | First invalid reason |
|---|---|---|---:|---|---|---|---|
| `opencode_hybrid_shard_03_07/e2e_rag_hybrid_20260824T083313Z_summary.json` | 2026-08-24T08:33:13 | hybrid | 1/2 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | hybrid (web on) attempt; never reached 20 cases | 1 case(s) failed or were invalid |
| `opencode_hybrid_shard_13_16/e2e_rag_hybrid_20260824T083356Z_summary.json` | 2026-08-24T08:33:56 | hybrid | 0/1 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | hybrid (web on) attempt; never reached 20 cases | 1 case(s) failed or were invalid |
| `opencode_hybrid_shard_17_20/e2e_rag_hybrid_20260824T083425Z_summary.json` | 2026-08-24T08:34:25 | hybrid | 0/1 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | hybrid (web on) attempt; never reached 20 cases | 1 case(s) failed or were invalid |
| `opencode_smoke/e2e_rag_local_20260823T165853Z_summary.json` | 2026-08-23T16:58:53 | local | 0/1 | deepseek/deepseek-v4-pro-free | deepseek/deepseek-v4-pro-free | smoke test | 1 case(s) failed or were invalid |
| `opencode_smoke/e2e_rag_local_20260823T170130Z_summary.json` | 2026-08-23T17:01:29 | local | 0/1 | deepseek/deepseek-v4-pro-free | deepseek/deepseek-v4-pro-free | smoke test | 1 case(s) failed or were invalid |
| `opencode_smoke/e2e_rag_local_20260823T170338Z_summary.json` | 2026-08-23T17:03:37 | local | 0/1 | deepseek/deepseek-v4-pro-free | deepseek/deepseek-v4-pro-free | smoke test | 1 case(s) failed or were invalid |
| `opencode_zen_hybrid/e2e_rag_hybrid_20260824T080534Z_summary.json` | 2026-08-24T08:05:33 | hybrid | 2/2 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | hybrid (web on) attempt; never reached 20 cases | only 2 defensible cases completed; 20 required |
| `opencode_zen_partial/e2e_rag_local_20260824T062138Z_summary.json` | 2026-08-24T06:21:38 | local | 2/3 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | partial attempt; superseded by the canonical run | 1 case(s) failed or were invalid |
| `opencode_zen_partial/e2e_rag_local_20260824T065438Z_summary.json` | 2026-08-24T06:54:38 | local | 2/2 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | partial attempt; superseded by the canonical run | only 2 defensible cases completed; 20 required |
| `opencode_zen_smoke/e2e_rag_local_20260824T053026Z_summary.json` | 2026-08-24T05:30:26 | local | 1/1 | opencode/nemotron-3.5-lightning-free | opencode/nemotron-3.5-lightning-free | smoke test | only 1 defensible cases completed; 20 required |
| `openrouter_smoke/e2e_rag_local_20260823T164127Z_summary.json` | 2026-08-23T16:41:27 | local | 0/1 | nvidia/nemotron-3.5-lightning:free | nvidia/nemotron-3.5-lightning:free | smoke test | 1 case(s) failed or were invalid |
| `openrouter_smoke/e2e_rag_local_20260823T164209Z_summary.json` | 2026-08-23T16:42:09 | local | 0/1 | nvidia/nemotron-3.5-lightning:free | nvidia/nemotron-3.5-lightning:free | smoke test | 1 case(s) failed or were invalid |
| `openrouter_smoke/e2e_rag_local_20260823T164618Z_summary.json` | 2026-08-23T16:46:17 | local | 0/1 | nvidia/nemotron-3.5-lightning:free | nvidia/nemotron-3.5-lightning:free | smoke test | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T154313Z_summary.json` | 2026-08-23T15:43:13 | local | 0/1 | qwen/qwen3.6-27b | qwen/qwen3.6-27b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T154505Z_summary.json` | 2026-08-23T15:45:05 | local | 0/1 | qwen/qwen3.6-27b | qwen/qwen3.6-27b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T154608Z_summary.json` | 2026-08-23T15:46:08 | local | 0/1 | openai/gpt-oss-20b | openai/gpt-oss-20b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T154911Z_summary.json` | 2026-08-23T15:49:11 | local | 0/1 | openai/gpt-oss-20b | openai/gpt-oss-20b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T155355Z_summary.json` | 2026-08-23T15:53:55 | local | 0/1 | openai/gpt-oss-20b | openai/gpt-oss-20b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T160704Z_summary.json` | 2026-08-23T16:07:04 | local | 0/1 | openai/gpt-oss-20b | allam-2-7b | failed (no case completed) | 1 case(s) failed or were invalid |
| `root/e2e_rag_local_20260823T160913Z_summary.json` | 2026-08-23T16:09:13 | local | 0/1 | openai/gpt-oss-20b | allam-2-7b | failed (no case completed) | 1 case(s) failed or were invalid |

Other archived files: `root/e2e_rag_checkpoint_local.jsonl` (checkpoint of the root runs) and
`root/e2e_rag_latest_as_of_20260823T160913Z.json` (the old latest pointer, which named a failed run).
`opencode_hybrid_shard_08_12/` holds only a checkpoint file; that shard never wrote a summary.
