# Security

## Reporting a vulnerability

Please open a private security advisory on GitHub (Security tab, "Report a vulnerability")
instead of a public issue. Do not include API keys or other secrets in reports.

## Dependency policy

Dependencies are split by where they run:

| File | Used by | Audit rule in CI |
|---|---|---|
| `requirements.txt` | the serving app (API, agent graph, retrieval, cache, guardrails) | `pip-audit` must report zero known vulnerabilities |
| `requirements-dev.txt` | tests and linting (adds pytest, ruff, pip-audit) | audited together with the serving set; must be clean |
| `requirements-eval.txt` | offline evaluation and benchmarks (RAGAS, MLflow, Chroma, plotting) | must be clean except the accepted risks below |

The serving Docker image installs only `requirements.txt`.

CPU builds of PyTorch carry a `+cpu` version tag that pip-audit cannot look up, so CI also
audits `torch` by its public version number.

## Accepted risks (evaluation environment only)

Each entry has no fixed release at the time of writing. CI ignores exactly these IDs and fails
on anything new. Review this list whenever `requirements-eval.txt` changes.

| Package | Advisory | What it affects | Why it is accepted here |
|---|---|---|---|
| chromadb 1.5.9 | PYSEC-2026-311 (CVE-2026-45829) | Chroma's HTTP server: unauthenticated code injection through the collections endpoint | This project never runs a Chroma server. Chroma is used only as an embedded, in-process `PersistentClient` in benchmarks and as an optional local backend. Production serving uses FAISS. |
| chromadb 1.5.9 | PYSEC-2026-3814 (CVE-2026-45833) | Chroma's HTTP server: authenticated code injection through collection update | Same as above: no Chroma server is exposed. |
| chromadb 1.5.9 | PYSEC-2026-3815 (CVE-2026-45831) | Chroma's server RBAC provider ignores tenant scope | No Chroma server, no multi-tenant setup, no RBAC provider in use. |
| chromadb 1.5.9 | PYSEC-2026-3813 (CVE-2026-45830) | Chroma's server: missing tenant authorization checks | No Chroma server, no multi-tenant setup. |
| diskcache 5.6.3 (pulled in by ragas) | PYSEC-2026-2447 (CVE-2025-69872) | Pickle deserialization if an attacker can write to the cache directory | Evaluation runs offline on a developer machine or a CI runner. An attacker who can write to that directory already controls the machine. |

Recorded 2026-12-01 with pip-audit 2.10.1.

## Secrets

API keys are read from the environment only. They are never logged, written to result files,
or committed. `.env` is gitignored; `.env.example` contains placeholders only.
