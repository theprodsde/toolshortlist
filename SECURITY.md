# Security policy

## Supported versions

toolshortlist is pre-1.0 (0.1.0, not yet on PyPI). Security fixes
land on `main`; there are no maintained release branches yet.

| Version | Supported |
|---|---|
| main | ✅ |
| < 0.1.0 | ❌ |

## Reporting a vulnerability

Please do not open a public issue for a security problem.
Report privately via GitHub Security Advisories
("Report a vulnerability" under the Security tab) or email
theprodsde@gmail.com. Include reproduction steps and impact.
We aim to acknowledge within a few days; this is a small
open-source project with a single maintainer, so no SLA is
promised.

## Scope notes

The core library is stdlib-only, makes no network calls, and
runs no LLM. Optional extras (embedding models, benchmark
dataset downloads) are opt-in; dataset downloads are
hash-pinned where the benchmark docs say so.
