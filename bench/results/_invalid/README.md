Runs kept for the record but excluded from analysis.

- 2026-12-08 E2.3-*: W5 long prompts were ~5.4k tokens (chars-per-token assumed 4, travel text is ~2.2), over max-model-len 4096, so ~35% of requests got HTTP 400. Fixed in bench/workloads.py and re-run.
