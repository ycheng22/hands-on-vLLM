# Experiment Notes

One note per experiment, written **right after the run**, while the details are fresh.
These notes are the raw material for the 5 blog posts in [../blog/outline.md](../blog/outline.md).

## Workflow

```mermaid
flowchart LR
    R[Run experiment] --> S[summary.json + run_id]
    S --> C[make report → chart]
    C --> N[Write docs/experiments/ID.md]
    N --> O[Update blog outline: hook + headline]
```

1. Run → results land in `bench/results/<hardware>/<date>/<run_id>/`.
2. `make report` → charts in `docs/charts/<ID>_*.png`.
3. Copy [_TEMPLATE.md](_TEMPLATE.md) to `<ID>.md` (e.g. `E2.2.md`) and fill it in.
4. Add the headline number and story hook to the matching post in the blog outline.

## Writing rules

- **Concise.** Short sentences. Tables over paragraphs. One page max.
- **Diagram first.** Every note has at least one Mermaid diagram that explains *the mechanism*, not just the result.
  Use **archify** only for the final blog, when an explorable diagram adds value.
- **Every number cites a `run_id`.** Copy numbers from `summary.json`; never type them from memory.
- **No result, no claim.** Missing data stays `TBD`.
- **Record surprises.** Failed runs, OOMs, and wrong guesses make the best blog paragraphs.
- **End with the next question.** Each note says what it leaves unanswered; that becomes the bridge to the next experiment.

## Index

| ID | Post | Note | Status |
|----|:----:|------|--------|
| B1 | 1 | [B1.md](B1.md) | ☐ |
| B2 | 1 | [B2.md](B2.md) | ☐ |
| M1 | 1 | [M1.md](M1.md) | ☐ |
| E2.1 | 2 | [E2.1.md](E2.1.md) | ☐ |
| E2.2 | 2 | [E2.2.md](E2.2.md) | ☐ |
| E2.3 | 2 | [E2.3.md](E2.3.md) | ☐ |
| E2.4 | 2 | [E2.4.md](E2.4.md) | ☐ |
| E2.5 | 2 | [E2.5.md](E2.5.md) | ☐ |
| E2.7 | 2 | [E2.7.md](E2.7.md) | ☐ |
| E2.8 | 2 | [E2.8.md](E2.8.md) | ☐ |
| E2.9 | 2 | [E2.9.md](E2.9.md) | ☐ |
| Q0 | 3 | [Q0.md](Q0.md) | ☐ |
| Q1 | 3 | [Q1.md](Q1.md) | ☐ |
| Q2 | 3 | [Q2.md](Q2.md) | ☐ |
| Q3 | 3 | [Q3.md](Q3.md) | ☐ |
| S1 | 3 | [S1.md](S1.md) | ☐ |
| L1 | 4 | [L1.md](L1.md) | ☐ |
| G1 | 4 | [G1.md](G1.md) | ☐ |
| C1 | 5 | [C1.md](C1.md) | ☐ |
| C3 | 5 | [C3.md](C3.md) | ☐ |
