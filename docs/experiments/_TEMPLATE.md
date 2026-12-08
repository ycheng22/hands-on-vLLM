# <ID> — <short title>

> **Post** <1–5> · **Tier** <core/extension/optional> · **Date** <YYYY-MM-DD> · **run_ids** `<run_id>`, …

## Question
<One sentence. What did we want to know?>

## Setup
| | |
|---|---|
| Hardware | <2060_super / kaggle_t4 / kaggle_2xt4> |
| Model / precision | <Qwen/Qwen3-1.7B · fp16> |
| Key flags | `<--flag value>` |
| Workload / load | <W1 · concurrent 1–16> |
| Versions | vLLM <x.y.z> · torch <x.y> · model rev `<hash>` |

## Result
**Headline:** <one number that answers the question, with run_id>

![<chart title>](../charts/<ID>_<name>.png)

| Variant | <metric> | <metric> | run_id |
|---|---|---|---|
| | | | |

## How it works
```mermaid
flowchart LR
    A[<mechanism step>] --> B[<step>]
```

## What it means
- <≤3 bullets. The lesson, not a restatement of the table.>

## Surprises
- <OOMs, wrong guesses, flags that behaved differently than the docs said. "None" is fine.>

## Story hook
<1–2 sentences for the blog: how this opens or pays off in the post.>
**Next question:** <what this leaves open → which experiment answers it>
