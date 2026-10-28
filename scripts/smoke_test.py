"""Automated smoke test client for vLLM serving.

Sends N chat completion requests to a running vLLM OpenAI-compatible server,
tracks success/failure rates, measures end-to-end latency, and outputs a summary.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROMPT_POOL = [
    "What is the capital of France?",
    "Summarize the principle of conservation of energy in one sentence.",
    "Name three prominent attractions in Tokyo.",
    "Calculate: what is 17 times 24?",
    "Explain what an API is in simple words.",
    "List five common programming languages.",
    "What is the primary function of the hippocampus?",
    "Translate 'Hello, how are you?' into Spanish.",
    "Write a haiku about autumn leaves.",
    "What causes ocean tides?",
]


def send_chat_request(
    url: str,
    model: str,
    prompt: str,
    timeout_s: float = 30.0,
    api_key: str = "none",
) -> tuple[bool, float, str]:
    """Send a single chat completion request using standard urllib.

    Returns:
        (success: bool, latency_s: float, error_or_content: str)
    """
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 64,
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    req = urllib.request.Request(endpoint, data=data_bytes, headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            elapsed = time.perf_counter() - start
            body = resp.read().decode("utf-8")
            data = json.loads(body)
            choices = data.get("choices", [])
            if choices and "message" in choices[0]:
                content = choices[0]["message"].get("content", "")
                return True, elapsed, content
            return False, elapsed, f"No choices in response: {body[:200]}"
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - start
        err_msg = exc.read().decode("utf-8", errors="replace")
        return False, elapsed, f"HTTPError {exc.code}: {err_msg[:200]}"
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return False, elapsed, str(exc)


def run_smoke_test(
    url: str,
    model: str,
    num_requests: int = 100,
    seed: int = 42,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run smoke test suite across N sequential requests."""
    rng = random.Random(seed)
    latencies: list[float] = []
    success_count = 0
    failure_count = 0
    failures: list[dict[str, Any]] = []

    print(f"Starting smoke test against {url} with model '{model}' ({num_requests} requests)...")

    for i in range(num_requests):
        prompt = rng.choice(PROMPT_POOL)
        success, latency, result = send_chat_request(url, model, prompt, timeout_s=timeout_s)

        if success:
            success_count += 1
            latencies.append(latency)
            if (i + 1) % 10 == 0 or (i + 1) == num_requests:
                print(f"  [{i + 1}/{num_requests}] OK (last latency: {latency * 1000:.1f}ms)")
        else:
            failure_count += 1
            failures.append({"request_index": i, "prompt": prompt, "error": result})
            print(f"  [{i + 1}/{num_requests}] FAILED: {result}")

    latencies_sorted = sorted(latencies)
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = latencies_sorted[int(len(latencies_sorted) * 0.95)] if latencies_sorted else 0.0
    min_lat = latencies_sorted[0] if latencies_sorted else 0.0
    max_lat = latencies_sorted[-1] if latencies_sorted else 0.0

    summary = {
        "url": url,
        "model": model,
        "num_requests": num_requests,
        "seed": seed,
        "successful_requests": success_count,
        "failed_requests": failure_count,
        "error_rate_pct": round((failure_count / num_requests) * 100, 2) if num_requests else 0.0,
        "all_passed": failure_count == 0,
        "latency_stats_ms": {
            "avg": round(avg_lat * 1000, 1),
            "p95": round(p95_lat * 1000, 1),
            "min": round(min_lat * 1000, 1),
            "max": round(max_lat * 1000, 1),
        },
        "failures": failures,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="TurboServe-8G Smoke Test Runner")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM server URL")
    parser.add_argument("--model", type=str, required=True, help="Model name served by vLLM")
    parser.add_argument("--num-requests", type=int, default=100, help="Number of requests to send")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for prompts")
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="Per-request timeout in seconds"
    )
    parser.add_argument("--out", type=str, default=None, help="Output path to save summary JSON")
    args = parser.parse_args()

    summary = run_smoke_test(
        url=args.url,
        model=args.model,
        num_requests=args.num_requests,
        seed=args.seed,
        timeout_s=args.timeout,
    )

    output_json = json.dumps(summary, indent=2)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json, encoding="utf-8")
        print(f"\nSmoke test summary saved to: {out_path}")
    else:
        print("\nSmoke Test Summary:")
        print(output_json)

    if not summary["all_passed"]:
        print(
            f"\nERROR: Smoke test failed with {summary['failed_requests']} errors!", file=sys.stderr
        )
        sys.exit(1)
    else:
        print(
            f"\nSUCCESS: All {summary['successful_requests']}/{summary['num_requests']} requests passed cleanly!"
        )


if __name__ == "__main__":
    main()
