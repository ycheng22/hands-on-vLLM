"""Benchmark runner: registry experiment -> one run folder per load level.

Per level: warm-up (discarded) -> /metrics before -> GPU logger + gauge poller ->
GuideLLM -> /metrics after -> per-request SLOs -> manifest/summary/requests.

    python -m bench.run --exp B2 --smoke                 # server already running
    python -m bench.run --exp E2.1 --launch --levels conc4,conc8,conc16
    python -m bench.run --exp E2.8 --mode offline --launch   # LLM class, no server
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from app.serve import build_vllm_cli_args, load_serve_config
from bench import config as C
from bench.gpu_logger import GPULogger, vram_used_mib
from bench.guidellm_runner import build_scenario, parse_report, run_guidellm
from bench.metrics_snapshot import MetricsPoller, diff_counters, fetch_metrics
from bench.results_writer import (
    build_manifest,
    make_run_id,
    run_dir_for,
    write_json,
    write_requests,
)
from bench.server import VLLMServer, hf_env, is_ready, served_models
from bench.slo_evaluator import compute_summary
from bench.workloads import W2_MAX_TOKENS, build_travel_file, guidellm_data, score_travel
from configs.registry import Experiment, load_registry
from scripts.parse_startup_log import parse_vllm_startup_log


def pick_workload(exp: Experiment, override: str | None) -> C.Workload:
    ids = [override] if override else [w.strip() for w in exp.workload.split(",")]
    for wid in ids:
        if wid in C.WORKLOADS:
            return C.WORKLOADS[wid]
    raise SystemExit(f"{exp.id}: no supported workload in {ids}; pass --workload W1..W5")


def pick_levels(exp: Experiment, override: str | None, smoke: bool) -> list[C.LoadLevel]:
    if override:
        levels = [C.parse_level(x) for x in override.split(",") if x.strip()]
    else:
        levels = C.levels_from_profile(exp.load_profile)
    if not levels:
        raise SystemExit(f"{exp.id}: load profile '{exp.load_profile}' needs --levels")
    return levels[:1] if smoke and not override else levels


def warm_up(base_url: str, model: str, n: int = C.WARMUP_REQUESTS, conc: int = 4) -> None:
    """Short generic requests, distinct from measured prompts so they do not prime APC."""

    def one(i: int) -> None:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": f"Warm-up {i}: count from 1 to 20."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=120).read()
        except Exception:
            pass

    with ThreadPoolExecutor(conc) as pool:
        list(pool.map(one, range(n)))


def is_naive(cfg: dict[str, Any]) -> bool:
    return cfg.get("engine") == "transformers"


def config_info(path: str) -> dict[str, Any]:
    cfg = load_serve_config(path)
    raw = Path(path).read_bytes()
    return {
        "config_path": path,
        "config_hash": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "serve_flags": cfg,
        "engine": cfg.get("engine", "vllm"),
        "vllm_cli": None if is_naive(cfg) else " ".join(build_vllm_cli_args(cfg)),
    }


def server_cmd(cfg: dict[str, Any]) -> list[str] | None:
    """Launch command override for non-vLLM engines (B1 naive Transformers server)."""
    if not is_naive(cfg):
        return None
    return [
        sys.executable,
        "-m",
        "bench.naive_server",
        "--model",
        cfg["model"],
        "--port",
        str(cfg.get("port", 8001)),
    ]


def json_schema_body() -> dict[str, Any]:
    """OpenAI-style structured output request (vLLM guided decoding, xgrammar backend)."""
    from data.schema import extraction_json_schema

    schema = {"name": "travel_document", "schema": extraction_json_schema(), "strict": True}
    return {"response_format": {"type": "json_schema", "json_schema": schema}}


def finish_records(
    records: list[dict], workload: C.Workload, run_dir: Path, data_dir: Path
) -> dict[str, Any]:
    """Score W2 outputs, write outputs.jsonl, and strip bulky fields from requests."""
    acc: dict[str, Any] = {}
    if workload.source == "travel":
        acc = score_travel(records, data_dir)
        outputs = [
            {"request_id": r["request_id"], "doc_id": r.get("doc_id"), "output": r["output_text"]}
            for r in records
            if r.get("output_text") is not None
        ]
        write_requests(run_dir / "outputs.jsonl", outputs)
    for r in records:
        r.pop("output_text", None)
        r.pop("_prompt", None)
    return acc


def base_summary(exp: Experiment, run_id: str, workload: C.Workload, level_label: str) -> dict:
    return {
        "run_id": run_id,
        "experiment_id": exp.id,
        "blog_post": exp.blog_post,
        "hardware": exp.hardware,
        "model_precision": f"{exp.model} · {exp.precision}",
        "workload": workload.id,
        "load_level": level_label,
    }


def run_online_level(
    args: argparse.Namespace,
    exp: Experiment,
    workload: C.Workload,
    level: C.LoadLevel,
    run_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    slo = C.SLO_V1[workload.slo]
    max_req = C.SMOKE_REQUESTS if args.smoke else args.max_requests
    max_s = C.SMOKE_SECONDS if args.smoke else args.max_seconds
    data, backend_over, wl_body, dataset_hash = guidellm_data(
        workload, run_dir, Path(args.data_dir), args.seed, max_req, args.prefix_share
    )
    extra_body = {**wl_body, **(json_schema_body() if args.json_schema else {})}
    scenario = build_scenario(
        target=args.server_url,
        model=exp.model,
        level=level,
        data=data,
        backend_overrides=backend_over,
        seed=args.seed,
        max_requests=max_req,
        max_seconds=max_s,
        report_path=run_dir / "guidellm.json",
        extra_body=extra_body,
    )
    if not args.smoke and not args.no_warmup:
        warm_up(args.server_url, exp.model)

    idle_vram = vram_used_mib()
    before = fetch_metrics(args.server_url)
    gpu = GPULogger(run_dir / "gpu.csv").start()
    poller = MetricsPoller(args.server_url, run_dir / "metrics_timeseries.csv").start()
    t0 = time.time()
    try:
        report = run_guidellm(scenario, run_dir, hf_env(exp.model))
    finally:
        gauges = poller.stop()
        gpu_sum = gpu.stop()
    after = fetch_metrics(args.server_url)
    write_json(run_dir / "metrics_snapshot.json", {"before": before, "after": after})

    records, meta = parse_report(report, workload.id)
    accuracy = finish_records(records, workload, run_dir, Path(args.data_dir))
    measured = [r for r in records if r["status"] != "incomplete"]
    wall = meta["duration_s"] or (time.time() - t0)
    summary = base_summary(exp, run_id, workload, level.label)
    summary.update(compute_summary(measured, slo, wall))
    summary.update(
        {
            "requests_incomplete": len(records) - len(measured),
            "measured_duration_s": round(wall, 2),
            "max_sustainable_rate_at_slo": None,  # set across levels by L1 analysis
            **gpu_sum,
            **gauges,
            **diff_counters(before, after),
            **accuracy,
            "structured_output": bool(args.json_schema),
            "prefix_share": args.prefix_share if workload.source == "prefix" else None,
            "guidellm_warnings": meta["warnings"],
            "notes": "smoke" if args.smoke else "",
        }
    )
    write_requests(run_dir / "requests.jsonl", records)
    extra = {
        "dataset_hash": dataset_hash,
        "offered_rate": level.offered_rate,
        "prefix_share": args.prefix_share if workload.source == "prefix" else None,
        "measured_duration_s": summary["measured_duration_s"],
        "idle_vram_mib": idle_vram,
        "metrics_available": before is not None,
        "guidellm_version": meta["guidellm_version"],
    }
    return {"summary": summary, "manifest_extra": extra}


def run_offline_level(
    args: argparse.Namespace, exp: Experiment, workload: C.Workload, run_dir: Path, run_id: str
) -> dict[str, Any]:
    from bench.offline import run_offline

    if workload.source != "travel":
        raise SystemExit("offline mode supports the travel workload (W2) only")
    max_req = C.SMOKE_REQUESTS if args.smoke else args.max_requests
    wfile = run_dir / "workload.jsonl"
    dataset_hash = build_travel_file(wfile, Path(args.data_dir), args.seed, max_req)
    idle_vram = vram_used_mib()
    gpu = GPULogger(run_dir / "gpu.csv").start()
    try:
        records, meta = run_offline(
            load_serve_config(args.config), wfile, max_req, W2_MAX_TOKENS, args.json_schema
        )
    finally:
        gpu_sum = gpu.stop()
    accuracy = finish_records(records, workload, run_dir, Path(args.data_dir))
    summary = base_summary(exp, run_id, workload, "offline")
    summary.update(compute_summary(records, C.SLO_V1[workload.slo], meta["duration_s"]))
    summary.update(
        {
            "slo_pass": None,  # no per-request latency offline
            "slo_attainment_pct": None,
            "goodput_rps": None,
            "measured_duration_s": round(meta["duration_s"], 2),
            "engine_load_s": meta["engine_load_s"],
            "docs_per_s": round(len(records) / meta["duration_s"], 3),
            **accuracy,
            "structured_output": bool(args.json_schema),
            **gpu_sum,
            "notes": "offline batch (LLM class)" + (", smoke" if args.smoke else ""),
        }
    )
    write_requests(run_dir / "requests.jsonl", records)
    extra = {
        "dataset_hash": dataset_hash,
        "offered_rate": None,
        "measured_duration_s": summary["measured_duration_s"],
        "idle_vram_mib": idle_vram,
    }
    return {"summary": summary, "manifest_extra": extra}


def record_startup_failure(
    args: argparse.Namespace,
    exp: Experiment,
    cfg: dict[str, Any],
    run_dir: Path,
    run_id: str,
    level: C.LoadLevel,
    exc: Exception,
) -> None:
    """A failed launch (e.g. OOM at high gpu-memory-utilization) is a result, not a crash."""
    log = (run_dir / "server.log").read_text(encoding="utf-8", errors="replace")
    errors = [ln.strip() for ln in log.splitlines() if "Error" in ln or "error" in ln]
    startup = parse_vllm_startup_log(log) if not is_naive(cfg["serve_flags"]) else {}
    summary = {
        "run_id": run_id,
        "experiment_id": exp.id,
        "variant": args.tag,
        "load_level": level.label,
        "startup_success": False,
        "startup_error": errors[-1][:500] if errors else str(exc),
        "notes": "server failed to start",
    }
    write_json(run_dir / "summary.json", summary)
    manifest = build_manifest(
        run_id=run_id,
        experiment_id=exp.id,
        hardware=exp.hardware,
        model=exp.model,
        variant=args.tag,
        startup=startup,
        **cfg,
    )
    write_json(run_dir / "manifest.json", manifest)
    print(f"[bench] {run_id}: STARTUP FAILED: {summary['startup_error']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TurboServe-8G benchmark runner")
    p.add_argument("--exp", required=True, help="Experiment id from configs/experiments.yaml")
    p.add_argument("--levels", help="e.g. sync,conc4,conc8 or poisson:2 (default: registry)")
    p.add_argument("--workload", help="W1-W5 (default: first supported in registry)")
    p.add_argument("--config", help="Serving YAML (default: registry config)")
    p.add_argument("--mode", choices=["online", "offline"], default="online")
    p.add_argument("--launch", action="store_true", help="Start/stop vLLM with --config")
    p.add_argument("--server-url", help="default: http://localhost:<config port>")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repetition", type=int, default=1, help="First repetition number")
    p.add_argument("--reps", type=int, default=1, help="Repetitions in this invocation")
    p.add_argument("--server-log", help="Log of an already-running vLLM, for startup info")
    p.add_argument("--smoke", action="store_true", help="20 requests / 60 s, no warm-up")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--json-schema", action="store_true", help="W2: guided JSON output")
    p.add_argument("--prefix-share", type=float, default=0.5, help="W3: share of shared prefix")
    p.add_argument("--max-seconds", type=float, default=C.SCREEN_SECONDS)
    p.add_argument("--max-requests", type=int, default=C.SCREEN_MAX_REQUESTS)
    p.add_argument("--data-dir", default="data/generated")
    p.add_argument("--out", default="bench/results")
    p.add_argument("--registry", default="configs/experiments.yaml")
    p.add_argument("--model", help="Override the registry model (served name), e.g. for C1")
    p.add_argument("--precision", help="Override the registry precision label")
    p.add_argument("--hardware", help="Override the registry hardware label (results folder)")
    p.add_argument(
        "--tag", default="", help="Suffix for run ids, e.g. 'json' -> E2.5-conc4-json-r1"
    )
    args = p.parse_args(argv)

    exp = load_registry(args.registry).get(args.exp)
    if exp is None:
        raise SystemExit(f"Unknown experiment '{args.exp}'")
    overrides = {"model": args.model, "precision": args.precision, "hardware": args.hardware}
    exp = exp.model_copy(update={k: v for k, v in overrides.items() if v})
    args.config = args.config or exp.config
    if not Path(args.config).is_file():
        raise SystemExit(f"Serving config {args.config} not found; pass --config")
    workload = pick_workload(exp, args.workload)
    levels = [C.LoadLevel("offline")] if args.mode == "offline" else None
    levels = levels or pick_levels(exp, args.levels, args.smoke)
    cfg = config_info(args.config)
    serve_cfg = cfg["serve_flags"]
    if args.server_url is None:
        args.server_url = f"http://localhost:{serve_cfg.get('port', 8000)}"
    when = datetime.now()

    server: VLLMServer | None = None
    startup: dict[str, Any] | None = None
    if args.server_log and not args.launch:
        log_text = Path(args.server_log).read_text(encoding="utf-8", errors="replace")
        startup = parse_vllm_startup_log(log_text)
        m = re.search(r"HARNESS startup_s=([\d.]+)", log_text)
        startup["startup_s"] = float(m.group(1)) if m else None
    first_dir: Path | None = None
    results = []
    try:
        plan = [
            (rep, level)
            for rep in range(args.repetition, args.repetition + args.reps)
            for level in levels
        ]  # repetition outer loop: levels interleave across reps
        for rep, level in plan:
            args.rep_now = rep
            label = f"{args.tag}-{level.label}" if args.tag else level.label
            run_id = make_run_id(exp.id, label, rep, args.smoke)
            run_dir = run_dir_for(Path(args.out), exp.hardware, run_id, when)
            first_dir = first_dir or run_dir
            if args.mode == "online":
                if args.launch and server is None:
                    server = VLLMServer(
                        args.config,
                        run_dir / "server.log",
                        args.server_url,
                        exp.model,
                        cmd=server_cmd(serve_cfg),
                    )
                    print(f"[bench] starting {cfg['engine']} ({args.config}) ...", flush=True)
                    try:
                        server.start()
                    except (RuntimeError, TimeoutError) as exc:
                        record_startup_failure(args, exp, cfg, run_dir, run_id, level, exc)
                        server = None
                        return 2
                    startup = {}
                    if not is_naive(serve_cfg):
                        startup = parse_vllm_startup_log(
                            (run_dir / "server.log").read_text(encoding="utf-8", errors="replace")
                        )
                    startup["startup_s"] = server.startup_s
                if not is_ready(args.server_url):
                    raise SystemExit(f"No vLLM server at {args.server_url} (use --launch)")
                if exp.model not in served_models(args.server_url):
                    raise SystemExit(f"Server does not serve {exp.model}")
                print(f"[bench] {run_id}: {workload.id} {level.label} ...", flush=True)
                out = run_online_level(args, exp, workload, level, run_dir, run_id)
            else:
                print(f"[bench] {run_id}: offline batch {workload.id} ...", flush=True)
                out = run_offline_level(args, exp, workload, run_dir, run_id)

            manifest = build_manifest(
                run_id=run_id,
                experiment_id=exp.id,
                tier=exp.tier,
                blog_post=exp.blog_post,
                hardware=exp.hardware,
                model=exp.model,
                precision=exp.precision,
                mode=args.mode,
                workload=workload.__dict__,
                load_level=level.label,
                variant=args.tag,
                repetition=args.rep_now,
                seed=args.seed,
                smoke=args.smoke,
                slo_version=exp.slo_version,
                slo=C.SLO_V1[workload.slo].__dict__,
                launched_by_harness=args.launch,
                startup=startup,
                startup_log_dir=(args.server_log or str(first_dir)) if startup else None,
                attention_backend=(startup or {}).get("attention_backend"),
                **cfg,
                **out["manifest_extra"],
            )
            write_json(run_dir / "manifest.json", manifest)
            out["summary"]["variant"] = args.tag
            if startup:
                out["summary"]["startup_success"] = True
                for k in (
                    "startup_s",
                    "kv_blocks",
                    "kv_tokens",
                    "kv_cache_memory_gb",
                    "weight_memory_gb",
                    "max_concurrency",
                ):
                    out["summary"][k] = startup.get(k)
            write_json(run_dir / "summary.json", out["summary"])
            s = out["summary"]
            print(
                f"[bench] {run_id}: ok={s['requests_ok']}/{s['requests_total']} "
                f"ttft_p95={s['ttft_p95_ms']}ms itl_p95={s['itl_p95_ms']}ms "
                f"out_tok/s={s['output_tokens_per_s']} goodput={s['goodput_rps']} "
                f"slo_pass={s['slo_pass']} -> {run_dir}",
                flush=True,
            )
            results.append(run_dir)
    finally:
        if server:
            print("[bench] stopping vLLM", flush=True)
            server.stop()
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
