"""Charts for the experiment notes and blog, built only from stored run results.

    python -m analysis.charts --results-dir bench/results --output-dir docs/charts

Repetitions (`-r1`, `-r2`, ...) of the same run are averaged; error bars show min-max.
Smoke runs are ignored. A chart is skipped (with a message) when its data is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)


# ----------------------------------------------------------------------------- data


def load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.rglob("summary.json")):
        if any(part.startswith("_") for part in path.relative_to(results_dir).parts):
            continue  # _invalid/, _gate/, _logs/
        s = json.loads(path.read_text(encoding="utf-8"))
        if str(s.get("run_id", "")).endswith("-smoke"):
            continue
        mpath = path.parent / "manifest.json"
        s["_manifest"] = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        s["_dir"] = str(path.parent)
        runs.append(s)
    return runs


def base_id(run_id: str) -> str:
    return re.sub(r"-r\d+(\.\d+)?$", "", run_id)


def grouped(runs: list[dict], exp: str) -> dict[str, list[dict]]:
    """Runs of one experiment grouped by run id without the repetition suffix."""
    out: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        if r.get("experiment_id") == exp:
            out[base_id(r["run_id"])].append(r)
    return out


def stat(reps: list[dict], key: str) -> tuple[float | None, float, float]:
    vals = [r[key] for r in reps if isinstance(r.get(key), (int, float))]
    if not vals:
        return None, 0.0, 0.0
    m = statistics.mean(vals)
    return m, m - min(vals), max(vals) - m


def conc_of(level: str) -> int | None:
    m = re.fullmatch(r"conc(\d+)", level or "")
    return int(m.group(1)) if m else (1 if level == "sync" else None)


def save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def line_panels(
    ax_list,
    series: dict[str, list[tuple[float, list[dict]]]],
    metrics: list[tuple[str, str]],
    xlabel: str,
) -> None:
    for ax, (key, label) in zip(ax_list, metrics, strict=True):
        for i, (name, points) in enumerate(series.items()):
            pts = sorted(points, key=lambda p: p[0])
            xs, ys, lo, hi = [], [], [], []
            for x, reps in pts:
                m, a, b = stat(reps, key)
                if m is None:
                    continue
                xs.append(x)
                ys.append(m)
                lo.append(a)
                hi.append(b)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lo, hi],
                    marker="o",
                    capsize=3,
                    label=name,
                    color=COLORS[i % len(COLORS)],
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        ax.legend()


def bar_panels(ax_list, groups: dict[str, list[dict]], metrics: list[tuple[str, str]]) -> None:
    names = list(groups)
    for ax, (key, label) in zip(ax_list, metrics, strict=True):
        vals = [stat(groups[n], key) for n in names]
        heights = [v[0] or 0 for v in vals]
        ax.bar(
            names,
            heights,
            yerr=[[v[1] for v in vals], [v[2] for v in vals]],
            capsize=3,
            color=[COLORS[i % len(COLORS)] for i in range(len(names))],
        )
        for i, v in enumerate(vals):
            ax.annotate(
                "n/a" if v[0] is None else f"{v[0]:.3g}",
                (i, heights[i]),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=20)


# --------------------------------------------------------------------------- charts


def chart_naive_vs_vllm(runs: list[dict], out: Path) -> list[Path]:
    series: dict[str, list] = {}
    for exp, name in (("B1", "B1 naive Transformers"), ("B2", "B2 vLLM")):
        pts = []
        for reps in grouped(runs, exp).values():
            c = conc_of(reps[0]["load_level"])
            if c and reps[0]["load_level"] != "sync":
                pts.append((c, reps))
        if pts:
            series[name] = pts
    if not series:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    line_panels(
        axes,
        series,
        [
            ("output_tokens_per_s", "Output tokens/s"),
            ("ttft_p95_ms", "p95 TTFT (ms)"),
            ("goodput_rps", "Goodput at chat SLO (req/s)"),
        ],
        "Concurrent streams",
    )
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    fig.suptitle("W1 chat (256 in / 256 out): naive server vs vLLM — RTX 2060 Super")
    return [save(fig, out, "B1_B2_naive_vs_vllm")]


def chart_kv_capacity(runs: list[dict], out: Path) -> list[Path]:
    groups = grouped(runs, "M1")
    rows = []
    for reps in groups.values():
        r = reps[0]
        if r.get("load_level") != "sync":
            continue
        flags = r["_manifest"].get("serve_flags", {})
        rows.append((flags.get("gpu-memory-utilization"), flags.get("max-model-len"), r))
    if not rows:
        return []
    rows.sort(key=lambda t: (t[0] or 0, t[1] or 0))
    labels = [f"{u:.2f}\n{L // 1024}k" for u, L, _ in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    kv = [(r.get("kv_tokens") or 0) / 1000 for _, _, r in rows]
    conc = [r.get("max_concurrency") or 0 for _, _, r in rows]
    colors = [
        COLORS[[0.7, 0.8, 0.9].index(u) % 3] if u in (0.7, 0.8, 0.9) else "#888" for u, _, _ in rows
    ]
    axes[0].bar(labels, kv, color=colors)
    axes[0].set_ylabel("KV cache capacity (k tokens)")
    axes[1].bar(labels, conc, color=colors)
    axes[1].set_ylabel("Reported max concurrency\n(full-length requests)")
    for ax, vals in ((axes[0], kv), (axes[1], conc)):
        for i, (v, (_, _, r)) in enumerate(zip(vals, rows, strict=True)):
            txt = "FAIL" if r.get("startup_success") is False else f"{v:.1f}"
            ax.annotate(txt, (i, v), ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("gpu-memory-utilization / max-model-len")
    fig.suptitle("M1: where the 8 GB goes — KV capacity vs memory settings (Qwen3-1.7B fp16)")
    return [save(fig, out, "M1_kv_capacity")]


def _variant_series(runs, exp, x_fn: Callable[[dict], float | None], series_fn) -> dict:
    # Groups that land on the same x in one series (e.g. a sweep point and its confirmation
    # reps) are merged, so each x carries every repetition.
    series: dict[str, dict[float, list]] = defaultdict(lambda: defaultdict(list))
    for reps in grouped(runs, exp).values():
        x = x_fn(reps[0])
        if x is None:
            continue
        series[series_fn(reps[0])][x].extend(reps)
    return {name: sorted(pts.items()) for name, pts in series.items()}


def chart_max_num_seqs(runs: list[dict], out: Path) -> list[Path]:
    series = _variant_series(
        runs,
        "E2.1",
        lambda r: conc_of(r["load_level"]) if r["load_level"] != "sync" else None,
        lambda r: (
            f"max-num-seqs {r['variant'].removeprefix('mns')}"
            if r["variant"].startswith("mns")
            else r["variant"]
        ),
    )
    if not series:
        return []
    series = dict(sorted(series.items(), key=lambda kv: _num(kv[0])))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    line_panels(
        axes,
        series,
        [
            ("output_tokens_per_s", "Output tokens/s"),
            ("ttft_p95_ms", "p95 TTFT (ms)"),
            ("preemptions", "Preemptions"),
        ],
        "Concurrent streams",
    )
    axes[1].set_yscale("log")
    fig.suptitle("E2.1: max-num-seqs — batch size vs latency vs preemption (W1)")
    return [save(fig, out, "E2.1_max_num_seqs")]


def _num(text: str) -> float:
    m = re.search(r"\d+(\.\d+)?", text)
    return float(m.group()) if m else 1e9


def chart_prefix_cache(runs: list[dict], out: Path) -> list[Path]:
    series = _variant_series(
        runs,
        "E2.2",
        lambda r: r.get("prefix_share"),
        lambda r: "APC on" if r["variant"].startswith("on") else "APC off",
    )
    if not series:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    line_panels(
        axes,
        series,
        [
            ("ttft_p95_ms", "p95 TTFT (ms)"),
            ("request_throughput_rps", "Request throughput (req/s)"),
            ("prefix_cache_hit_rate", "Prefix-cache hit rate"),
        ],
        "Share of requests reusing the 1.3k-token prefix",
    )
    fig.suptitle("E2.2: Automatic Prefix Caching vs prefix reuse share (W3)")
    return [save(fig, out, "E2.2_prefix_cache")]


def _bar_chart(runs, out, exp, name, title, metrics, order=None) -> list[Path]:
    by_id = grouped(runs, exp)
    if not by_id:
        return []
    levels_per_variant: dict[str, set] = defaultdict(set)
    for bid, reps in by_id.items():
        levels_per_variant[reps[0].get("variant") or bid].add(reps[0].get("load_level"))
    if max(len(v) for v in levels_per_variant.values()) > 1:
        return _grouped_bar_chart(by_id, out, name, title, metrics, order)
    groups = {(reps[0].get("variant") or bid): reps for bid, reps in by_id.items()}
    if order:
        rank = {v: i for i, v in enumerate(order)}
        groups = dict(sorted(groups.items(), key=lambda kv: rank.get(kv[0], 99)))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.8))
    bar_panels(axes if len(metrics) > 1 else [axes], groups, metrics)
    fig.suptitle(title)
    return [save(fig, out, name)]


def _grouped_bar_chart(by_id, out, name, title, metrics, order) -> list[Path]:
    """Several load levels: x = level (plus any variant suffix such as W1), one bar per variant.

    A variant "ngram-W2" is series "ngram" at x "W2 sync"; averaging across levels would mix
    e.g. sync and conc4 runs.
    """
    cells: dict[tuple[str, str], list[dict]] = {}
    for bid, reps in by_id.items():
        variant = reps[0].get("variant") or bid
        series, _, suffix = variant.partition("-")
        cells[(series, f"{suffix} {reps[0].get('load_level')}".strip())] = reps
    series_names = list(dict.fromkeys(s for s, _ in sorted(cells)))
    if order:
        rank = {v: i for i, v in enumerate(order)}
        series_names.sort(key=lambda s: rank.get(s, 99))

    def x_key(x: str) -> tuple:  # "W1 sync" < "W1 conc4" < "W2 sync"; poisson rates by value
        *head, level = x.split(" ")
        return (" ".join(head), 0.0 if level == "sync" else _num(level))

    xs = sorted({x for _, x in cells}, key=x_key)
    width = 0.8 / len(series_names)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8))
    for ax, (key, label) in zip(axes if len(metrics) > 1 else [axes], metrics, strict=True):
        for i, s in enumerate(series_names):
            pos = [j + (i - (len(series_names) - 1) / 2) * width for j in range(len(xs))]
            vals = [stat(cells.get((s, x), []), key)[0] for x in xs]
            ax.bar(pos, [v or 0 for v in vals], width, label=s, color=COLORS[i % len(COLORS)])
            if len(series_names) <= 3:  # labels overlap beyond 3 bars per group
                for p, v in zip(pos, vals, strict=True):
                    if v is not None:
                        text = f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
                        ax.annotate(text, (p, v), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(xs)), xs)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    return [save(fig, out, name)]


def chart_structured(runs: list[dict], out: Path) -> list[Path]:
    return _bar_chart(
        runs,
        out,
        "E2.5",
        "E2.5_structured_output",
        "E2.5: JSON-schema guided decoding vs free generation (W2 extraction, conc 4)",
        [
            ("json_validity_pct", "Valid JSON (%)"),
            ("schema_validity_pct", "Schema-valid (%)"),
            ("micro_f1", "Field micro-F1"),
            ("e2e_p95_s", "p95 E2E (s)"),
        ],
        order=["free", "json"],
    )


def chart_spec_decode(runs: list[dict], out: Path) -> list[Path]:
    return _bar_chart(
        runs,
        out,
        "E2.7",
        "E2.7_spec_decode",
        "E2.7: n-gram speculative decoding",
        [
            ("itl_p50_ms", "p50 ITL (ms)"),
            ("e2e_p95_s", "p95 E2E (s)"),
            ("output_tokens_per_s", "Output tokens/s"),
            ("spec_acceptance_rate", "Draft acceptance rate"),
        ],
    )


def chart_chunked_prefill(runs: list[dict], out: Path) -> list[Path]:
    return _bar_chart(
        runs,
        out,
        "E2.3",
        "E2.3_chunked_prefill",
        "E2.3: chunked prefill and max-num-batched-tokens (W5 mixed, Poisson)",
        [
            ("ttft_p50_ms", "p50 TTFT (ms)"),
            ("ttft_p95_ms", "p95 TTFT (ms)"),
            ("itl_p95_ms", "p95 ITL (ms, per-request mean)"),
        ],
        order=["off", "mbt512", "mbt2048", "mbt8192"],
    )


def chart_cuda_graphs(runs: list[dict], out: Path) -> list[Path]:
    return _bar_chart(
        runs,
        out,
        "E2.4",
        "E2.4_cuda_graphs",
        "E2.4: CUDA graphs + torch.compile vs enforce-eager (W1)",
        [
            ("itl_p50_ms", "p50 ITL (ms)"),
            ("startup_s", "Server startup (s)"),
            ("kv_tokens", "KV capacity (tokens)"),
        ],
    )


def chart_offline(runs: list[dict], out: Path) -> list[Path]:
    return _bar_chart(
        runs,
        out,
        "E2.8",
        "E2.8_offline_vs_online",
        "E2.8: offline LLM batch vs online server (W2, same docs)",
        [
            ("request_throughput_rps", "Documents/s"),
            ("output_tokens_per_s", "Output tokens/s"),
            ("measured_duration_s", "Wall time (s)"),
        ],
    )


def max_sustainable_rate(reps_by_rate: list[tuple[float, list[dict]]]) -> float | None:
    """Highest offered rate whose runs all pass SLO v1 with no growing queue."""
    best = None
    for rate, reps in sorted(reps_by_rate, key=lambda p: p[0]):
        ok = all(r.get("slo_pass") and (r.get("waiting_slope_per_s") or 0) < 0.05 for r in reps)
        if ok:
            best = rate
        else:
            break
    return best


def chart_capacity(runs: list[dict], out: Path) -> list[Path]:
    # x = measured arrival rate (completed + in-flight requests / duration). GuideLLM 0.8.1's
    # Poisson profile offered ~1.5-1.7x the nominal rate here (docs/compatibility.md).
    # Series = workload (W1-knee -> W1).
    def arrival_rate(r: dict) -> float | None:
        if not r.get("measured_duration_s"):
            return None
        sent = r["requests_total"] + (r.get("requests_incomplete") or 0)
        return round(sent / r["measured_duration_s"], 2)

    # The 10-minute "-long" runs use a different window; they are reported in the L1 note.
    sweep = [r for r in runs if "long" not in str(r.get("variant", ""))]
    series = _variant_series(sweep, "L1", arrival_rate, lambda r: r["variant"].split("-")[0])
    if not series:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    line_panels(
        axes,
        series,
        [
            ("goodput_rps", "Goodput at SLO (req/s)"),
            ("ttft_p95_ms", "p95 TTFT (ms)"),
            ("e2e_p95_s", "p95 E2E (s)"),
        ],
        "Measured arrival rate (req/s, Poisson)",
    )
    lines = []
    for i, (name, pts) in enumerate(series.items()):
        best = max_sustainable_rate(pts)
        if best is not None:
            axes[0].axvline(best, ls="--", color=COLORS[i % len(COLORS)], alpha=0.6)
            lines.append(f"{name}: {best:g} req/s")
    if lines:
        axes[0].text(
            0.55,
            0.04,
            "Max rate, every rep passes SLO\n" + "\n".join(lines),
            transform=axes[0].transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round", "fc": "white", "ec": "#bbbbbb"},
        )
    axes[1].set_yscale("log")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    axes[1].yaxis.set_major_formatter(fmt)
    axes[1].yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([200, 300, 500, 2000]))
    axes[1].yaxis.set_minor_formatter(fmt)
    fig.suptitle("L1: capacity envelope — goodput vs offered load (Poisson)")
    return [save(fig, out, "L1_capacity")]


QUANT_VARIANTS = [("B2", "1.7B FP16"), ("Q1", "4B W4A16"), ("Q0", "4B FP16\n(CPU offload)")]


def _eval_json(exp: str, name: str) -> dict:
    path = Path("eval/results") / exp / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def chart_quantization(runs: list[dict], out: Path) -> list[Path]:
    """Post 3: accuracy vs memory for 1.7B FP16, 4B W4A16 and the 4B FP16 reference."""
    rows = []
    limit = _eval_json("Q1", "lm_eval_summary.json").get("limit", "n")
    for exp, label in QUANT_VARIANTS:
        ext = _eval_json(exp, "extraction_summary.json")
        lm = _eval_json(exp, "lm_eval_summary.json")
        srv = _eval_json(exp, "serving.json")
        if not srv:  # fall back to the bench run's startup data
            srv = next((r for r in runs if r.get("experiment_id") == exp), {})
        rows.append(
            {
                "label": label,
                "micro_f1": ext.get("micro_f1"),
                "gsm8k": lm.get("gsm8k_strict"),
                "weight_gb": srv.get("weight_memory_gb"),
                "kv_tokens": srv.get("kv_tokens"),
            }
        )
    if not any(r["micro_f1"] for r in rows):
        return []
    metrics = [
        ("micro_f1", "A1 field micro-F1"),
        ("gsm8k", f"GSM8K strict (first {limit})"),
        ("weight_gb", "Weights on GPU (GiB)"),
        ("kv_tokens", "KV capacity (tokens)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    labels = [r["label"] for r in rows]
    for ax, (key, title) in zip(axes, metrics, strict=True):
        vals = [r[key] for r in rows]
        ax.bar(labels, [v or 0 for v in vals], color=COLORS[: len(rows)])
        for i, v in enumerate(vals):
            text = "n/a" if v is None else f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
            ax.annotate(text, (i, v or 0), ha="center", va="bottom")
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Q0/Q1: what 4-bit buys on an 8 GB card (A1 test split, n=150)")
    return [save(fig, out, "Q1_quantization")]


ACCENT, MUTED = COLORS[0], "#9ca3af"


def _mean_of(runs: list[dict], exp: str, level: str, key: str) -> float | None:
    vals = [
        r[key]
        for r in runs
        if r.get("experiment_id") == exp
        and r.get("load_level") == level
        and isinstance(r.get(key), (int, float))
    ]
    return statistics.mean(vals) if vals else None


def chart_headline(runs: list[dict], out: Path) -> list[Path]:
    """README hero: what vLLM buys, what 4-bit buys, and what one 8 GB card sustains."""
    naive = _mean_of(runs, "B1", "conc16", "output_tokens_per_s")
    vllm = _mean_of(runs, "B2", "conc16", "output_tokens_per_s")
    f1 = {
        exp: _eval_json(exp, "extraction_summary.json").get("micro_f1")
        for exp in QUANT_VARIANTS_IDS
    }
    l1 = [
        r
        for r in runs
        if r.get("experiment_id") == "L1" and str(r.get("variant", "")).startswith("W2")
    ]
    l1 = [r for r in l1 if "long" not in r["variant"]]
    if naive is None or vllm is None or not all(f1.values()) or not l1:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    def bars(ax, labels, vals, colors, fmt):
        ax.bar(labels, vals, color=colors, width=0.6)
        for i, v in enumerate(vals):
            ax.annotate(fmt(v), (i, v), ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.margins(y=0.15)

    ax = axes[0]
    bars(
        ax,
        ["Naive HF\ngenerate()", "vLLM\n(defaults)"],
        [naive, vllm],
        [MUTED, ACCENT],
        lambda v: f"{v:,.0f}",
    )
    ax.set_ylabel("Output tokens/s, 16 concurrent streams")
    ax.set_title(f"1 · vLLM: {vllm / naive:.0f}× the throughput", loc="left")

    ax = axes[1]
    bars(
        ax,
        ["1.7B FP16", "4B W4A16\n(GPTQ)", "4B FP16\n(reference)"],
        [f1["B2"], f1["Q1"], f1["Q0"]],
        [MUTED, ACCENT, "#d1d5db"],
        lambda v: f"{v:.3f}",
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Extraction micro-F1 (test, n=150)")
    ax.set_title(f"2 · 4-bit 4B: {f1['Q1'] / f1['Q0']:.1%} of FP16 accuracy", loc="left")

    ax = axes[2]
    by_x: dict[float, list[dict]] = defaultdict(list)
    for r in l1:
        sent = r["requests_total"] + (r.get("requests_incomplete") or 0)
        by_x[round(sent / r["measured_duration_s"], 2)].append(r)
    xs = sorted(by_x)
    ax.plot(
        xs, [stat(by_x[x], "slo_attainment_pct")[0] for x in xs], marker="o", color=ACCENT, lw=2
    )
    ax.axhline(95, ls="--", color=MUTED, lw=1)
    ax.annotate("SLO pass line (95%)", (xs[-1], 95), ha="right", va="bottom", fontsize=8)
    best = max_sustainable_rate([(x, by_x[x]) for x in xs])
    if best is not None:
        ax.axvline(best, ls=":", color=ACCENT, lw=1)
        ax.annotate(
            f"{best:g} req/s", (best, 10), xytext=(6, 0), textcoords="offset points", fontsize=9
        )
    ax.set_ylim(0, 105)
    ax.set_xlabel("Measured arrival rate (req/s, Poisson, 2-min windows)")
    ax.set_ylabel("Requests meeting SLO (%)")
    ax.set_title(f"3 · 4B W4A16, extraction: {best:g} req/s at SLO", loc="left")

    fig.suptitle(
        "TurboServe-8G on an RTX 2060 Super 8 GB  ·  runs B1/B2-conc16, eval/results/{B2,Q1,Q0}, L1-W2-*",
        fontsize=10,
        color="#4b5563",
    )
    return [save(fig, out, "headline")]


# Post 5: (experiment, variant prefix, workload) -> series label. Same seeded Poisson arrivals
# on every setup, so the x values line up across hardware.
SCALEOUT_SERIES = [
    ("L1", "W", "2060 Super 8 GB · 4B W4A16"),
    ("C1", "W", "T4 16 GB · 4B W4A16"),
    ("C1", "fp16", "T4 16 GB · 4B FP16"),
    ("C3", "tp2", "2x T4, TP=2 · 4B FP16"),
]


def _arrival(r: dict) -> float | None:
    if not r.get("measured_duration_s"):
        return None
    sent = r["requests_total"] + (r.get("requests_incomplete") or 0)
    return round(sent / r["measured_duration_s"], 2)


def chart_scaleout(runs: list[dict], out: Path) -> list[Path]:
    """Post 5: SLO attainment vs measured arrival rate, per setup, chat (W1) and extraction (W2)."""
    panels = {"W1": "W1 chat (TTFT 0.5 s, ITL 60 ms, E2E 16 s)", "W2": "W2 extraction (E2E 8 s)"}
    pts: dict[tuple[str, str], dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        variant = str(r.get("variant", ""))
        if "long" in variant or not str(r.get("load_level", "")).startswith("poisson"):
            continue
        for exp, prefix, label in SCALEOUT_SERIES:
            if r.get("experiment_id") == exp and variant.startswith(prefix):
                x = _arrival(r)
                if x is not None and r.get("slo_attainment_pct") is not None:
                    pts[(r["workload"], label)][x].append(r["slo_attainment_pct"])
    if not any(k[0] == "W1" for k in pts):
        return []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (wl, title) in zip(axes, panels.items(), strict=True):
        for i, (_, _, label) in enumerate(SCALEOUT_SERIES):
            series = pts.get((wl, label))
            if not series:
                continue
            xs = sorted(series)
            ys = [statistics.mean(series[x]) for x in xs]
            ax.plot(xs, ys, marker="o", lw=2, ms=6, color=COLORS[i], label=label)
        ax.axhline(95, ls="--", color=MUTED, lw=1)
        ax.text(
            ax.get_xlim()[1],
            95.5,
            "SLO pass: 95%",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#4b5563",
        )
        ax.set_title(title)
        ax.set_xlabel("Measured arrival rate (req/s, Poisson, 2-min windows)")
    axes[0].set_ylabel("Requests meeting SLO v1 (%)")
    axes[0].set_ylim(0, 103)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("C1/C3: what more hardware buys (mean over reps; runs L1-*, C1-*, C3-tp2-*)")
    return [save(fig, out, "C1_C3_scaleout")]


QUANT_VARIANTS_IDS = [exp for exp, _ in QUANT_VARIANTS]


CHARTS: dict[str, Callable[[list[dict], Path], list[Path]]] = {
    "headline": chart_headline,
    "quantization": chart_quantization,
    "naive_vs_vllm": chart_naive_vs_vllm,
    "kv_capacity": chart_kv_capacity,
    "max_num_seqs": chart_max_num_seqs,
    "prefix_cache": chart_prefix_cache,
    "structured_output": chart_structured,
    "spec_decode": chart_spec_decode,
    "chunked_prefill": chart_chunked_prefill,
    "cuda_graphs": chart_cuda_graphs,
    "offline": chart_offline,
    "capacity": chart_capacity,
    "scaleout": chart_scaleout,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", type=Path, default=Path("bench/results"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/charts"))
    p.add_argument("--charts", nargs="*", default=list(CHARTS), choices=list(CHARTS))
    args = p.parse_args(argv)
    runs = load_runs(args.results_dir)
    print(f"[charts] {len(runs)} non-smoke runs")
    for name in args.charts:
        paths = CHARTS[name](runs, args.output_dir)
        print(f"[charts] {name}: " + (", ".join(map(str, paths)) if paths else "no data, skipped"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
