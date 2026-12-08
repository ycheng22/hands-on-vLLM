"""W4A16 GPTQ (group size 128, lm_head kept in 16-bit) with LLM Compressor.

    python -m quantize.w4a16_gptq --model Qwen/Qwen3-4B \
        --calibration quantize/calibration_set.jsonl --out /mnt/d/models/Qwen3-4B-W4A16-G128

Runs on the 8 GB RTX 2060 Super: the fp16 model stays in host RAM and LLM Compressor's
sequential pipeline moves one decoder layer at a time to the GPU, so the peak is one layer
plus activations for the calibration batch. Records time and peak memory in quant_meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--calibration", default="quantize/calibration_set.jsonl")
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--dampening", type=float, default=0.01)
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true", help="16 samples, 512 tokens")
    args = p.parse_args(argv)
    os.environ.setdefault("HF_HOME", "/mnt/d/huggingface_cache")

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.smoke:
        args.num_samples, args.max_seq_len = 16, 512
    rows = [json.loads(x) for x in Path(args.calibration).read_text("utf-8").splitlines()]
    rows = rows[: args.num_samples]
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = Dataset.from_list([{"text": r["text"]} for r in rows]).map(
        lambda b: tok(
            b["text"], max_length=args.max_seq_len, truncation=True, add_special_tokens=False
        ),
        remove_columns=["text"],
    )

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    load_s = time.time() - t0
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head"],
        dampening_frac=args.dampening,
    )
    if args.group_size != 128:
        raise SystemExit("W4A16 preset uses group size 128; edit the recipe for other sizes")
    t1 = time.time()
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=args.max_seq_len,
        num_calibration_samples=len(rows),
    )
    quant_s = time.time() - t1
    out = Path(args.out)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    size_gb = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    meta = {
        "base_model": args.model,
        "scheme": "W4A16 GPTQ",
        "group_size": args.group_size,
        "ignore": ["lm_head"],
        "dampening_frac": args.dampening,
        "calibration": args.calibration,
        "num_samples": len(rows),
        "max_seq_len": args.max_seq_len,
        "load_s": round(load_s, 1),
        "quantize_s": round(quant_s, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_host_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
        "checkpoint_size_gb": round(size_gb, 2),
    }
    (out / "quant_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[gptq]", json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
