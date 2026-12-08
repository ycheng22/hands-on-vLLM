# Repository Rules & Coding Guidelines: TurboServe-8G (hands-on-vLLM)

This file defines project-wide development rules, caching policies, and runtime conventions that all contributors and AI agents must follow when writing code, scripts, configs, and commands in this repository.

---

## 1. Hugging Face Model Cache & Storage Policy (MANDATORY)

### 1.1 Cache Directory Configuration
All code that interacts with Hugging Face models, weights, tokenizers, or datasets **must** use `D:/huggingface_cache` as the default cache root.

Always follow this exact Python specification:
```python
import os
from pathlib import Path

DEFAULT_HF_HOME = Path("D:/huggingface_cache")
HF_HOME = Path(os.environ.get("HF_HOME", str(DEFAULT_HF_HOME)))
```

### 1.2 Cross-Platform (Windows & WSL2) Path Handling
- On native Windows: Cache path is `D:/huggingface_cache` (or `D:\huggingface_cache`).
- On WSL2 Linux: The D: drive is automatically mounted at `/mnt/d/huggingface_cache`.
- In cross-platform Python scripts, ensure compatibility:
  ```python
  import os
  import sys
  from pathlib import Path

  DEFAULT_HF_HOME = Path("D:/huggingface_cache")
  if (
      sys.platform != "win32"
      and not DEFAULT_HF_HOME.exists()
      and Path("/mnt/d/huggingface_cache").exists()
  ):
      DEFAULT_HF_HOME = Path("/mnt/d/huggingface_cache")

  HF_HOME = Path(os.environ.get("HF_HOME", str(DEFAULT_HF_HOME)))
  ```

### 1.3 Strict "No Re-Download" Policy
If a model or tokenizer checkpoint already exists in `HF_HOME`, **do not re-download it**.

1. **Local Check First**:
   - Check if the repository directory exists under `$HF_HOME/hub/models--<org>--<model>` or `$HF_HOME/models--<org>--<model>`.
   - Inspect whether snapshot weights exist before initiating downloads.
2. **Offline-First Loading**:
   - When using `huggingface_hub.snapshot_download` or `AutoModel.from_pretrained`:
     - If the model is found in the cache, set `local_files_only=True`.
   - When launching `vllm serve`:
     - Export `HF_HOME` in the environment so vLLM resolves cached weights directly from `$HF_HOME/hub`.
     - Alternatively, supply `--download-dir` pointing to `$HF_HOME/hub` or use the direct snapshot path as the model argument.
3. **Never Use Default Linux / User Cache**:
   - Do **NOT** download models into `~/.cache/huggingface` or system temp directories.
   - Always verify that `$HF_HOME` is pointed to the specified cache directory.

---

## 2. Environment Variables & `.env` Conventions

- Environment variables must be loaded from `.env` when present.
- Reference template in `.env.example`:
  ```bash
  DEFAULT_HF_HOME=D:/huggingface_cache
  HF_HOME=D:/huggingface_cache
  # Under WSL2 Linux:
  # HF_HOME=/mnt/d/huggingface_cache
  ```
- Subprocesses launched by scripts (e.g. `vllm serve`) must inherit `HF_HOME` so child processes do not regress to standard user caches.

---

## 3. Code Quality & Testing Standards

- All new Python code must be formatted and linted with `uv run ruff check .` and `uv run ruff format --check .`.
- Unit tests must be placed in `tests/` and pass with `uv run pytest`.
- Shell commands and launcher scripts should be verified across both Windows PowerShell and WSL2/Linux bash.

---

## 4. Experiment Documentation & Blog Material (MANDATORY)

The project ends in a 5-post blog series ([docs/blog/outline.md](docs/blog/outline.md)). Build that material as experiments run.

- After **every** experiment run, write `docs/experiments/<ID>.md` from [docs/experiments/_TEMPLATE.md](docs/experiments/_TEMPLATE.md) and tick it in [docs/experiments/README.md](docs/experiments/README.md).
- Add the headline number and story hook to the matching post in `docs/blog/outline.md`.
- **Style**: concise. Short sentences, tables over paragraphs, one page max per note.
- **Diagrams**: at least one Mermaid diagram per note, explaining the mechanism. Use archify only for final blog visuals.
- **Story**: every note ends with the next open question, so the posts read as one connected narrative.
- **Evidence**: every number cites a `run_id` and comes from stored results. Missing data stays `TBD`; never invent numbers.
