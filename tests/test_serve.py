"""Unit tests for the serving launcher."""

from app.serve import build_vllm_cli_args


def test_build_vllm_cli_args() -> None:
    """Test translating config dictionary into vllm CLI arguments."""
    config = {
        "model": "Qwen/Qwen3-1.7B",
        "dtype": "half",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "enforce_eager": True,
        "trust_remote_code": True,
        "disable_log_requests": False,
    }
    cmd = build_vllm_cli_args(config)

    assert cmd[0] == "vllm"
    assert cmd[1] == "serve"
    assert cmd[2] == "Qwen/Qwen3-1.7B"
    assert "--dtype" in cmd
    assert "half" in cmd
    assert "--max-model-len" in cmd
    assert "4096" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert "0.85" in cmd
    assert "--enforce-eager" in cmd
    assert "--trust-remote-code" in cmd
    assert "--disable-log-requests" not in cmd  # False boolean excluded
