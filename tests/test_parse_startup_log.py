"""Unit tests for the vLLM startup log memory parser."""

from scripts.parse_startup_log import parse_vllm_startup_log

SAMPLE_STARTUP_LOG = """
INFO 10-28 00:00:01 api_server.py:500] vLLM API server version 0.8.0
INFO 10-28 00:00:01 config.py:300] Model: 'Qwen/Qwen3-1.7B', dtype=torch.float16, max_model_len=4096
INFO 10-28 00:00:02 worker.py:120] Loading model weights took 3.42 GB
INFO 10-28 00:00:03 worker.py:150] Using XFORMERS backend
INFO 10-28 00:00:04 worker.py:200] Memory profiling results: total_gpu_memory=8.00GB, weights_memory=3.42GB, kv_cache_memory=2.85GB, gpu_memory_utilization=0.85
INFO 10-28 00:00:05 block_manager.py:80] # GPU blocks: 1140, # CPU blocks: 512, block_size: 16
INFO 10-28 00:00:06 scheduler.py:90] Maximum concurrency for 4096 tokens per request: 4.45x
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
"""


def test_parse_vllm_startup_log() -> None:
    """Test extracting all fields from realistic vLLM startup log."""
    res = parse_vllm_startup_log(SAMPLE_STARTUP_LOG)

    assert res["model"] == "Qwen/Qwen3-1.7B"
    assert res["dtype"] == "torch.float16"
    assert res["max_model_len"] == 4096
    assert res["gpu_memory_utilization"] == 0.85
    assert res["weight_memory_gb"] == 3.42
    assert res["kv_cache_memory_gb"] == 2.85
    assert res["kv_blocks"] == 1140
    assert res["block_size"] == 16
    assert res["attention_backend"] == "XFORMERS"
    assert res["max_concurrency"] == 4.5 or res["max_concurrency"] == 4.45
    # Theoretical KV cache for 1.7B: 2 * 28 * 8 * 128 * 2 = 114,688 bytes
    assert res["theoretical_kv_bytes_per_token"] == 114688
    assert res["theoretical_kv_kib_per_token"] == 112.0


def test_parse_empty_log() -> None:
    """Test parser behavior on empty string."""
    res = parse_vllm_startup_log("")
    assert res["model"] is None
    assert res["kv_blocks"] is None
