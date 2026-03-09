# LlmBench

**Originally written: May 2025**

Async throughput and latency benchmarker for vLLM-served language models. Fires concurrent requests at an OpenAI-compatible `/v1/completions` endpoint and reports tokens/sec, p50/p95 latency, and error rates.

## What it does

- Sends N concurrent completion requests (configurable) to a local vLLM server
- Measures wall-clock latency per request and total token throughput
- Reports p50, p95, and max latency with error summaries
- Suggests tuning parameters when failure rate is high

## Tech stack

- Python 3 (asyncio)
- `httpx` with HTTP/2
- `tqdm` for progress

## Usage

```bash
pip install httpx tqdm

# Start your vLLM server, then:
python bench_vllm.py
```

Edit the constants at the top of `bench_vllm.py` to configure model path, concurrency, timeout, prompt size, and generation length.

## Status

Archived -- kept for reference.

## License

MIT
