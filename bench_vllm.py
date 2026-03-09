import asyncio
import httpx
import statistics as st
import time
import json
import sys
from tqdm import tqdm

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "/models/Qwen3-32B-AWQ"
PROM = "The quick brown fox jumps over the lazy dog. " * 64  # ~512 tok
GEN = 1024
REQS = 200
CONC = 60  # Starting concurrency
TIMEOUT = 3000.0  # Increased timeout to 5 minutes

async def one(client, sem, stats, pbar, errors):
    pay = {"model": MODEL, "prompt": PROM, "max_tokens": GEN}
    async with sem:
        try:
            t0 = time.perf_counter()
            r = await client.post(URL, json=pay, timeout=TIMEOUT)
            dt = time.perf_counter() - t0
            body = r.json()
            
            if "usage" not in body:
                errors.append(f"API error: {body}")
                pbar.update(1)
                return
                
            used = body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
            stats.append((dt, used))
            pbar.update(1)
            
        except (httpx.ReadTimeout, asyncio.TimeoutError) as e:
            errors.append(f"Timeout after {TIMEOUT}s: {type(e).__name__}")
            pbar.update(1)
        except Exception as e:
            errors.append(f"Error: {type(e).__name__}: {str(e)}")
            pbar.update(1)

async def main():
    sem = asyncio.Semaphore(CONC)
    stats = []
    errors = []
    
    print(f"Benchmarking {MODEL} with {REQS} requests, {CONC} concurrent, {TIMEOUT}s timeout")
    print(f"Input: ~512 tokens, Generation: {GEN} tokens")
    
    with tqdm(total=REQS, desc="Requests") as pbar:
        async with httpx.AsyncClient(http2=True) as c:
            tasks = [one(c, sem, stats, pbar, errors) for _ in range(REQS)]
            await asyncio.gather(*tasks)
    
    # Print error summary if any
    if errors:
        print(f"\n{len(errors)}/{REQS} requests failed:")
        for i, err in enumerate(errors[:5]):  # Show first 5 errors
            print(f"  {i+1}. {err}")
        if len(errors) > 5:
            print(f"  ... and {len(errors)-5} more errors")
    
    if not stats:
        print("All requests failed. Try increasing timeout or reducing concurrency.")
        return
        
    # Calculate statistics
    lats, toks = zip(*stats)
    tot = sum(toks)
    wall = sum(lats) / min(CONC, len(stats))
    
    print(f"\nResults ({len(stats)}/{REQS} successful):")
    print(f"Throughput: {tot/wall:,.0f} tokens/sec")
    print(f"p50 latency: {st.quantiles(lats, n=4)[1]:.2f}s")
    print(f"p95 latency: {st.quantiles(lats, n=20)[-1]:.2f}s")
    print(f"Max latency: {max(lats):.2f}s")
    
    # Suggest improvements
    if len(errors) > REQS * 0.1:  # If more than 10% of requests failed
        print("\nSuggestions:")
        print("- Increase timeout (currently {TIMEOUT}s)")
        print("- Reduce concurrency (currently {CONC})")
        print("- Reduce generation length (currently {GEN} tokens)")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user")
        sys.exit(1)