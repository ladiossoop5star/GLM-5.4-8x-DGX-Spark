# Validation and reference measurements

## Release checks

The packaging run retrieved the pinned remote files and rebuilt the ARM64 image on GB10 without attaching a GPU. It checked all installed overlay hashes and the two-rail, eight-rank verbs ABI. Compiling the transport separately with the reference host compiler also reproduced the deployed shared library byte for byte.

The 38 patched or inherited vLLM modules, three scheduler files and transport binary had matching hashes across 16 reference containers in two independent eight-node deployments. The output depends on the compiler, so the image verification script checks the ABI as well as the Python file hashes. The isolated release tests simulate the controller lifecycle on eight workers. A complete clean-cluster deployment, weight download and live inference run using this packaged installer remain unverified.

## Earlier measurements on eight GB10 hosts

These are historical reference results from related configurations. They are not a new benchmark of the packaged image. All profiles used TP8, DCP8, PP1, MTP2, FP8 DS MLA, 39,000,000,000 KV bytes per host, 8,192-token chunks and two RoCE ports. C1 denotes one concurrent request. C8 aggregate counts total generated tokens per second across eight users.

### Capacity and long prompts

Before adding disk restoration and the serving patches, the engine reported 5,031,179 KV tokens. The earlier run exercised eight simultaneous 500K prompts, and a separate input of 999,999 tokens with one generated token. That boundary request took 2,601.98 seconds to first token. A 500K cold request took 997.24 seconds. The lowest measured MemAvailable was 12.48 GiB. Swap activity was nonzero. Capacity alone is a poor predictor of interactive latency.

### Persistent prompt restoration

The four serving patches were enabled with a 512-token split threshold. Each replay followed a full engine restart with the same local disk data and zero GPU hits. Times are seconds to first token.

| Input tokens | Cold | Restored from NVMe | Recomputed | Replay |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 13.155 | 7,680 | 512 | 1.563 |
| 32,768 | 44.746 | 32,256 | 512 | 1.639 |
| 131,072 | 187.327 | 130,560 | 512 | 2.577 |

The 131,072-token timing probe generated one token. Recall was checked separately after the GPU cache warmed. There is no fixed disk TTL. A matching prefix can still be lost to local space pressure, a missing shard or an edited conversation.

The same 512-token profile measured 28.05 tok/s on C1 coding and 75.52 tok/s in aggregate on C8 coding. MTP draft acceptance was 68.06% and 64.61% respectively. A 48-turn tool session with explicit verbatim instructions achieved 97.83% GPU prefix hits by prompt tokens across all turns. A separate exact-name test failed 0/4 because the model translated the requested Chinese labels. Four code repair tasks passed their public and hidden checks. This sample does not establish general agent quality.

### Choosing the 256-token split

Each entry is the median wall time in seconds for three paired synthetic requests, one output token and top-10 log probabilities. The threshold applies to the current engine step.

| Step tokens | Threshold 512 | Threshold 256 |
| ---: | ---: | ---: |
| 256 | 0.5864 | 0.5487 |
| 320 | 0.6772 | 0.6428 |
| 448 | 0.8428 | 0.7787 |
| 511 | 0.9363 | 0.8637 |

Eleven of twelve pairs improved. The median paired reduction was 7.19%. The benefit is specific to the 256–511 range. In a separate mixed-load test, four generating users plus a new 4,096-token prefill measured 35.54 aggregate decode tok/s and 7.667 s TTFT at 256, versus 36.69 tok/s and 7.591 s at 512. The reference profile keeps 256 for shorter incremental turns. DraftCut stayed off after mixed C8 results.

### Numerical limits

The sparse indexer comparison found permutation differences in the emitted top-k rows. Repeated stock runs also varied. Sorted selected IDs including multiplicities agreed in the eight-rank comparison. Twenty-four tested logits samples retained the same leading token, with nonzero distribution differences. BF16 summation order and tied indices preclude a general claim of identical generation.

## Run the checks

```bash
# Offline, no GPU required
python3 -B -m unittest discover -s tests -v

# After startup, on a dedicated test window
./glm54 health
python3 bench/smoke.py
python3 bench/stream.py --input 4096 --output 128 --concurrency 1 --repeat 2 --seed 781
python3 bench/stream.py --input 16384 --output 256 --concurrency 8 --repeat 2 --seed 982
```

The smoke test checks JSON output and a Traditional Chinese tool request. The streaming probe submits synthetic token IDs with different prompts per concurrent user and exact replays across iterations. It emits JSON lines with the input/output counts, TTFT, per-user decode rate, event latency and end-to-end aggregate throughput. The aggregate includes prefill. MTP can deliver several tokens in one event, so event gaps are not token latency. Missing cache counters are reported as null. Only call a prompt cold after verifying zero hits. These synthetic prompts measure speed and reuse, not task quality.

For a restart check, run one batch, drain other calls, use `./glm54 restart` and repeat the identical seed and length. Compare engine cache counters as well as timings. Use a fresh seed for each unrelated cold trial. Large simultaneous prompts can take many minutes and can evict active prefixes. Keep logs and request data outside the repository.
