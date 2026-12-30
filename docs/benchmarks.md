# Validation and reference measurements

## Release checks

The initial package at `69d5026` built on ARM64 without a GPU. With the reference host compiler, 38 vLLM modules, three scheduler files and the transport library matched 16 running containers across two clusters.

The current development tree changes two transport files to take runtime parameters. The updated overlay assembly passed its locked output checks. The C++ library compiled on ARM64 and passed the CPU interface and invalid-input checks. The new transport still needs end-to-end validation. The historical byte comparison applies to the initial version only.

Read-only diagnostics checked 16 nodes across two installations. Each reported two active RoCEv2 ports with the configured netdev mapping. Busy-host and capacity warnings were expected on the running installations. These probes do not establish cross-host connectivity, model accuracy or throughput.

## Optimized DCP8 paths

The [latest comparison](dcp-comparison.md) reports an eight-node reference installation with the updated paths. Separate experiments below isolate individual changes. They use different inputs and timings, so adding the percentages would overstate the combined benefit.

| Change | Scope | Reference observation |
| --- | --- | --- |
| GPU L2 loads | Default eviction policy for gathered FP8 MLA with eight query heads, 128–8,192 tokens and top-k 2,048 | Two cold 16K pairs averaged 862 → 920 tok/s. The single 32K pair measured 852 → 893 tok/s. |
| Index exchange | Keep FP32 scores, pack local IDs and lengths, restore the original global IDs | Seven alternating cold pairs totaling 90,112 tokens per path took 94.532 → 92.231 s. Six pairs improved. A separate traced 8K case slowed from 7.997 to 8.077 s. |
| Long prefill | Coalesce the merge of short score windows for a single history over 131,072 tokens and a full 8,192-row batch | Four alternating extensions totaled 49,408 uncached tokens. Combined TTFT fell from 61.490 to 56.842 s, or 804 → 869 tok/s. |
| TP8 QKV projection | Distribute 41 tiles of 64 columns across eight ranks. Keep the original 48-CTA reduction boundaries and gather the columns. | Two isolated 256-token coding requests improved from 26.32 / 28.39 to 29.22 / 30.23 tok/s. Four-client aggregate decode fell from 62.15 to 60.97 tok/s. |

The L2 policy here refers to the GPU hardware cache. Persistent prefix storage uses the separate NVMe path. The INT8 projection runs only for three or six rows, BF16 activations and the supported replicated weight layout. Other shapes use the original projection. The runtime targets the 48-SM GB10.

**Numerical checks.** An early partial-batch index merge changed the top choice for one 1,025-token log continuation. The deployed path restricts coalescing to complete 8,192-row batches. Three additional full-batch continuations agreed on the top choice. The code, log and JSON probes do not establish equality of the complete distributions. The index kernel checks compare selected ID sets because repeated reference runs can return a different order.

**Build checks.** The locked inputs produced 41 Python files, a C++ transport and a separate CUDA unit. Both libraries compiled in an ARM64 reference container without GPU access. The Marlin SASS dump matched the reference kernel. The assembled files passed checks via read-only mounts, including the Marlin argument guards. End-to-end deployment of the new public image on eight clean hosts remains unverified.

## Earlier measurements on eight GB10 hosts

These are historical reference results from related configurations. They are not a new benchmark of the packaged image. All profiles used TP8, DCP8, PP1, MTP2, FP8 DS MLA, 39,000,000,000 KV bytes per host, 8,192-token chunks and two RoCE ports. C1 denotes one concurrent request. C8 aggregate counts total generated tokens per second across eight users.

### Capacity and long prompts

Before adding disk restoration and the serving patches, the engine reported 5,031,179 KV tokens. The earlier run exercised eight simultaneous 500K prompts, and a separate input of 999,999 tokens with one generated token. That boundary request took 2,601.98 seconds to first token. A 500K cold request took 997.24 seconds. The lowest measured MemAvailable was 12.48 GiB. Swap activity was nonzero. Capacity alone is a poor predictor of interactive latency.

### Persistent prompt restoration

![Cold versus replay TTFT with no GPU cache hits](assets/restart.svg)

The four serving patches were enabled with a 512-token split threshold. Each replay followed a full engine restart with the same local disk data and zero GPU hits. Times are seconds to first token.

| Input tokens | Cold | Restored from NVMe | Recomputed | Replay |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 13.155 | 7,680 | 512 | 1.563 |
| 32,768 | 44.746 | 32,256 | 512 | 1.639 |
| 131,072 | 187.327 | 130,560 | 512 | 2.577 |

The 131,072-token timing probe generated one token. Recall was checked separately after the GPU cache warmed. There is no fixed disk TTL. A matching prefix can still be lost to local space pressure, a missing shard or an edited conversation.

The same 512-token profile measured 28.05 tok/s on C1 coding and 75.52 tok/s in aggregate on C8 coding. MTP draft acceptance was 68.06% and 64.61% respectively. A 48-turn tool session with explicit verbatim instructions achieved 97.83% GPU prefix hits by prompt tokens across all turns. A separate exact-name test failed 0/4 because the model translated the requested Chinese labels. Four code repair tasks passed their public and hidden checks. This sample does not establish general agent quality.

### Choosing the 256-token split

![Paired response times at 256, 320, 448 and 511 tokens](assets/prefill.svg)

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
bash tests/offline.sh

# One pinned source download. Requires GNU patch, g++ and libibverbs headers.
python3 -B tests/check_verbs.py

# After startup, on a dedicated test window
./glm54 health
python3 bench/smoke.py
python3 bench/stream.py --input 4096 --output 128 --concurrency 1 --repeat 2 --seed 781
python3 bench/stream.py --input 16384 --output 256 --concurrency 8 --repeat 2 --seed 982
```

The charts are generated directly from the tables above. Run `python3 docs/figures.py` after editing the data. The offline suite checks that each SVG matches the current source.

The smoke test checks JSON output and a Traditional Chinese tool request. The streaming probe submits synthetic token IDs with different prompts per concurrent user and exact replays across iterations. It emits JSON lines with the input/output counts, TTFT, per-user decode rate, event latency and end-to-end aggregate throughput. The aggregate includes prefill. MTP can deliver several tokens in one event, so event gaps are not token latency. Missing cache counters are reported as null. Only call a prompt cold after verifying zero hits. These synthetic prompts measure speed and reuse, not task quality.

For a restart check, run one batch, drain other calls, use `./glm54 restart` and repeat the identical seed and length. Compare engine cache counters as well as timings. Use a fresh seed for each unrelated cold trial. Large simultaneous prompts can take many minutes and can evict active prefixes. Keep logs and request data outside the repository.
