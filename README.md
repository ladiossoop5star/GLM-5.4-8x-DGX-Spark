# GLM-5.4 on 8× NVIDIA DGX Spark

Run **GLM-5.4** on eight GB10 systems with **TP8 / DCP8 / PP1**, FP8 DS MLA and one copy of the [Tech2wild INT4/INT8 checkpoint](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix). Each node runs one vLLM rank, holds a shard of the FP8 KV cache and stores reusable prompt blocks on local NVMe.

This independent community project has no affiliation with or endorsement from Z.ai, NVIDIA, the vLLM project or the other [upstream maintainers](docs/sources.md). Product names and trademarks belong to their respective owners. See [NOTICE](NOTICE) for attribution and [upstream terms](docs/sources.md#upstream-terms) for the separate software and model licenses.

[Quick start](#quick-start) · [Hardware](#hardware-and-model) · [KV capacity](#kv-pool-and-concurrency) · [Decode](#decode-scaling) · [Prefill](#prefill-and-time-to-first-token) · [Long sessions](#concurrent-long-sessions) · [Cache reuse](#prefix-reuse-and-nvme) · [Release notes](RELEASE_NOTES.md)

## Latest eight-node measurements

**DCP8 keeps a shared 5.03M-token FP8 pool.** On the updated reference installation, a cold 131,072-token prompt reached **909 tok/s** and a replay of 139,264 tokens with 139,200 hits reached first token in **0.43 s**. The public build includes the same optimized Python paths and Marlin kernel source. Its configurable transport still needs live validation.

| Updated DCP8 reference | Measured result |
| --- | ---: |
| Coding decode, one client, two runs | 29.03 and 27.64 tok/s |
| Coding decode, two / four clients, aggregate | 43.84 / 60.75 tok/s |
| Cold 16,384 / 32,768 tokens after warmup | 937 / 982 tok/s |
| Cold 131,072 tokens | 144.16 s TTFT |
| 147,456 tokens with 131,008 cached | 20.80 s TTFT |
| Tool session after the first turn | 99.57% GPU prefix hits, 12/12 calls correct overall |

[What changed in the kernels](docs/benchmarks.md#optimized-dcp8-paths) · [DCP8 vs. DCP4 measurements](docs/dcp-comparison.md) · [Per-case CSV](docs/dcp-comparison.csv)

**Why keep DCP8?** An experimental four-rank context group improved short coding decode but saved only 2.92 s on the 131,072-token cold prompt. It reduced reported KV capacity by 46.9% to 2.67M tokens. The launcher keeps TP8 and DCP8.

## Performance at a glance

The following tables cover the earlier, broader hardware sweep. Use them for workload mix and concurrency coverage. Only the subset above has been measured with the latest paths.

| Metric | Measured on one eight-node cluster |
| --- | --- |
| Shared FP8 KV pool | **5,031,179 tokens** with a 39 GB budget per node |
| Maximum context | **1,000,000 tokens** per sequence, verified with 999,999 input + 1 output |
| Simultaneous requests | **16** active short requests and a separate test with **8 × 500,000** input tokens |
| One user | **26.68 tok/s** across five tasks, **27.29 tok/s** on coding |
| Eight users | **71.57 tok/s** aggregate, **9.52 tok/s** mean per user across five tasks |
| Sixteen users | **106.03 tok/s** aggregate, **7.21 tok/s** mean per user across five tasks |
| Cold prefill | **736.90 tok/s** at 4,096 input tokens, **501.38 tok/s** at 500,000 and **435.35 tok/s** at 999,744 |
| Reusing a 500,000-token prompt | **997.24 s** to first token cold, **1.24 s** with a matching GPU prefix |

**Which version was tested?** The tables from this section through [concurrent long sessions](#concurrent-long-sessions) come from a 78-case hardware run with dual-rail RoCE, MTP2 and GPU prefix caching. Each case ran once. [Later cache tests](#prefix-reuse-and-nvme) added persistent NVMe and repeated a subset of workloads.

The configurable transport in this repository passed CPU checks. The controller passed a simulated eight-rank lifecycle. Live inference with the packaged transport remains unverified. See [validation and limitations](docs/benchmarks.md).

## KV pool and concurrency

| Resource | Configuration | Practical meaning |
| --- | --- | --- |
| GPU KV budget | 39 GB (36.32 GiB) per node, 312 GB total | vLLM reported 5,031,179 tokens across the ranks. Every active sequence draws from that pool. |
| Context | 1,000,000 tokens per sequence | Input and generated tokens share the limit. Leave room for the answer. |
| Scheduler | Up to 16 sequences, 8,192 tokens per prefill chunk | Long histories can exhaust the pool before the sequence limit is reached. |
| Local disk cache | Up to 100 GiB per rank with a 64 GiB free-space reserve | Stores compatible prompt shards for later reuse. Active attention still needs GPU KV. |

**Planning example.** Eight independent 500,000-token histories contain 4,000,000 input tokens. That combination ran on the reference cluster. Sixteen such histories would require 8,000,000 input tokens before generation, exceeding the reported pool. Leave headroom for growing answers, block alignment and reusable prefixes. The full sweep recorded zero scheduler preemptions, but older prefixes were evicted under pressure.

## Decode scaling

![Aggregate and per-user decode rates for one through sixteen concurrent requests](docs/assets/decode.svg)

Each concurrency level ran five separate workloads with equal weight in the mean. Every request produced 256 tokens at temperature 0 with seed 42 and EOS ignored. The workload columns are **aggregate output tokens per second**.

| Requests | Coding | Reasoning | Prose | JSON | Tool calls | Mean total | Mean per user | P95 ITL (ms) | MTP accept |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27.29 | 24.10 | 25.09 | 30.99 | 25.94 | 26.68 | 26.68 | 85.98 | 61.59% |
| 2 | 43.47 | 36.49 | 40.47 | 44.15 | 39.98 | 40.91 | 20.90 | 113.74 | 65.33% |
| 4 | 54.99 | 49.69 | 57.83 | 56.44 | 52.78 | 54.34 | 14.31 | 165.78 | 63.49% |
| 6 | 65.80 | 58.27 | 64.38 | 62.73 | 63.78 | 62.99 | 11.16 | 211.42 | 61.16% |
| 8 | 74.79 | 67.41 | 76.56 | 70.84 | 68.26 | 71.57 | 9.52 | 252.19 | 62.33% |
| 16 | 112.78 | 98.06 | 111.61 | 110.40 | 97.32 | 106.03 | 7.21 | 338.59 | 62.84% |

* **Total vs. per user.** Aggregate decode counts tokens after the first token of each request over the time from the earliest first token to the latest last token. Per-user speed averages individual stream rates. Staggered starts and finishes explain why the two columns do not divide evenly.
* **Latency and drafts.** P95 inter-token latency (ITL) pools streamed token intervals. Tokens delivered together by MTP share a timestamp. MTP acceptance is the share of proposed draft tokens accepted.

**Interactive use.** Four concurrent users averaged 14.31 tok/s each. At sixteen, aggregate throughput nearly doubled from 54.34 to 106.03 tok/s while mean user speed fell to 7.21 tok/s. JSON and tool-call rates measure generation speed. See [agent checks](#agent-checks-and-limits) for correctness.

## Prefill and time to first token

![Cold input throughput and prompt replay times from 4,096 to 999,744 input tokens](docs/assets/context.svg)

Each cold request filled the stated input length, had zero cached tokens and generated one token. Cold throughput is the number of input tokens divided by time to first token (TTFT), including request overhead. Warm requests repeated the same prompt. The follow-up appended eight tokens and generated 64 more. Times are in seconds.

| Input tokens | Cold tok/s | Cold TTFT | GPU replay TTFT | GPU hit | Follow-up TTFT | Follow-up decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 736.90 | 5.56 | 1.02 | 87.50% | 1.07 | 24.83 |
| 16,384 | 650.46 | 25.19 | 1.12 | 96.88% | 1.13 | 24.78 |
| 32,768 | 685.38 | 47.81 | 1.20 | 98.44% | 1.28 | 28.25 |
| 65,536 | 663.33 | 98.80 | 1.41 | 99.22% | 1.49 | 24.74 |
| 131,072 | 637.27 | 205.68 | 1.77 | 99.61% | 1.88 | 23.10 |
| 262,144 | 567.70 | 461.76 | 2.12 | 99.80% | 1.92 | 25.36 |
| 393,216 | 543.08 | 724.05 | 2.00 | 99.87% | 1.98 | 28.08 |
| 500,000 | 501.38 | 997.24 | 1.24 | 99.94% | 1.28 | 25.65 |
| 999,744 | 435.35 | 2,296.40 | 2.28 | 99.97% | 1.50 | 25.99 |

All nine warm recall checks passed. A separate 999,999-token cold input left room for exactly one output token and took 2,601.98 s to first token. Processing 500,000 uncached tokens took **16 min 37 s**. The 1.24 s replay depended on a matching prefix already in memory.

**What happens to an existing stream?** With one 1,024-token coding response in flight, adding a cold 32,768-token prompt two seconds later reduced decode from 24.56 to 9.28 tok/s in a paired test. The new request waited 83.02 s for its first token. The longest gap in the existing stream reached 1.85 s. The two coding prompts had different work-item IDs, which can affect draft acceptance.

## Concurrent long sessions

Each user received a synthetic prompt filled to the stated length with a distinct prefix. At each input length the next batch retained earlier users and added new ones. The **fill hit** column shows how much of that input the engine reused. After filling, each user ran a recall check and a separate warm 128-token decode. The last three columns report output tokens per second.

| Input per user | Active | Fill hit | Peak KV | Recall | Max warm TTFT (s) | Total tok/s | Mean per user | Slowest user |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262,144 | 4 | 0.00% | 18.76% | 4/4 | 7.30 | 36.56 | 12.23 | 9.46 |
| 262,144 | 8 | 49.90% | 37.37% | 8/8 | 17.03 | 35.88 | 6.88 | 5.06 |
| 500,000 | 2 | 0.00% | 17.64% | 2/2 | 2.66 | 33.24 | 18.63 | 16.62 |
| 500,000 | 4 | 49.97% | 35.32% | 4/4 | 4.97 | 34.94 | 11.58 | 9.06 |
| 500,000 | 6 | 66.63% | 52.98% | 6/6 | 11.64 | 26.11 | 6.17 | 4.35 |
| 500,000 | 8 | 74.96% | 70.67% | 8/8 | 15.46 | 32.18 | 6.28 | 4.33 |

At **500,000 × 8**, all eight streams ran concurrently and all eight recall checks passed. The fill reused 74.96% of input tokens, so eight simultaneous cold starts remain unmeasured. Peak KV is the engine's highest sampled occupancy across fill, recall and decode. It is sampled once per second. Rates varied across runs. At 262,144 × 8, the highest per-user P95 gap between streaming events reached 3.50 s.

## Prefix reuse and NVMe

A later reference profile added residual and Q/KV projection splitting, answer caching, tokenization reuse and persistent disk KV. Its split threshold was **512 tokens**. These focused measurements used the same quantized weights, FP8 KV, parallelism and memory budget as the earlier sweep.

| Prompt tokens | Cold tok/s | Cold TTFT (s) | GPU replay (s) | Tokens recomputed |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 814.77 | 5.027 | 0.444 | 64 |
| 16,384 | 739.84 | 22.145 | 0.451 | 64 |
| 32,768 | 762.68 | 42.964 | 0.453 | 64 |
| 131,072 | 699.70 | 187.327 | 0.450 | 64 |

The later coding check measured **28.05 tok/s** for one user and **75.52 tok/s** total for eight users, averaging **9.91 tok/s per user** at eight. MTP acceptance was 68.06% and 64.61% respectively. The full sixteen-user and 500,000-token sweeps were not repeated with this profile.

![Cold and NVMe replay times for matching 8K, 32K and 128K inputs after an engine restart](docs/assets/restart.svg)

After restart, a matching 131,072-token request restored **130,560 tokens from NVMe**, recomputed 512 and reached first token in **2.577 s**. The same prompt took **0.450 s** with a GPU hit and **187.327 s** cold. Disk retention has no fixed TTL. Space pressure, a changed prompt prefix or a missing shard can force recomputation.

The packaged profile uses a **256-token** split threshold. In paired tests across 256–511 token steps, the median time reduction was 7.19%. One mixed-load test showed a small slowdown. [Threshold results](docs/benchmarks.md#choosing-the-256-token-split) include both outcomes.

**Multi-turn example.** With answer caching enabled, a 4,099-token history followed by a 640-token answer and a 14-token instruction needed 17 tokens of recomputation on the next request, down from 657. Time to first token fell from 1.84 s to 0.27 s in that paired test.

## Agent checks and limits

* **Multi-turn tools.** A 48-turn session with explicit verbatim instructions completed 48/48 turns and 22/22 history checks. GPU prefix hits covered 97.83% of prompt tokens including the first turn.
* **Coding.** Four repair tasks passed the public and hidden checks, including tool ordering. This was a small task set.
* **Failure case.** A separate exact-name check scored 0/4 because the model translated Traditional Chinese labels. Small differences in BF16 reduction order and tied index ordering can affect generation. See [numerical limits](docs/benchmarks.md#numerical-limits).

## Hardware and model

| Component | Reference configuration |
| --- | --- |
| Compute | 8 × NVIDIA DGX Spark, GB10 (SM121), 128 GB unified memory per host |
| Engine | vLLM ARM64 Day-0, native multiprocessing, TP8 / DCP8 / PP1, text-only API |
| Attention | FP8 DS MLA, 64-token blocks, 656-byte MLA rows, sparse indexer with top-k 2,048 |
| Decode | Two MTP draft tokens, CUDA graphs for decode, adaptive mixed prefill scheduling |
| Weights | 406.7 GB across 282 safetensors shards, one NFS 4.2 export and seven read-only clients |
| Checkpoint format | Packed group-128 INT4 routed experts, group-128 INT8 projections and MTP experts, BF16 router, embeddings and output head |
| Expert routing | All 256 routed experts retained, eight selected per token. Weights stay in memory during inference. |
| Network | Two RoCEv2 ports per node, eight-rank one-shot collectives and NCCL fallback |

The [model card](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix) and [source locks](docs/sources.md) document the original quantization and runtime revisions. Disk offload applies to prompt KV only.

## Architecture

![Eight GB10 ranks, one model export, per-rank NVMe and peer assignments across two RoCEv2 rails](docs/assets/topology.svg)

Rank 0 hosts the API and supervisor. The inventory determines the weight server and each node’s pair of interfaces. The diagram shows logical paths. A shared switch can carry both rails.

### RoCE and NCCL timings

The earlier rank-0 microbenchmark used BF16 data and representative C8 verification shapes with MTP2. It measured one collective at a time.

| Collective | Payload | Dual-rail one-shot | NCCL |
| --- | --- | ---: | ---: |
| All-reduce | 288 KiB | 204.4 µs | 260.2 µs |
| All-gather | 216 KiB per rank | 158.1 µs | 289.3 µs |
| Reduce-scatter | 192 KiB per rank | 146.0 µs | 276.1 µs |

All-gather matched exactly. The two reductions showed up to 0.03125 absolute difference from NCCL with different accumulation orders. These timings describe the earlier transport and do not predict end-to-end speedup.

## What the port changes

* **Communication.** Eight-rank masks, slots, buffer layouts and reduce-scatter partitions. Peer pairs use symmetric rail selection. Sequence checks protect completion handling. Large or unsupported operations fall back to NCCL.
* **Prefill.** Eligible batches gather the original 656-byte FP8 MLA rows in rank order. Decode stays sharded. The sparse indexer distributes whole rows and keeps the top-2048 selection. The residual and Q/KV projection split starts at 256 tokens per engine step.
* **Scheduling.** The controller adjusts mixed prefill budgets across 512, 768 and 1,024 tokens and reserves space for running decoders and MTP verification.
* **Reuse.** Answer and tail-block caching, salted tokenization reuse and a local-disk connector complement GPU prefix caching. Every node retains its own shard.
* **Model fidelity.** The checkpoint retains all 256 routed experts and selects eight per token. The deployment keeps the original quantization. Reduction order and tied index order can still change individual outputs.

## Quick start

Read the [installation checklist](docs/install.md) before running the cluster commands. Set the two interface names, HCA names and GID index in the inventory. Check the NFS prerequisites on the designated storage host. Run from the head node as the deployment user.

```bash
git clone git@github.com:ladiossoop5star/GLM-5.4-8x-DGX-Spark.git
cd GLM-5.4-8x-DGX-Spark
cp config/cluster.example.json config/cluster.json
# Replace all example hostnames and fabric addresses in config/cluster.json.
bash tests/offline.sh
./glm54 plan
./glm54 doctor
```

The doctor command makes read-only probes over SSH and reports all eight ranks. A warning about a busy GPU or low available memory means the host may need a maintenance window. No resources are released automatically.

Once all eight machines are prepared, build the pinned image, transfer it and fetch the weights on the selected storage rank.

```bash
./glm54 init
./scripts/build.sh
./glm54 distribute
./glm54 weights
./glm54 mount
./glm54 check
./glm54 start
./glm54 health
```

The default listener is loopback on rank 0. This command sends a real request.

```bash
curl --fail-with-body http://127.0.0.1:9527/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.4","messages":[{"role":"user","content":"Explain how a B-tree splits a page."}],"max_tokens":512}'
```

## Project map

| Path | Purpose |
| --- | --- |
| [config](config/) | Sanitized inventory example, engine arguments, network settings and source locks |
| [patches](patches/) | Six ordered patches and five Python helpers for attention, indexing, projection and communication |
| [scheduler](scheduler/) | Adaptive mixed prefill and decode policy |
| [scripts/assemble.py](scripts/assemble.py) | Verify inputs, apply local and upstream patches, check final file digests |
| [scripts/cluster.py](scripts/cluster.py) · [worker.py](scripts/worker.py) | Deployment, NFS mounts, health checks and all-rank watchdog |
| [bench](bench/) · [tests](tests/) | Streaming metrics, API regression probes and offline tests |
| [docs/sources.md](docs/sources.md) | Origins, pinned revisions, modification boundaries and terms |

## Validation

To measure your own cluster, run these probes during a dedicated test window. The streaming client submits synthetic token IDs and repeats the same prompts on the second iteration.

```bash
python3 bench/smoke.py
python3 bench/stream.py --input 4096 --output 256 --concurrency 1 --repeat 2 --seed 7301
python3 bench/stream.py --input 4096 --output 256 --concurrency 8 --repeat 2 --seed 7401
```

Check cache counters before calling the first pass cold. The client's `end_to_end_tps` includes prefill, while the [decode table](#decode-scaling) excludes the initial wait. The probes measure local conditions and use different inputs from the five-workload sweep.

[CPU checks](.github/workflows/ci.yml) run offline tests under Python 3.10, 3.12 and 3.14. A separate job fetches one digest-locked source file and compiles the verbs library without a GPU. See [how to run the checks locally](docs/benchmarks.md#run-the-checks).

## License and credits

Project contributions are available under the [Apache License 2.0](LICENSE). Model weights and base image layers are separate downloads.

Built on [vLLM](https://github.com/vllm-project/vllm), [TonyD v3](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark/commit/04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3) and [Tech2wild weights](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix), with four [willyb23 serving patches](https://huggingface.co/willyb23/GLM-5.4-MXFP4-FP8-Dense/tree/40993f58825ca28a4af7cdde5cd03ff66da981c9/serve/patches). See [NOTICE](NOTICE) for attribution. Check model and container terms separately.
