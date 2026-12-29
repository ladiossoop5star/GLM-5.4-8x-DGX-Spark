# GLM-5.4 on 8× DGX Spark

Serve **GLM-5.4** on eight NVIDIA GB10 systems with a single copy of the Tech2wild INT4/INT8 weights. Each node holds one tensor-parallel rank, one eighth of the decode context, and its own persistent FP8 prefix cache.

| Engine | Attention | Network | Serving limits |
| --- | --- | --- | --- |
| vLLM ARM64 · TP8 · DCP8 · PP1 | FP8 DS MLA · 64-token blocks | Two RoCEv2 ports per node | 1,000,000 tokens per sequence · 16 sequences |
| MTP2 · CUDA graphs | Top-2048 sparse indexer | Eight-rank collectives with NCCL fallback | 39 GB KV budget per node · 8,192-token prefill chunks |

The reference deployment reported **5,031,179 usable KV tokens** across the cluster. Active sequences share this pool. Persistent NVMe storage can restore matching prompt blocks after GPU eviction or a restart. It does not enlarge the active pool.

**Release status** — The packaged ARM64 image builds and passes offline integrity and ABI checks. The inference code matches two running eight-node installations. The standalone installer and supervisor still need a clean eight-machine deployment trial. [Validation and benchmarks](docs/benchmarks.md) distinguish those checks from earlier hardware measurements.

## Architecture

```mermaid
flowchart TB
    API["OpenAI API · glm-5.4"] --> H["Rank 0 · vLLM API and scheduler"]
    H --> MP["Native multiprocessing · TP8 · DCP8 · PP1"]
    MP --> GPU["Ranks 0–7 · one GB10 per node"]
    NFS["One read-only weight export · 282 shards"] --> GPU
    GPU <--> RDMA["Dual-rail RoCEv2 · 4 peers + 3 peers per rank"]
    GPU <--> KV["FP8 DS MLA · distributed GPU KV pool"]
    KV <--> SSD["Local NVMe on each node · matching prefix blocks"]
    W["Head supervisor · memory and process checks"] -.-> GPU
```

## What the port changes

* **Communication.** Eight-rank masks, slots, buffer layouts and reduce-scatter partitions. Peer pairs use symmetric rail selection. Sequence checks protect completion handling. Large or unsupported operations fall back to NCCL.
* **Prefill.** Eligible batches gather the original 656-byte FP8 MLA rows in rank order. Decode stays sharded. The sparse indexer distributes whole rows and keeps the top-2048 selection. The residual and Q/KV projection split starts at 256 tokens per engine step.
* **Scheduling.** The controller adjusts mixed prefill budgets across 512, 768 and 1,024 tokens and reserves space for running decoders and MTP verification.
* **Reuse.** Answer and tail-block caching, salted tokenization reuse and a local-disk connector complement GPU prefix caching. Every node retains its own shard.
* **Model fidelity.** The checkpoint retains all 256 routed experts and selects eight per token. The deployment keeps the original quantization. Reduction order and tied index order can still change individual outputs.

## Quick start

Read the [installation checklist](docs/install.md) before running the cluster commands. The recipe targets a dedicated eight-node fabric with the listed GB10 interface names, GID and NFS prerequisites. Run from the head node as the deployment user.

```bash
git clone git@github.com:ladiossoop5star/GLM-5.4-8x-DGX-Spark.git
cd GLM-5.4-8x-DGX-Spark
cp config/cluster.example.json config/cluster.json
# Replace all example hostnames and fabric addresses in config/cluster.json.
python3 -B -m unittest discover -s tests
./glm54 plan
```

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
| [patches](patches/) | Three ordered diffs and two runtime modules for the eight-rank port |
| [scheduler](scheduler/) | Adaptive mixed prefill and decode policy |
| [scripts/assemble.py](scripts/assemble.py) | Verify inputs, apply local and upstream patches, check final file digests |
| [scripts/cluster.py](scripts/cluster.py) · [worker.py](scripts/worker.py) | Deployment, NFS mounts, health checks and all-rank watchdog |
| [bench](bench/) · [tests](tests/) | Streaming metrics, API regression probes and offline tests |
| [docs/sources.md](docs/sources.md) | Origins, pinned revisions, modification boundaries and terms |

## Credits

Built on [vLLM](https://github.com/vllm-project/vllm), [TonyD v3](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark/commit/04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3) and [Tech2wild weights](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix), with four [willyb23 serving patches](https://huggingface.co/willyb23/GLM-5.4-MXFP4-FP8-Dense/tree/40993f58825ca28a4af7cdde5cd03ff66da981c9/serve/patches). See [NOTICE](NOTICE) for attribution. Check model and container terms separately.
