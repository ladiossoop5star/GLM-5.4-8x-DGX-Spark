# GLM-5.4 on 8× DGX Spark

Serve **GLM-5.4** on eight NVIDIA GB10 systems with a single copy of the Tech2wild INT4/INT8 weights. Each node holds one tensor-parallel rank, one eighth of the decode context, and its own persistent FP8 prefix cache.

| Engine | Attention | Network | Serving limits |
| --- | --- | --- | --- |
| vLLM ARM64 · TP8 · DCP8 · PP1 | FP8 DS MLA · 64-token blocks | Two RoCEv2 ports per node | 1,000,000 tokens per sequence · 16 sequences |
| MTP2 · CUDA graphs | Top-2048 sparse indexer | Eight-rank collectives with NCCL fallback | 39 GB KV budget per node · 8,192-token prefill chunks |

The reference deployment reported **5,031,179 usable KV tokens** across the cluster. Active sequences share this pool. Persistent NVMe storage can restore matching prompt blocks after GPU eviction or a restart. It does not enlarge the active pool.

**Development status** — The standalone package has passed CPU checks and a simulated eight-rank lifecycle. The configurable transport has not been tested in a live multi-node run. [Release notes and limitations](RELEASE_NOTES.md) · [Installation](docs/install.md) · [Historical results](docs/benchmarks.md) · [Apache-2.0](LICENSE)

## Architecture

![Eight GB10 ranks, one model export, per-rank NVMe and peer assignments across two RoCEv2 rails](docs/assets/topology.svg)

Rank 0 hosts the API and supervisor. The inventory determines the weight server and each node’s pair of interfaces. The diagram shows logical paths. A shared switch can carry both rails.

## Reference measurements

![Cold and NVMe replay times for matching 8K, 32K and 128K inputs after an engine restart](docs/assets/restart.svg)

The earlier eight-node installation restored 130,560 of 131,072 prompt tokens after restart. The [measurement notes](docs/benchmarks.md) cover the prefill threshold, the mixed-load trade-off and the limits of the data.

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
| [patches](patches/) | Four ordered diffs and two runtime modules for the eight-rank port |
| [scheduler](scheduler/) | Adaptive mixed prefill and decode policy |
| [scripts/assemble.py](scripts/assemble.py) | Verify inputs, apply local and upstream patches, check final file digests |
| [scripts/cluster.py](scripts/cluster.py) · [worker.py](scripts/worker.py) | Deployment, NFS mounts, health checks and all-rank watchdog |
| [bench](bench/) · [tests](tests/) | Streaming metrics, API regression probes and offline tests |
| [docs/sources.md](docs/sources.md) | Origins, pinned revisions, modification boundaries and terms |

## Validation

[CPU checks](.github/workflows/ci.yml) run offline tests under Python 3.10, 3.12 and 3.14. A separate job fetches one digest-locked source file and compiles the verbs library without a GPU. See [how to run the checks locally](docs/benchmarks.md#run-the-checks).

## License and credits

Project contributions are available under the [Apache License 2.0](LICENSE). Model weights and base image layers are separate downloads.

Built on [vLLM](https://github.com/vllm-project/vllm), [TonyD v3](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark/commit/04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3) and [Tech2wild weights](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix), with four [willyb23 serving patches](https://huggingface.co/willyb23/GLM-5.4-MXFP4-FP8-Dense/tree/40993f58825ca28a4af7cdde5cd03ff66da981c9/serve/patches). See [NOTICE](NOTICE) for attribution. Check model and container terms separately.
