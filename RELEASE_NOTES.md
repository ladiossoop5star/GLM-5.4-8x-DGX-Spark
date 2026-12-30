# Release notes

## Unreleased · eight-node deployment toolkit

This revision prepares the repository for evaluation. The reference systems continue to use their existing installation. There is no tagged production release.

### December 31, 2026 · DCP8 prefill and short decode

- Use the default GPU L2 load policy on selected FP8 sparse prefill shapes, reduce index transfer bytes and merge complete 8,192-row batches on eligible long prompts.
- Compile a TP8 Marlin projection for three and six rows. The input and weight shapes, original quantization and reduction boundaries remain fixed.
- Include [DCP8 and DCP4 measurements](docs/dcp-comparison.md) and [case data](docs/dcp-comparison.csv). The supported profile keeps DCP8 for the larger GPU KV pool.
- Rebuild the image on ARM64 and distribute it to all ranks. The CUDA projection and the five Python helpers are part of the same update. The API, inventory format and model weights stay unchanged.

### Changes since the initial package

- Added [Apache License 2.0](LICENSE) for project contributions and kept upstream notices separate.
- Added a [logical eight-node network diagram](docs/assets/topology.svg) and [charts of previously measured TTFT and prefill latency](docs/benchmarks.md).
- Added `./glm54 doctor` with a human-readable summary, JSON output and a per-rank failure count. It is safe to run before installation and reports busy-host conditions separately from errors.
- Moved interface names, HCA names and the local RoCEv2 GID index into the inventory. The transport accepts the second HCA at runtime. See [mapping the rails](docs/install.md#map-the-two-rails).
- Added [GitHub Actions](.github/workflows/ci.yml) for Python 3.10, 3.12 and 3.14, offline controller tests, generated figures and a CPU-only native build.

### Compatibility

Existing inventories use the original device defaults until a `fabric` section is supplied. The updated Python adapter calls a new C++ entry point. Use the same revision of the controller and image on all ranks. Rebuild and distribute the image before using this revision on a new installation. Do not mix old and new libraries. The weight revision, FP8 DS MLA layout, active-expert count and MTP depth are unchanged.

### Known limitations

- The new configuration path has passed offline checks. Full installation on a clean eight-host cluster, live RDMA transfers through the new entry point and inference with the updated package remain unverified.
- The transport requires exactly eight ranks, two active RoCEv2 HCAs using port 1 and one common GID slot per host. Rail order must agree across the fabric. The doctor does not validate switch policy, end-to-end routing, sudo privileges or sustained traffic.
- The pinned ARM64 Day-0 container is required for its native extensions. The complete native build cannot be reconstructed from a verified public Git commit.
- Long cold prompts remain expensive. A historical 500K request took 997.24 seconds to first token. The 256-token split helped short increments and showed a small regression on one mixed-load test. See [measurement limits](docs/benchmarks.md#numerical-limits).
- The measured GPU KV pool is shared by all active requests. NVMe restores compatible prompt prefixes. Disk pressure, prompt edits or a missing shard can force recomputation.
- One strict Traditional Chinese name-preservation workload failed. A separate explicitly constrained tool session passed. The [quality notes](docs/benchmarks.md#persistent-prompt-restoration) describe both.
- The head supervisor needs a live session or service manager. A partition can prevent remote cleanup. The API defaults to loopback and ships without authentication.

### Verification scope

The offline suite uses simulated processes for its eight-rank lifecycle. The native check applies pinned patches, compiles the transport and verifies its ABI and input guards without accessing a GPU. These checks make no requests to a running model. Historical measurements come from an earlier installation and do not predict results on a new fabric.
