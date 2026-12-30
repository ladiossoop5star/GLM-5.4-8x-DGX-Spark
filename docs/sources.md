# Rebuilding the inference stack

[The source lock](../config/sources.lock.json) records the ARM64 base image, SHA-256 of every input the patcher reads, and expected output hashes. [The weight lock](../config/weights.lock.json) records the exact Hugging Face revision, filenames, sizes and original Git blob or LFS identifiers.

| Source | Pinned reference | Scope |
| --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | `vllm/vllm-openai@sha256:81ec2fad27c37c86ad0cc6bec1ba667d84a249eb837cbdc22ea6066a323138a4` | ARM64 Day-0 image reporting `0.1.dev26450+g3f71d086c` |
| [vLLM Marlin sources](https://github.com/vllm-project/vllm/tree/f7cfc345b990792972fa1fbde2c08fbc2e52ae18/csrc/quantization/marlin) | `f7cfc345b990792972fa1fbde2c08fbc2e52ae18` | Six compiler inputs for the SM121a INT8 projection, including the scalar type header |
| [TonyD v3](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark/commit/04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3) | `04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3` | Eleven overlay modules, four-rank RoCE code and single-copy design |
| [willyb23 serving patches](https://huggingface.co/willyb23/GLM-5.4-MXFP4-FP8-Dense/tree/40993f58825ca28a4af7cdde5cd03ff66da981c9/serve/patches) | `40993f58825ca28a4af7cdde5cd03ff66da981c9` | Serving patches 0029, 0030, 0031 and 0033 only |
| [Tech2wild Int4-Int8Mix](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix/tree/a0afe7bf2c781b9e3e24c71e64c0567ef3a92432) | `a0afe7bf2c781b9e3e24c71e64c0567ef3a92432` | INT4 routed experts, INT8 projections and MTP, retained BF16 tensors |
| [Z.ai GLM-5.4-BF16](https://huggingface.co/zai-org/GLM-5.4-BF16) | Model ancestry | Original model and native MTP. No separate BF16 download. |
| [CosmicRaisins](https://github.com/CosmicRaisins/glm-5.2-gb10) | [Inherited notices](../licenses/NOTICE-CosmicRaisins) | SM12x kernel lineage through the four-node project |

The public Git history did not establish an exact buildable commit for all native extensions in the ARM64 image. The reproducibility boundary is the OCI digest. The separately pinned Marlin files come from the [vLLM PR 77220](https://github.com/vllm-project/vllm/pull/77220) source snapshot. That revision identifies only those six compiler inputs.

[HyperFlare speculation](https://github.com/ciprianveg/gb10-hyperflare/blob/d11f612e886dbeca1d94ac49389c0f2374a855dd/helios/src/scheduler/speculation.rs) and the [GLM index layout in hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes/blob/d26b37ab4b4f602905a3297703b22435f5eccb05/hyperflare_recipes/recipes/glm54/stack.py) informed the experiments. The build retains the Tech2wild checkpoint and vLLM execution path. It imports no HyperFlare runtime or weights.

## Assembly order

1. `scripts/assemble.py` downloads only the locked source files and extracts 23 stock inputs from the pinned image. It verifies SHA-256 before patching. A failing digest stops the build.
2. [Eight ranks](../patches/01-eight-ranks.patch) expands rank masks, peer count, slot strides and reduce-scatter partitions. [Dual rail](../patches/02-dual-rail-fp8.patch) assigns peer pairs to two interfaces, changes the ABI, checks sequence numbers and limits the SM12x cache format to FP8 DS MLA. The NVFP4 module remains dormant.
3. [Prefill and index selection](../patches/03-prefill-indexer.patch) connects the first and repeated attention paths to [gather54](../patches/gather54.py). [select54](../patches/select54.py) distributes full candidate rows across ranks. The final selector still sees all candidates for each row.
4. [Configurable fabric](../patches/04-configurable-fabric.patch) passes both local HCA names and the validated GID index from the launcher through Python to the C++ verbs library. The new entry point is `roce_dual_create`. The tensor layouts and peer assignment stay the same.
5. [Prefill and QKV](../patches/05-prefill-and-qkv.patch) adjusts the sparse MLA cache policy, connects [compact exchange](../patches/hfx_index.py) and [full-batch merging](../patches/long8.py), and dispatches [short projection](../patches/stripe54.py). [Marlin stripes](../patches/06-marlin-stripes.patch) modifies a separate copy of the pinned Marlin template. The compiler stage checks the modified unit against a separate hash and compiles it for SM121a.
6. Apply the four serving patches in order. 0029 splits residual and Q/KV work, with offload and draft-pipeline dependencies removed. 0030 retains reusable answer and tail KV. 0031 reuses tokenization for matching text and salt. 0033 ports local-disk prompt restoration to the Day-0 runner signature. DraftCut and replicated-weight splitting are disabled.
7. Verify 41 Python outputs, the CUDA translation unit and headers, the transport C++ source and three local scheduler files. The [Dockerfile](../Dockerfile) compiles the verbs library and packages the modules into the image. Original installations applied part of this tree as read-only bind mounts. A single image simplifies worker distribution.
8. `scripts/verify_image.py` checks the installed modules, scheduler policy, Marlin argument guards and verbs library ABI. Worker checks compare root filesystem layer IDs across Docker storage backends.

## Upstream terms

Read [NOTICE](../NOTICE), [the inherited notices](../licenses/) and the [Apache 2.0 license text](../licenses/Apache-2.0.txt). The upstream notices describe historical projects and retain their original scope. Review the [Tech2wild license](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix/blob/a0afe7bf2c781b9e3e24c71e64c0567ef3a92432/LICENSE) and [base model terms](https://huggingface.co/zai-org/GLM-5.4-BF16) separately. No model weights or base container layers are distributed here. The [root Apache License 2.0](../LICENSE) applies to this project’s contributions. Upstream components retain their respective terms.
