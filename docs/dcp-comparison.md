# Eight GB10 nodes with DCP8 and DCP4

**DCP8 remains the supported configuration.** With the same 39 GB KV budget per node, DCP4 saved 2.92 seconds on a 131,072-token cold prompt and gave up 2,358,592 tokens of shared capacity. Short coding requests decoded faster in the DCP4 trial. Long sessions had mixed results.

These measurements came from a running reference installation on December 30–31, 2026. The [per-case CSV](dcp-comparison.csv) contains 20 matched pairs and one additional DCP4 case. The [earlier five-workload sweep](../README.md#decode-scaling) used a different revision. The public package still needs independent eight-host deployment validation.

## What stayed constant

Both runs used the same eight GB10 nodes, two RoCEv2 ports per node, the Tech2wild INT4/INT8 checkpoint, vLLM 0.1.dev26450+g3f71d086c, TP8, PP1, MTP2, FP8 DS MLA, 8,192-token prefill chunks, decode CUDA graphs, a 1,000,000-token context limit and a 16-sequence scheduler. The native code retained the active experts and original quantization. Both runs used prefix caching and separate NVMe namespaces.

DCP8 used one eight-rank group. DCP4 used two four-rank groups with separate FP8 page mapping, index packing and a four-rank RoCE communicator. The public launcher still uses DCP8. The trial requires changes beyond a command-line flag. Never reuse an incompatible disk cache layout.

| Resource | DCP8 | DCP4 |
| --- | ---: | ---: |
| Reported shared GPU KV tokens | 5,031,179 | 2,672,587 |
| Effective attention block, tokens | 512 | 256 |
| Spare capacity after five 500,000-token prompts, arithmetic only | 2,531,179 | 172,587 |
| Lowest available memory during the 131,072-token cold case, GiB | 15.26 | 15.84 |
| Estimated RoCE transmit volume per node in that case, GB | 669 | 651 |

Capacity comes from vLLM's group-aware estimate. The five-prompt row excludes growth, alignment and other prefixes. DCP4 did not undergo a five-way 500K load test. RoCE figures use the first and last three-second samples within each request and include both ports. Zero preemptions occurred in the listed cases.

## Coding decode

Each client asked for a Python TTL cache implementation, tests and failure cases. Each generated 256 tokens at temperature 0 with seed 42 and EOS ignored. Throughput counts all clients after the first token of each stream. The table uses the same synthetic inputs across configurations. DCP8 and DCP4 ran at different times.

| Clients | DCP8 tok/s | DCP4 tok/s | DCP4 change | P95 ITL, DCP8 → DCP4 (ms) | MTP acceptance, DCP8 → DCP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, first | 29.03 | 31.92 | +10.0% | 78.33 → 75.63 | 60.87% → 66.97% |
| 1, repeat | 27.64 | 29.95 | +8.4% | 78.72 → 75.16 | 56.67% → 60.78% |
| 2 | 43.84 | 44.67 | +1.9% | 104.18 → 98.97 | 65.09% → 60.34% |
| 4 | 60.75 | 65.00 | +7.0% | 152.53 → 143.81 | 65.46% → 67.32% |
| 8 | — | 93.15 | — | — → 208.43 | — → 66.91% |

The two C1 samples averaged 28.33 and 30.93 tok/s respectively. In the first run, dividing post-first-token time by the number of MTP verification rounds gives 76.4 and 73.3 ms per round. Faster verification and higher draft acceptance both contributed. The C8 figure has no matched DCP8 measurement on this revision.

## Prefill and reuse

Cold throughput divides input tokens by client time to first token (TTFT). Separate salts prevented hits across cold runs. The short rows use the warmed engine with uncached prompts. The CSV also includes initial measurements, which can include first-use overhead.

| Cold input tokens | DCP8 tok/s | DCP4 tok/s | DCP8 TTFT (s) | DCP4 TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| 4,096, first | 1,043.10 | 1,053.67 | 3.93 | 3.89 |
| 4,096, second | 1,059.87 | 1,002.84 | 3.86 | 4.08 |
| 16,384 | 937.13 | 997.47 | 17.48 | 16.43 |
| 32,768 | 981.82 | 983.64 | 33.37 | 33.31 |
| 131,072 | 909.22 | 928.00 | 144.16 | 141.24 |

| Session turn | Input | Actual hits | DCP8 TTFT (s) | DCP4 TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| First extension | 139,264 | 131,072 | 10.107 | 9.403 |
| Another 8K suffix | 139,264 | 131,008 | 9.538 | 10.038 |
| Another 16K suffix | 147,456 | 131,008 | 20.801 | 19.347 |
| Historical code review | 139,200 | 131,008 | 9.080 | 9.319 |
| Replay and recall | 139,264 | 139,200 | 0.431 | 0.688 |

The second 8K suffix required 8,256 new tokens due to block boundaries. The replay required just 64. Neither the replay nor a short suffix predicts the cost of a full cold request.

## Quality and limitations

Both runs passed five basic API checks, all 12 tool turns and all four historical lookups. GPU prefix hit rates after the first tool turn were 99.57% and 99.80%. The first turn had different NVMe residency, so total session time is excluded. Both recovered an approval code from a long log and returned the correct JSON fix for an expiry boundary.

All 24 next-token comparisons agreed on the top choice. The largest lower bound on total variation from the shared top-ten tokens was 0.10724. Probabilities and generated lengths varied. These small checks cannot establish general quality parity. No clean-room rerun of the full context, concurrency or quality suite was performed for this update.
