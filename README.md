# PHOTON: CPU Inference Performance Analysis

An independent performance study of PHOTON, a hierarchical autoregressive language model proposed by Ichikawa et al. The project investigates how hierarchical generation changes the computational cost, memory traffic and hardware bottlenecks of LLM inference on CPUs.

The study combines analytical cost modeling, PyTorch benchmarks and kernel-level microbenchmarks. Both conventional multi-head attention (MHA) and grouped-query attention (GQA) Transformers are included as baselines.

## Key findings

On an Apple M3 CPU, the nominal 600M PHOTON configurations achieved the following speedups over conventional Transformers:

| Baseline | Batch size | Prefill | Decode | Prefill + decode |
|---|---:|---:|---:|---:|
| MHA | 1 | 17.1× | 4.4–4.8× | 9.7–10.2× |
| MHA | 4 | 19.6–19.7× | 8.8–9.7× | 15.4–16.1× |
| GQA (8 KV heads) | 1 | — | 3.5–3.8× | 8.6–9.1× |
| GQA (8 KV heads) | 4 | — | 6.9–7.6× | 13.8–14.3× |

Conditions: 4,096 prompt tokens, 128 generated tokens, FP32, OpenBLAS, four threads. Ranges represent HierGen and RecGen, not statistical confidence intervals.

- **Context-length scaling:** PHOTON's measured batch-1 decode time per token remained nearly constant across prompt lengths of 128–4,096 tokens, while MHA and GQA decode times increased.
- **KV cache reduction:** At 4,096 prompt tokens and 128 generated tokens, the analytical KV cache capacity for RecGen is approximately 1/64 of MHA and 1/16 of GQA8. These are modeled cache sizes, not measured peak memory usage.
- **Matrix-shape-dependent bottleneck:** Effective weight-processing bandwidth dropped from approximately 74 GB/s for GEMV to 25–31 GB/s for skinny GEMM under OpenBLAS. Similar behavior was observed with Apple Accelerate.
- **Performance prediction:** Accounting for matrix shape reduced PHOTON decode speedup prediction errors from +21–106% to −10–+13% relative to MHA, without fitting bandwidth parameters to the model-level benchmarks.

These are inference-cost measurements with random weights, not quality-matched comparisons of trained language models.

## Performance modeling

A single-bandwidth Roofline model estimates decode time as

$$
t_{\mathrm{dec}} = \frac{W + KV}{BW_{\mathrm{dram}}}.
$$

PHOTON reuses weights across multiple token positions within a generation step. Even at batch size one, this changes many matrix-vector operations into skinny matrix-matrix operations. The effective bandwidth of these operations differs substantially from GEMV, making a single bandwidth assumption insufficient.

The shape-aware model instead estimates

$$
t_{\mathrm{dec}} = \sum_r \frac{W_r}{BW_{\mathrm{eff}}(r)} + \frac{KV}{BW_{\mathrm{dram}}},
$$

where $W_r$ is weight traffic associated with matrix multiplications having $r$ input rows, $KV$ is KV cache read traffic, and $BW_{\mathrm{eff}}(r)$ is measured independently using linear-layer microbenchmarks.

| Decode speedup prediction error vs. MHA | Conventional | Shape-aware |
|---|---:|---:|
| PHOTON (all evaluated conditions) | +21% to +106% | −10% to +13% |

The improved model predicts relative speedups more accurately, but still underestimates absolute decode times. The underlying cause of reduced skinny-GEMM bandwidth remains unresolved; cache-sized tiling experiments did not support the hypothesis that additional DRAM traffic from packing was sufficient to explain it.

![Effective memory bandwidth by matrix shape](data/results/fig7_bw_rows.png)

![Measured and predicted inference speedups](data/results/fig4_speedup.png)

## Experimental design

- **Analytical model:** FLOPs, weight traffic and KV cache traffic as functions of batch size and sequence length.
- **Model benchmarks:** Transformer MHA, Transformer GQA8, PHOTON HierGen and PHOTON RecGen, implemented on the same PyTorch backend.
- **Microbenchmarks:** GEMV/GEMM ceilings, matrix-row sweeps, weight tiling and attention kernel comparisons.
- **Baseline validation:** A grouped implementation of decode attention avoids explicit KV expansion in GQA. The grouped path reduced attention execution time by 31–43% relative to PyTorch's `enable_gqa=True` path at context lengths of at least 2,048 in the tested conditions.

### Benchmark environment

| Component | Configuration |
|---|---|
| Hardware | MacBook Air M3, 4 performance + 4 efficiency cores, 16 GB RAM |
| Software | PyTorch 2.11.0, OpenBLAS; Accelerate for additional microbenchmarks |
| Precision | FP32 |
| Batch sizes | 1, 4 |
| Prompt lengths | 128, 512, 2,048, 4,096 (sequence-length sweep) |
| Generation length | 128 (sequence-length sweep) |
| Measurement | Median of three runs; 30-second cooldown before each measurement |
| Measured ceilings | 80.2 GB/s effective memory bandwidth; 417 GFLOP/s GEMM |

OpenBLAS thread counts are controlled through `OPENBLAS_NUM_THREADS` in separate processes rather than relying on `torch.set_num_threads()` alone.

## Repository structure

```text
src/
  cost_model.py   # Analytical FLOP and memory-traffic model
  bench_cpu.py    # CPU model benchmarks and kernel microbenchmarks
  summarize.py    # Aggregation and performance predictions
  roofline.py     # Roofline visualization
  figures.py      # Performance and prediction-error plots
data/results/
  bench_cpu.csv   # Raw model benchmark measurements
  summary_cpu.csv # Aggregated results and predictions
  cost_model.csv  # Analytical cost estimates
  *_cpu.csv       # OpenBLAS microbenchmarks
  *_accelerate.csv # Apple Accelerate microbenchmarks
  env_*.json      # Experimental environment metadata
  roofline_cpu.png
```

## Reproducing the experiments

Requirements: Python, PyTorch >= 2.5, NumPy, pandas and matplotlib.
The reported benchmarks used PyTorch 2.11.0.

### Reproducing the analysis from existing results

The repository includes benchmark measurements, analytical cost estimates,
microbenchmark results and experimental environment metadata in `data/results/`.

To regenerate the analysis and figures without rerunning the benchmarks,
run from the repository root:

```bash
python src/summarize.py
python src/roofline.py
python src/figures.py
```

### Running the CPU benchmarks

Run from the repository root:

```bash
python src/bench_cpu.py --check
python src/bench_cpu.py --ceilings --threads 1 2 4
python src/bench_cpu.py --rows --threads 1 2 4
python src/bench_cpu.py --reps 3 --batches 1 4
python src/bench_cpu.py --reps 3 --batches 1 4 --prompts 128 512 2048 4096 --gen 128
python src/summarize.py
python src/roofline.py
python src/figures.py
```

Additional microbenchmarks are available:

```bash
python src/bench_cpu.py --tiles --threads 4
python src/bench_cpu.py --attn --threads 4
```

Benchmark outputs are written to `data/results/`.
The main benchmark CSV is appended to on each run.
Archive the existing results and use a clean output dataset when running
new benchmarks to avoid mixing measurements from different hardware
configurations or software versions.

The analysis and visualization pipeline currently targets
OpenBLAS benchmark outputs. Apple Accelerate microbenchmark
results are also included for comparison.

## Scope and limitations

This is an independent architecture-level performance investigation, not an official PHOTON implementation or a production inference engine.

- Random weights and fixed generation lengths are used to characterize execution cost. Perplexity, long-context retrieval and generation quality have not been evaluated.
- The analytical model omits activation traffic and several auxiliary operations. RoPE is not implemented in the benchmark, and peak resident memory is not measured.
- The converter output length is assumed to be two, inferred from the parameter count in the original paper; this assumption has not been independently confirmed.
- Full model benchmarks are limited to the tested Apple M3 CPU and FP32 configurations. GPU performance and BF16 performance are not established by these results.

The results characterize inference efficiency but do not establish that hierarchical models can replace GPU-based inference at equivalent model quality.

## References

- Ichikawa et al. (2026). [PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation](https://arxiv.org/abs/2512.20687). ACL 2026.
- Williams, Waterman and Patterson (2009). [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785). Communications of the ACM.
