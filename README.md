### Experiment 07 | Parallel and GPU Computing

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch" />
  <img src="https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia" />
  <img src="https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia" />
  <img src="https://img.shields.io/badge/Profiler-Perfetto-purple" />
</p>

# GPU Profiling and Memory Transfer Optimization

A CUDA and PyTorch performance study comparing conventional GPU data transfers with pinned-memory asynchronous transfers and stream-based execution.

## Project Snapshot

This experiment investigates how CPU-to-GPU data movement affects application performance. Two implementations of the same GPU workload are compared:

- **Baseline:** Pageable host memory with conventional blocking transfers.
- **Optimized:** Pinned host memory, asynchronous transfers, separate CUDA streams and double buffering.

The objective is to reduce data-transfer overhead while preserving the numerical output of the computation.

| Result | Baseline | Optimized |
|---|---:|---:|
| Total execution time | 81.1 ms | 46.3 ms |
| Average time per batch | 20.271 ms | 11.563 ms |
| H2D transfer time | 40.066 ms | 19.998 ms |
| Matrix multiplication CUDA time | 23.380 ms | 24.724 ms |
| Output checksum | 84025096.0 | 84025096.0 |

**Measured improvement:** 1.75× speedup, with a 42.91% reduction in total execution time.

## The Performance Problem

A GPU cannot process input data until that data is available in its device memory. When the input originates in CPU memory, it must be transferred to GPU memory over the host-to-device (H2D) path.

The transfer process can introduce overhead and limit the time available for computation. This experiment examines that overhead rather than attempting to make the mathematical workload itself faster.

The comparison focuses on three aspects:

- How host memory allocation affects data transfers.
- Whether asynchronous transfers can overlap with GPU computation.
- How CUDA streams and double buffering help organize data movement and execution.

## Implementation Approach

### Baseline execution

The baseline implementation uses ordinary pageable CPU memory. Each batch is transferred to the GPU using a conventional `.to("cuda")` operation, processed, and returned to the CPU.

The operations are performed sequentially, so the transfer and computation stages do not use the separate copy and compute streams introduced in the optimized implementation.

### Optimized execution

The optimized implementation changes the way input data is transferred and scheduled.

- **Pinned host memory:** Input batches are allocated in page-locked memory.
- **Asynchronous transfer:** `non_blocking=True` is used when copying input data to GPU memory.
- **Separate CUDA streams:** A copy stream handles input transfers while a compute stream handles GPU operations.
- **Double buffering:** Two GPU-side buffers allow one buffer to be used for computation while the other can receive the next batch.
- **CUDA events:** Events coordinate the copy and compute streams and help prevent a buffer from being reused before its previous computation is complete.

The optimization targets the movement and scheduling of data, not a different mathematical computation.

## Workload Profile

Both implementations execute the same synthetic matrix-processing workload.

| Parameter | Configuration |
|---|---|
| Matrix dimensions | 16384 × 1024 |
| Data type | float32 |
| Repetitions per batch | 3 |
| Number of batches processed | 4 |
| Size of one input batch | 64 MiB |
| Total input data | 256 MiB |
| Weight matrix | 1024 × 1024 |

For each batch, the program performs:

1. Matrix multiplication with a fixed weight matrix.
2. ReLU activation.
3. Element-wise multiplication by 0.5.
4. Addition of 1.0.
5. Repetition of the operation sequence three times.
6. Row-wise summation to produce the output.

The same workload is used in both execution modes so that the performance comparison focuses on the memory-transfer strategy.

## Benchmark Results

The measured execution time decreased from 81.1 ms in the baseline implementation to 46.3 ms in the optimized implementation.

| Performance metric | Measured change |
|---|---:|
| Execution speedup | 1.75× |
| Total execution-time reduction | 42.91% |
| H2D transfer-time reduction | 50.09% |

### Execution Time Comparison

![Baseline vs Optimized GPU Execution Time](comparison_graph.png)

### Interpreting the Results

The optimized implementation reduced the overall execution time even though matrix multiplication itself did not become faster.

The profiler recorded matrix multiplication CUDA time of 23.380 ms for the baseline and 24.724 ms for the optimized version. In contrast, H2D transfer time decreased from 40.066 ms to 19.998 ms.

This indicates that the main performance improvement came from the optimized data-transfer path and execution scheduling, rather than faster arithmetic operations.

Both implementations produced the same checksum:

`84025096.0`

This confirms that the measured optimization preserved the output for the tested workload.

## GPU Profiling and Trace Analysis

PyTorch Profiler was used to capture CPU and CUDA activity, including operation timings, memory activity and GPU execution details.

The profiler exports Chrome-format trace files that can be inspected using [Perfetto UI](https://ui.perfetto.dev/).

| Trace file | Description |
|---|---|
| `trace_baseline.json` | Baseline execution trace |
| `trace_optimized.json` | Optimized execution trace |

The traces provide a way to inspect the execution timeline beyond the final timing measurements.

### Baseline Timeline

![Baseline execution timeline in Perfetto](screenshots/perfetto_baseline.png.jpeg)

The baseline timeline provides a closer look at the recorded operations and data-transfer activity during execution.

## Environment

The experiment was conducted using the following environment:

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 16 GB |
| Operating system | Windows |
| Python | 3.12 |
| PyTorch | 2.14.1+cu130 |
| CUDA Toolkit | 13.4 |
| Profiling | PyTorch Profiler |
| Trace visualization | Perfetto |
| Graph generation | Matplotlib and NumPy |

## Repository Contents

```text
GPU-Profiling-and-Memory-Optimization-Exp-7/
│
├── gpu_workload.py
├── graph.py
├── capture.ps1
├── comparison_graph.png
│
├── trace_baseline.json
├── trace_optimized.json
│
├── screenshots/
│   ├── baseline.png
│   ├── optimized.png
│   ├── gpu_info.png
│   ├── cuda_version.png
│   ├── torch_info.png
│   └── perfetto_baseline.png.jpeg
│
└── README.md
```

### Main files

- `gpu_workload.py` — Implements the baseline and optimized GPU workloads and supports profiler trace generation.
- `graph.py` — Generates the baseline-versus-optimized execution-time comparison graph.
- `capture.ps1` — Captures the active application window and saves the screenshot in the screenshots directory.
- `trace_baseline.json` and `trace_optimized.json` — Store the profiler traces for both execution modes.
- `screenshots/` — Contains the captured environment, execution and profiling evidence.

## Running the Workload

A compatible NVIDIA GPU environment with CUDA-enabled PyTorch is required.

Install the additional graph dependencies:

```bash
pip install matplotlib numpy
```

Run the baseline workload with profiling:

```bash
python gpu_workload.py --mode baseline --profile
```

Run the optimized workload with profiling:

```bash
python gpu_workload.py --mode optimized --profile
```

Generate the comparison graph:

```bash
python graph.py
```

The profiling commands generate the corresponding trace JSON files. The graph script generates `comparison_graph.png`.

**Implementation note:** The current Python implementation creates four host batches using a fixed `count=4`. Although the command-line interface accepts a `--batches` argument, that argument does not currently control the number of batches created.

## Key Takeaways

This experiment demonstrates that GPU performance depends not only on the computational workload but also on how efficiently data reaches the GPU.

The comparison highlights the practical value of pinned host memory, asynchronous transfers, CUDA streams and double buffering. It also demonstrates how profiling tools can help identify performance bottlenecks and explain why an optimization improves overall execution time.

The measured result is a 1.75× speedup with identical output checksums across the two implementations.