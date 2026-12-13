# GPU Profiling and Memory Transfer Optimization using CUDA and PyTorch

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows)

![Performance Comparison](comparison_graph.png)

## 1. Introduction

GPU performance depends not only on computational power but also on how efficiently data is transferred between CPU memory and GPU memory.

When a GPU processes data stored in CPU memory, the data must first be transferred to GPU memory through the Host-to-Device (H2D) transfer process. Inefficient memory transfers can increase execution time and leave GPU resources underutilized.

This project investigates GPU performance optimization using CUDA and PyTorch. It compares a baseline implementation using pageable host memory with an optimized implementation using pinned memory, asynchronous transfers, CUDA streams and double buffering.

The experiment uses PyTorch Profiler and Perfetto to analyze execution behavior and measure performance improvements.

## 2. Aim

To analyze GPU execution performance and optimize host-to-device memory transfers using pinned memory, asynchronous data transfers and CUDA streams, while maintaining identical computational results.

## 3. Objectives

- Understand GPU profiling and memory transfer operations.
- Study the difference between pageable and pinned host memory.
- Implement asynchronous host-to-device transfers.
- Use CUDA streams to separate memory transfers and computation.
- Apply double buffering to improve data processing efficiency.
- Analyze GPU execution using PyTorch Profiler and Perfetto.
- Compare baseline and optimized execution times.
- Verify computational correctness using output checksums.

## 4. Hardware and Software Requirements

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| Operating System | Windows |
| Python | 3.12 |
| PyTorch | 2.14.1+cu130 |
| CUDA Toolkit | 13.4 |
| Visualization | Matplotlib, NumPy |
| Profiling | PyTorch Profiler |
| Trace Analysis | Perfetto |

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation of the GPU workload |
| PyTorch | Tensor operations and GPU computation |
| CUDA | GPU execution and memory management |
| Pinned Memory | Efficient host-to-device data transfer |
| CUDA Streams | Overlapping memory transfers and computation |
| CUDA Events | Synchronization between GPU operations |
| PyTorch Profiler | Performance measurement and trace generation |
| Perfetto | GPU execution timeline analysis |
| Matplotlib | Performance comparison graph |

## 6. Theoretical Background

### 6.1 GPU Profiling

GPU profiling is the process of analyzing how a GPU program uses computational resources. It helps identify execution time, memory transfer overhead, kernel execution and synchronization delays.

PyTorch Profiler is used to collect CPU and CUDA activity and generate execution traces.

### 6.2 Host-to-Device Transfer

Host-to-Device transfer refers to moving data from CPU RAM to GPU VRAM.

The transfer takes place over the PCIe interface. If data movement becomes a bottleneck, GPU computation may be delayed while waiting for input data.

### 6.3 Pageable Memory

Pageable memory is the normal memory allocated by the CPU.

- Memory pages can be moved by the operating system.
- CUDA may need an intermediate pinned staging buffer for transfers.
- Data transfer can introduce additional overhead.

The baseline implementation uses pageable memory.

### 6.4 Pinned Memory

Pinned memory, also called page-locked memory, is memory that remains locked in physical RAM.

- It avoids the additional pageable-memory staging step.
- It supports efficient DMA transfers.
- It enables effective asynchronous host-to-device transfers.

The optimized implementation uses pinned memory through PyTorch's `pin_memory()` functionality.

### 6.5 Asynchronous Memory Transfer

Asynchronous transfer allows the CPU to continue executing while data transfer is scheduled on the GPU.

PyTorch supports this through `non_blocking=True`.

When used with pinned host memory, it allows transfers to be performed without requiring the CPU to wait for each copy to finish.

### 6.6 CUDA Streams

A CUDA stream is an ordered sequence of GPU operations.

Operations within the same stream execute in order. Different streams can execute concurrently when hardware resources and dependencies permit.

This experiment uses:
- Copy Stream: Handles host-to-device transfers.
- Compute Stream: Handles GPU computation.

CUDA events are used to maintain correct execution order.

### 6.7 Double Buffering

Double buffering uses two GPU memory buffers instead of a single buffer.

While one buffer is being used for computation, the next batch can be transferred into the other buffer, subject to synchronization dependencies.

This helps overlap data movement and computation, reducing unnecessary waiting.

## 7. Experimental Methodology

The experiment compares two implementations using the same computational workload.

### Workload Configuration

| Parameter | Value |
|---|---|
| Matrix dimensions | 16384 × 1024 |
| Data type | float32 |
| Repetitions per batch | 3 |
| Actual number of batches | 4 |
| Size per batch | 64 MiB |
| Total input data | 256 MiB |

### Experimental Steps

1. Initialize the GPU and create a fixed weight matrix.
2. Generate four input batches, each containing a 16384 × 1024 matrix.
3. Perform GPU warm-up to reduce startup overhead.
4. Execute the baseline implementation using pageable memory.
5. Execute the optimized implementation using pinned memory.
6. Apply asynchronous transfers through a dedicated copy stream.
7. Use a separate compute stream for matrix operations.
8. Implement double buffering and CUDA event synchronization.
9. Measure total execution time using Python's performance timer.
10. Collect profiling information using PyTorch Profiler.
11. Export execution traces in Chrome Trace JSON format.
12. Analyze the execution timeline using Perfetto.
13. Compare execution times and verify output checksums.

## 8. Baseline and Optimized Implementations

### Baseline Approach

The baseline implementation uses normal pageable host memory.

Processing sequence:

1. Transfer input data from CPU memory to GPU memory.
2. Perform matrix multiplication and element-wise operations.
3. Transfer the result back to CPU memory.
4. Repeat the process for all four batches.

Characteristics:
- Pageable host memory.
- Blocking memory transfers.
- Default CUDA stream.
- Sequential transfer and computation.

### Optimized Approach

The optimized implementation uses pinned memory and asynchronous transfers.

Processing sequence:

1. Allocate pinned host memory for input batches.
2. Create two GPU-side buffers.
3. Create separate copy and compute streams.
4. Transfer data asynchronously using `non_blocking=True`.
5. Synchronize operations using CUDA events.
6. Perform computation while allowing subsequent transfers to overlap where possible.
7. Copy results asynchronously into pinned output memory.

Characteristics:
- Pinned host memory.
- Asynchronous H2D transfers.
- Separate CUDA streams.
- Double buffering.
- CUDA event synchronization.

## 9. Performance Results

The following results were obtained from the completed experiment.

### Baseline vs Optimized Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Host memory | Pageable | Pinned |
| Total execution time | 81.1 ms | 46.3 ms |
| Time per batch | 20.271 ms | 11.563 ms |
| H2D transfer time | 40.066 ms | 19.998 ms |
| Matrix multiplication time | 23.380 ms | 24.724 ms |
| Number of batches | 4 | 4 |
| Output checksum | 84025096.0 | 84025096.0 |

### Performance Improvement

| Metric | Result |
|---|---:|
| Overall speedup | **1.75×** |
| Execution time reduction | **42.91%** |
| H2D transfer reduction | **50.09%** |

The optimized implementation reduced the total execution time from 81.1 ms to 46.3 ms.

The host-to-device transfer time also decreased significantly, demonstrating the benefit of pinned memory and asynchronous transfers.

Both implementations produced the same checksum, confirming that the optimization maintained the computational output.

## 10. Performance Comparison Graph

The following graph represents the measured execution time of both implementations.

![Baseline vs Optimized Performance](comparison_graph.png)

### Graph Observations

- Baseline execution required approximately 81.1 ms.
- Optimized execution required approximately 46.3 ms.
- Overall execution time decreased by 42.91%.
- The optimized implementation achieved a 1.75× speedup.
- Host-to-device transfer time decreased by approximately 50.09%.

Matrix multiplication time remained nearly the same because the underlying computational workload was unchanged.

The improvement primarily came from optimizing data movement and reducing waiting through asynchronous transfers and stream-based execution.

## 11. GPU Profiling and Perfetto Analysis

PyTorch Profiler was used to collect CPU and CUDA execution information.

The profiler generated two trace files:

- `trace_baseline.json`
- `trace_optimized.json`

These traces were opened using the Perfetto web interface.

### Baseline Trace Analysis

![Perfetto Baseline Analysis](screenshots/perfetto_baseline.png.jpeg)

The baseline trace shows:

- Repeated memory transfer operations.
- CPU-side tensor copy operations.
- Host-to-device memory transfers.
- Matrix multiplication and GPU kernel execution.
- Sequential transfer and computation behavior.

### Selected Perfetto Measurements

The following measurements were obtained from a selected timeline region of the baseline trace.

| Metric | Measured Value |
|---|---:|
| Selected operations | 95 |
| Total wall duration (sum) | 74.89 ms |
| Self duration (sum) | 37.63 ms |
| `cudaMemcpyAsync` | 11.57 ms |
| `aten::mm` | 841.6 µs |
| `aten::matmul` | 855.5 µs |

**Note:** These values represent a selected timeline region, not the complete experiment. They should not be directly compared with the total execution times.

### PyTorch Profiler Summary

| Metric | Baseline | Optimized |
|---|---:|---:|
| H2D transfer time | 40.066 ms | 19.998 ms |
| Matrix multiplication CUDA time | 23.380 ms | 24.724 ms |
| Self CUDA time total | 76.246 ms | 58.009 ms |

The profiling results demonstrate that memory transfer optimization reduced the transfer overhead while maintaining similar matrix multiplication performance.

## 12. Screenshots and Experimental Evidence

### GPU Information

![GPU Information](screenshots/gpu_info.png)

### CUDA Toolkit Version

![CUDA Version](screenshots/cuda_version.png)

### PyTorch and CUDA Information

![PyTorch Information](screenshots/torch_info.png)

### Baseline Execution

![Baseline Execution](screenshots/baseline.png)

### Optimized Execution

![Optimized Execution](screenshots/optimized.png)

### Perfetto Baseline Trace

![Perfetto Trace](screenshots/perfetto_baseline.png.jpeg)

## 13. Repository Structure

```text
PGCE-7-GPU-Profiling-Memory-Optimization/
│
├── README.md
│
├── gpu_workload.py
├── graph.py
├── capture.ps1
│
├── comparison_graph.png
│
├── trace_baseline.json
├── trace_optimized.json
│
└── screenshots/
    ├── baseline.png
    ├── optimized.png
    ├── gpu_info.png
    ├── cuda_version.png
    ├── torch_info.png
    └── perfetto_baseline.png.jpeg
```

### File Description

| File | Description |
|---|---|
| `gpu_workload.py` | Implements baseline and optimized GPU workloads and profiling. |
| `graph.py` | Generates the performance comparison graph. |
| `capture.ps1` | Captures screenshots of the active window. |
| `comparison_graph.png` | Visual comparison of execution times. |
| `trace_baseline.json` | Baseline execution trace. |
| `trace_optimized.json` | Optimized execution trace. |
| `screenshots/` | Contains experimental screenshots and profiling evidence. |

## 14. Result

The experiment successfully demonstrated GPU memory transfer optimization using CUDA and PyTorch.

The optimized implementation processed the same four batches in 46.3 ms compared with 81.1 ms for the baseline implementation.

This resulted in:
- 1.75× overall speedup.
- 42.91% reduction in execution time.
- 50.09% reduction in host-to-device transfer time.
- Identical output checksums of 84025096.0.

## 15. Conclusion

This experiment demonstrated how memory transfer optimization can improve GPU workload performance.

The baseline implementation used pageable host memory and sequential blocking transfers. The optimized implementation introduced pinned memory, asynchronous transfers, CUDA streams, CUDA events and double buffering.

Profiling results showed that host-to-device transfer was a significant part of the baseline execution time. By improving the data transfer process and allowing transfer and computation to overlap where possible, the optimized implementation achieved better overall performance without changing the computational results.

Therefore, efficient memory management and data movement are important factors in GPU performance optimization.

## 16. Limitations

- Only four batches were processed in the experiment.
- The `--batches` command-line argument is not currently connected to the actual batch generation, which uses a fixed count of four.
- Performance results depend on the GPU hardware and workload configuration.
- Measurements are based on individual recorded runs.
- Perfetto measurements represent a selected region of the baseline trace rather than the complete execution.

## 17. Learning Outcomes

- Understood GPU profiling and execution analysis.
- Learned the difference between pageable and pinned memory.
- Understood host-to-device memory transfers.
- Implemented asynchronous memory transfers using PyTorch.
- Learned CUDA streams and event synchronization.
- Understood double buffering and transfer-computation overlap.
- Used PyTorch Profiler to analyze GPU operations.
- Used Perfetto to visualize execution traces.
- Compared GPU performance using measured execution times.
- Verified computational correctness using checksums.

## 18. Future Scope

- Experiment with larger workloads and more batches.
- Perform repeated executions to obtain average performance measurements.
- Analyze optimized execution traces in greater detail.
- Explore Nsight Systems and Nsight Compute for advanced GPU profiling.
- Investigate mixed-precision computation.
- Evaluate memory transfer optimization across different GPU architectures.

## 19. References

- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [PyTorch CUDA Semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch Profiler](https://pytorch.org/docs/stable/profiler.html)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA System Management Interface](https://developer.nvidia.com/system-management-interface)
- [Perfetto Trace Viewer](https://ui.perfetto.dev)
- [Matplotlib Documentation](https://matplotlib.org/stable/)