# GPU Sharing & Latency Engineering for Mixed Batch and Real-Time ML Inference

**C++14 · CUDA · LibTorch · CUDA MPS · NVML · SQLite · CMake · GoogleTest**

What happens when a throughput-hungry batch job and a latency-sensitive inference API share
one GPU? This project measures it. A ResNet-50 batch job and a MobileNetV3 HTTP inference API
run as separate processes on one NVIDIA RTX 3060. Over 100 controlled runs compare the ways to
share the card, and two server-side improvements came out of the results.

> **About this repository:** it's a showcase of the design, results and investigations. The
> source code is private and available on request: I'm happy to walk through it.
> References in the documents to source files, scripts or other documents point to the private
> repository.

![System architecture](docs/figures/article/architecture.png)

## Highlights

- **Architected a multi-process testbed.**
  - An experiment coordinator runs the tenant processes, a load generator and an NVML
    telemetry sampler through a reproducible lifecycle, with POSIX signal-safe cleanup.
  - LibTorch is isolated behind a C++17 wrapper with a C++14-clean interface.
- **Designed the inference server for predictable latency:**
  - a bounded GPU worker pool and request queue, with HTTP 429 backpressure;
  - RAII-managed CUDA, NVML and SQLite resources;
  - cross-process GPU-memory admission control through a transactional SQLite (WAL) registry.
- **Ran a 108-run matrix comparing time-slicing with CUDA MPS.**
  - Time-slicing kept API P95 under 10 ms with no throughput loss; uncapped MPS made it about
    12× worse.
  - Dynamic request batching raised the sustainable request rate 6.7× (300 → 2,000 req/s) and
    cut burst P95 latency 4–9×.
- **Root-caused a 10 ms cold-request penalty to the NVIDIA driver's idle power management.**
  A custom `LD_PRELOAD` ioctl tracer found the cause, and a keep-warm kernel fixed it (idle
  P95 5× lower).

## Key results

### Four ways to share one GPU

![API latency and batch throughput for each sharing mode](docs/figures/article/sharing.png)

| Sharing mode | API P95 | Batch throughput vs. alone |
|---|---|---|
| Time-slicing (the default) | 9.4 ms | ×1.00 |
| CUDA MPS, no caps | 110.7 ms | ×1.06 |
| CUDA MPS, 70% / 30% caps | 4.9 ms | ×0.82 |
| CUDA MPS, 50% / 50% caps | 4.7 ms | ×0.68 |

Time-slicing is the best overall for light, intermittent API traffic. Uncapped MPS lets the
batch job fill every SM, so the API's small kernels wait behind it layer after layer. Caps
fix that, but the reserved share sits idle when the API is quiet.

### Bursts and dynamic batching

![Burst latency with and without dynamic batching](docs/figures/article/bursts.png)

With one GPU worker, a burst of requests is served one at a time, and most of the latency is
queueing. Serving everything already queued in one inference call cut burst P95 from 579 to
156 ms (10 at once) and from 1,901 to 201 ms (40 at once). It doesn't wait for more requests,
so a lone request is served as before.

### Sustainable request rate

![Rate sweep with and without batching](docs/figures/article/rate_sweep.png)

With the batch job running, the API sustained 300 requests/s unbatched and 2,000 requests/s
batched. Each request also cost the batch job 5.6× less throughput.

### The slow first request after a quiet spell

![Latency against the idle gap before each request](docs/figures/article/idle_gpu.png)

The API alone was *slower* at the tail than next to the batch job. The slow requests were
the ones after gaps of 19 s or more, and GPU-side timing showed the kernels ran at normal
speed.
- **The tools:** a layered timing probe and an ioctl tracer.
- **The cause:** they traced the delay to one blocking driver call. The CUDA driver drops its
  per-process performance boost about 15.5 s after the last GPU work, and the next request
  must re-request it.
- **The fix:** a tiny kernel every 5 s cut API-alone P95 from 11.1 to 2.1 ms, for about 2 W.

## Method

- **Controlled conditions:** locked GPU SM clock, CPU `performance` governor, TF32 off, a
  seed per repetition. Every run records its configuration, versions and host state.
- **Repetition:** 3 × 300 s per experiment, reporting medians with min–max ranges and pooled
  percentiles.
- **Layered timing:** each request is timed at the client, in the server, in the queue, on
  the host around the GPU work, and with CUDA events on the GPU, so slow requests can be
  attributed.
- **Threats to validity:** documented, with what was fixed, what remains and how much each
  could matter.

## Documents

| Document | Contents |
|---|---|
| [Article](docs/article.md) | The story for a general engineering audience (about 9 minutes) |
| [Overview](docs/overview.md) | The project from first principles: the question, GPU sharing, measurement, first results |
| [Architecture](docs/architecture.md) | Processes, modules, component design, cross-cutting concerns, design decisions |
| [Results](docs/results.md) | Full results of the experiment matrix, answers to the research questions, recommendations |
| [Wake-up cost](docs/wake_up_cost.md) | The driver investigation and the keep-warm fix |
| [Threats to validity](docs/threats_to_validity.md) | What could bias the results, and what was done about it |
| [Lessons](docs/lessons.md) | The whole project taught in nine lessons, with check-yourself questions |

"The spec" in these documents is the project's specification: two tenants on one RTX 3060,
the experiment matrix E1–E9, and the questions the results must answer.

## Environment

NVIDIA GeForce RTX 3060 (12 GB), driver 580.196.07, Ubuntu 24.04, LibTorch 2.7.1 (CUDA 12.6),
GCC 13.3, CMake 3.28.
