# The project from first principles

This document explains the project from the ground up: the question it asks, how a GPU is
actually shared between programs, what is measured and why, how the pieces fit together, and
what the results say. The formal requirements are in the specification
(`.claude/CLAUDE.md`). Commands and file formats are in the `README.md`.

## 1. The question

One GPU, two customers ("tenants") with opposite needs:

| | Tenant A: batch | Tenant B: API |
|---|---|---|
| Work | ResNet-50 image classification, 128 images per batch, forever | MobileNetV3-Small, one image per HTTP request |
| Arrivals | continuous; always has more work | a handful of requests, sometimes in bursts |
| Cares about | **throughput**: images per second | **latency**: milliseconds per request, especially the slowest ones |

Sharing one GPU is cheaper than buying two. The question is the price: how much does the
batch job slow the API down, how much does the API cost the batch job, and can the GPU's
sharing settings shift that trade-off?

Everything in the repository exists to answer that question with numbers you can trust.

## 2. How a GPU is shared

### 2.1 What a GPU runs

- **Kernels.** A program gives the GPU work in units called kernels: one convolution, one
  matrix multiply. ResNet-50 at batch 128 is a few hundred large kernels per batch.
  MobileNetV3-Small at batch 1 is a similar number of tiny ones.
- **SMs.** A kernel is split into thread blocks, and the hardware spreads the blocks over
  the GPU's streaming multiprocessors (SMs). The RTX 3060 has **28 SMs**. A block, once
  started, runs to completion; the hardware does not interrupt it.
- **Contexts.** Each process that uses CUDA gets its own *context*: its own address space and
  state on the GPU, like a process on a CPU.
- **Streams.** Within a context, a stream is an ordered queue of kernels. Kernels on different
  streams may run at the same time.

A big ResNet-50 kernel has enough blocks to fill all 28 SMs. A tiny MobileNet kernel at batch
1 uses a fraction of them, and the per-kernel cost is dominated by launching it, not by the
maths. So the API's latency depends on how quickly its many small kernels can get onto the
GPU.

### 2.2 Three ways two processes can share it

**Time-slicing (the default, "MPS off").** Two processes means two contexts, and the GPU runs
one context at a time. It switches between them in time slices, a little like a CPU scheduler.
While the API's slice runs, the API has the whole GPU to itself. The costs are context
switches, and the batch job losing whatever time the API uses.

**MPS (Multi-Process Service, "MPS on").** A daemon merges the clients' work into a single
shared context, so kernels from both processes can run *at the same time* on different SMs.
That sounds strictly better, but there is a catch. With no limits, the batch job's large
kernels occupy every SM. Running blocks are not interrupted, so the API's small kernels have to
wait for SMs to free up, and the batch job keeps queueing more work. MPS can cap each client
with `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`. At 70%, the batch job can use at most about 70% of
the SMs, which leaves room for the API. The cap is a ceiling per client, not a reservation:
caps can add up to more than 100%, and nothing guarantees the API a share.

**MIG (Multi-Instance GPU).** This splits a GPU into hard partitions with their own SMs and
memory. The RTX 3060 does not support it, so it is out of scope.

### 2.3 Memory has no partitions

Neither time-slicing nor MPS isolates GPU memory. If both tenants allocate at once, the second
can run out of memory (OOM) even though each checked first that enough was free: the classic
check-then-act race. The only defence on this card is accounting in software: tenants agree to
reserve memory through a shared registry before allocating (section 4.5). That is an
agreement, not enforcement. A program that ignores the registry can still allocate.

## 3. What is measured, and why

### 3.1 Latency, broken into parts

One API request's life:

```text
client sends ──► server receives ──► waits for a free worker ──► GPU inference ──► response ──► client receives
                 │◄─────────────────────── server_total_ms ───────────────────────►│
                 │◄──── queue_wait_ms ────►│◄─ gpu_execution_elapsed_ms ─►│
│◄─────────────────────────────────────── client_latency_ms ─────────────────────────────────────►│
```

- **`client_latency_ms`** is what a user feels.
- **`server_total_ms`** is the part the server controls.
- **`queue_wait_ms`** grows when requests arrive faster than workers free up.
- **`gpu_execution_elapsed_ms`** is the time around the inference, measured with
  synchronization. Under contention it includes time *waiting for the GPU*, so it is not pure
  kernel time.

Splitting latency this way tells you *where* the time went. A slow request with a long queue
wait points at queueing; a slow request with a long GPU time points at contention on the GPU.

### 3.2 Percentiles, not averages

Users notice the slow requests, so the spec reports P50 (the median), P95, P99 and the
maximum. A P95 of 10 ms means 95% of requests finished within 10 ms. Percentiles need enough
samples to mean something: with 7 requests, the P95 is essentially the slowest request.

### 3.3 Throughput, inside a fixed window

Batch throughput is images completed ÷ seconds. It is counted only for iterations that start
and finish inside the shared measurement window, so warm-up and shutdown don't distort it.

### 3.4 Ratios against baselines

To isolate the effect of sharing, each tenant runs alone first:

- **API slowdown** = API P95 when sharing ÷ API P95 alone (E1). Above 1 means sharing hurt.
- **Batch throughput ratio** = batch throughput when sharing ÷ batch throughput alone (E2).
  Below 1 means sharing hurt.

### 3.5 GPU telemetry

Every second, NVML (NVIDIA's management library) records:

- utilization;
- memory in use, per device and per process;
- power and temperature;
- SM and memory clocks, P-state (the power state), and the reasons the clock is held down.

Clocks turned out to matter (section 7.4).

### 3.6 Repeatability

Every experiment runs 3 times for 300 s each. Results are the median across repetitions with
the min–max range. Random inputs and traffic come from fixed seeds. Every record in every log
carries the same join keys: `experiment_id`, `run_id`, `repetition`, `timestamp_ms` and
`monotonic_ms`. That lets the API's, the batch job's and the GPU's records be lined up on one
timeline.

## 4. The pieces

### 4.1 Process map

```text
                 experiment_coordinator  (one run at a time: start, watch, stop, collect)
       ┌──────────────┬───────────────┼────────────────┬─────────────────────┐
  start_mps.sh   api_server      batch_process   api_load_generator   gpu_metrics_collector
  (MPS only)     HTTP + workers  ResNet-50 loop  sends requests on    NVML samples
                      ▲          (tenant A)      a schedule           every 1 s
                      └────────── HTTP ──────────────┘
                 api_server and batch_process both use the GPU, and both reserve memory
                 in the shared SQLite registry before allocating
```

All of them are separate OS processes, as in a real deployment. Two tenants in one process
would share one CUDA context and would not test real multi-tenancy.

### 4.2 `batch_process` (tenant A)

1. Loads ResNet-50 once. The weights are random: accuracy is irrelevant, and random weights
   cost exactly as much to compute while needing no downloads.
2. Pre-allocates the input on the GPU, so the test measures compute contention rather than
   PCIe copies.
3. Warms up, recording warm-up separately in `warmup.jsonl`.
4. Runs inference in a loop until the time or iteration limit, or a signal.
5. Logs each iteration and why it stopped (`duration_reached`, `signal`, `oom_error`, ...),
   and catches CUDA out-of-memory errors cleanly.

### 4.3 `api_server` (tenant B)

- **Endpoints.** `/health` returns 200 while the process is alive. `/ready` returns 503 until
  the model is loaded and warmed up. `/predict` runs one inference.
- **Bounded queue and workers.** HTTP threads never touch the GPU. They hand requests to a
  bounded queue (`max_queue_size`, 32) served by `max_concurrency` GPU worker threads (1 in
  E1–E8). When the queue is full, the server answers **429** at once instead of letting
  latency grow without limit. That is the honest way to say "overloaded".
- **Dynamic batching (optional).** With `max_batch_size` above 1, a worker that takes a request
  also takes the requests already queued behind it, up to that many, and runs them as one
  inference call. It never waits for more to arrive, so a lone request is served exactly as
  before. Off by default; the batched experiments use 32.
- **Keep-warm (optional).** With `keep_warm_interval_ms` above 0, a background thread runs a
  tiny GPU kernel at that interval, so the CUDA driver never drops its performance boost and
  the first request after a quiet spell isn't delayed (section 7, lesson 4). Off by default;
  `E1_kw` and `E3_kw` use 5 s.
- **One engine per worker.** Each worker has its own engine and CUDA stream, warmed up on that
  worker's own thread, because PyTorch creates some CUDA handles per thread.
- **Every request is logged** with its timing breakdown, whatever its status.

### 4.4 `api_load_generator` (the traffic)

- **Intermittent.** Requests at 0, 2, 3, 15, 17, 40 and 41 s, repeating every 60 s: a quiet
  service with small clusters.
- **Burst.** 10 simultaneous requests every 30 s (40 in `E7_burst40`).
- **Poisson.** Random arrivals at a set average rate, for the rate sweep.

It is **open loop**: each request goes out at its scheduled time whether or not earlier ones
have returned. A closed-loop client waits for each reply before sending the next, so a slow
server would quietly slow down its own traffic and hide its queueing.

### 4.5 The memory admission registry

Before allocating, each tenant reserves its expected memory in a SQLite database shared by all
processes. The reservation is one exclusive transaction. It succeeds only if:

- the tenant's total stays within its budget (batch 7000 MB, API 2000 MB), and
- the request fits within the free VRAM, minus a 1500 MB safety reserve, minus what other
  tenants have reserved but not yet allocated.

The second condition closes the check-then-act race from section 2.3. Reservations are
released automatically when a process exits (an RAII object in C++). If a process crashes, its
reservation is detected as stale, using its PID and start time, and cleaned up. The default
requests are measured peaks plus about 30%: 2500 MB for batch 128 (peak 1896 MB) and 512 MB
for the API (peak 200 MB).

### 4.6 MPS scripts

- **`start_mps.sh`** starts the daemon as the normal user, never with sudo, and verifies it
  works before an experiment relies on it:
  - the utilities exist and the directories are private;
  - a test client attaches and completes;
  - the thread limit really works, by timing a matrix multiply at 100% and at 50%. On this
    card 50% gives 14 of 28 SMs and 0.56× the speed.
- **Attachment check.** A client with the wrong pipe directory *silently runs without MPS*, so
  the coordinator also checks the daemon's log to confirm that both tenants actually attached.
- **`stop_mps.sh`** stops the daemon only after its clients have gone, or forcibly after a
  failure.

### 4.7 `experiment_coordinator`

Every run follows the same steps, so runs are comparable:

1. **Baseline.** Record the GPU state, and refuse to start if another CUDA process, an MPS
   daemon, a live memory reservation or a process holding the API port is found.
2. **MPS.** Start it and run the pre-flight checks, if the experiment uses MPS.
3. **API.** Start `api_server` and wait for `/ready`.
4. **Batch.** Start `batch_process` and wait for warm-up to finish.
5. **Measure.** Start the load generator and the GPU collector together, and record a common
   start marker.
6. **Tear down.** Stop the workloads (SIGTERM, then SIGKILL after 30 s), then MPS, then check
   the registry.
7. **Analyse.** Compute the run's metrics and the sustainable-rate verdict, and write
   `run_summary.json`.

Ctrl-C at any point tears everything down cleanly. Children run in their own process groups,
so nothing is left behind.

### 4.8 `make_report.py`

Reads all the summaries and raw logs and writes:

- **`report.md`:** the tables, the ratios, the latency breakdown, the burst analysis, and
  answers to the spec's questions where the numbers settle them.
- **7 figures.**
- **`report_data.json`:** the same numbers, machine-readable.

## 5. The experiments

| ID | Tenants | Sharing | What it isolates |
|---|---|---|---|
| E1 | API only | time-slicing | API baseline |
| E2 | batch only | time-slicing | batch baseline |
| E3 | both | time-slicing | the cost of sharing, by default |
| E4 | both | MPS, no caps | does running kernels concurrently help? |
| E5 | both | MPS, batch ≤ 70%, API ≤ 30% | asymmetric caps |
| E6 | both | MPS, 50% / 50% | symmetric caps |
| E7 | both, bursts of 10 | MPS, no caps | worst-case arrivals |
| E7_burst40 | both, bursts of 40 | MPS, no caps | bursts larger than the queue: rejections |
| E7_db, E7_burst40_db | as E7 and E7_burst40 | MPS, no caps | the same bursts with dynamic batching |
| E1_kw, E3_kw | as E1 and E3 | time-slicing | the same, with keep-warm in the API |
| E8 | both | time-slicing | batch size 32 / 64 / 128 / 256: does a heavier batch job hurt more? |
| E9 | both | time-slicing | 1 / 2 / 4 API workers |
| rate sweep | both, Poisson | time-slicing | the highest request rate the API can sustain |
| batched rate sweep | both, Poisson | time-slicing | the same, with dynamic batching |

A rate is **sustainable** if, over the window:

- the client P95 stays at or under 100 ms;
- at most 1% of requests fail;
- no CUDA out-of-memory error occurs;
- the queue isn't steadily growing.

## 6. C++14, with one exception

The spec requires C++14 for compatibility. Modern LibTorch headers refuse to compile below
C++17. The project therefore keeps everything C++14 except one small library, `gmt_inference`,
which wraps LibTorch behind a C++14-clean interface. CMake fails the build if anything else
tries to raise its standard.

## 7. What building it taught us

Several problems only showed up in measurement. Each would have silently corrupted results:

1. **The 5-connection backlog.** cpp-httplib's compiled-in TCP listen backlog is 5. In a burst
   of 40, the kernel dropped the extra connections, and TCP retried them 1 s and 3 s later. The
   burst arrived spread over 2 s, so the queue never filled and no 429 ever appeared. The
   server now raises the backlog to 1024, and a test fails if it falls back to 5.
2. **Two servers on one port.** cpp-httplib sets `SO_REUSEPORT`, which lets a *second* server
   bind the same port while the first is still running. The kernel then splits traffic between
   them, so a leftover server could quietly take part of an experiment's requests. The server
   now uses `SO_REUSEADDR`, which a running server blocks.
3. **Silent MPS fallback.** A misconfigured client runs without MPS and gives no error. An "MPS"
   run could have been time-slicing all along, so attachment is now verified.
4. **The idle baseline is not the best case.** The API alone (E1) is *slower* at the tail
   than the API next to a busy batch job. The first matrix blamed the idle GPU's lower clock.
   The second matrix locked the clock and the effect stayed. The slow requests are the ones
   after the schedule's longest quiet gaps (19 and 23 s), and the extra time, about 9 ms, is
   spent before the work reaches the GPU: the kernels themselves take their usual 1.1 ms.
   The cause turned out to be the CUDA driver: it holds a performance boost while a process
   works, drops it about 15.5 s after the process's last GPU work, and re-requests it on the
   next submission with a blocking driver call. A tiny kernel every 5 s (keep-warm) keeps the
   boost and cuts the API-alone P95 from 11 to 2 ms (`docs/wake_up_cost.md`). Slowdown ratios
   below 1.0 are real effects to explain, not errors.
5. **First-request warm-up.** Warming a worker's model on a different thread left about 40 ms
   of CUDA setup in the first real request. Each worker now warms up on its own thread.

## 8. Results, explained from first principles

These numbers come from the second full matrix, run on 2026-12-22 and 23 on a tuned host: the
SM clock locked at 1695 MHz and the CPU governor set to `performance`. Every experiment step
was repeated 3 times with a 300 s window, giving 108 runs, all of which completed. Each value
is the median of the 3 repetitions. The full analysis, the answers to the spec's questions,
how far each result can be trusted, and the first matrix's numbers for comparison are in
[`results.md`](results.md).

| | Condition | API P50 / P95 ms | Batch img/s | Batch vs alone |
|---|---|---|---|---|
| E1 | API alone | 1.9 / 13.9 | — | — |
| E2 | batch alone | — | 548 | 1.00 |
| E3 | time-slicing | 3.3 / 9.4 | 546 | 1.00 |
| E4 | MPS, no caps | **64.6 / 110.7** | 583 | 1.06 |
| E5 | MPS 70/30 | 2.5 / 4.9 | 447 | 0.82 |
| E6 | MPS 50/50 | 1.9 / 4.7 | 373 | 0.68 |
| E7 | MPS no caps, bursts | 317 / **579** | 585 | 1.07 |

The locked clock is below the card's boost clock, so batch throughput is about 6% lower than
in the first matrix. In exchange, no run was throttled, and every run used the same clock.

**Time-slicing (E3) treats both tenants well.** The API gets whole-GPU time slices, so its
kernels never wait for SMs held by the batch job. Sharing costs it about 1.5 ms of GPU time
per request at the median. The batch job doesn't notice (1.00×), because 35 requests in 5
minutes use well under 1% of the GPU's time.

The API's tail is even *better* than when it runs alone (E1). That comes from a driver
wake-up cost on the first request after a long quiet gap (section 7, lesson 4), which the busy
batch job partly hides. With keep-warm removing it, the API alone has a P95 of 2.1 ms against
3.9 ms shared.

**Uncapped MPS (E4) is the worst setup for the API.** This is section 2.2's catch in action.
The batch job's kernels fill all 28 SMs, running blocks aren't interrupted, and the API's
kernels wait for space. Queue wait is only 0.07 ms on average. Almost all of the 71 ms mean is
time on the GPU, for a model that takes about 1.1 ms on an idle GPU. The batch job gains about
6%, though one of the three runs showed no gain.

**Caps (E5, E6) restore the API, and the batch job pays for it.** Capping the batch job at
70% or 50% leaves SMs free, so the API's kernels start immediately. API P95 falls to under
5 ms, the best of any shared run. The batch job loses 18% or 32% of its throughput.

That is less than the cap suggests, because ResNet-50 doesn't scale perfectly with SMs. The
first matrix also gave the capped runs a thermal advantage. Here every run had the same clock,
and the losses came out the same, so the price of a cap is not a heat effect.

This is the trade-off the project set out to quantify: **you can buy API latency with batch
throughput, but only by capping the batch job, and time-slicing already gives the API good
latency for free.**

**Bursts (E7) are a queueing problem.** One worker serves requests one at a time. Under
uncapped MPS each takes about 50 ms, so the k-th request of a simultaneous burst of 10 waits
about (k − 1) × 50 ms. The measured worst per burst was a median of 577 ms, of which 521 ms
was queue wait.
- **Bursts of 10** fit in the 32-slot queue, so none was rejected.
- **Bursts of 40** don't fit: 7 of every 40 were rejected with 429 (17.5%), and the rest took
  up to 1.9 s.

**Dynamic batching turns a queue into one call.** With batching on, the worker takes the
first request of a burst alone. While it runs, the rest queue up, and the next call serves
them all together.
- **Bursts of 10:** the worst request fell from 577 to 156 ms.
- **Bursts of 40:** the worst request fell from 1,901 to 201 ms, and rejections fell to 8%.
- **The batch job** didn't notice either way (585 img/s).

**The rate sweep follows queueing theory.** A single worker with service time S can handle at
most 1/S requests per second. Under time-slicing, one request takes about 2.9 ms on the GPU,
so the limit is about 350 req/s. With the batch job running, the sweep passed every step up to
**300 req/s**:
- P95 rose from about 4 ms at low rates to 15 ms at 250 req/s and 32 ms at 300 req/s, as the
  queue built up.
- It **failed at 350 req/s**: the 32-slot queue filled, and 1.9% of requests got a 429.

Latency climbs steeply as the arrival rate approaches 1/S, which is the shape queueing theory
predicts.

**Batching raises the limit about sevenfold.** A call for 12 requests takes about 7.4 ms
instead of 12 × 2.9 ms, so S per request shrinks as traffic grows. The batched sweep passed up
to **2,000 req/s** with P95 at 17 ms. It failed at 2,250 req/s, when the queue overflowed in
one of three runs while P95 was still only 23 ms. The limit is now the queue's size, not the
GPU.

Each request also costs the batch job GPU time:
- **Without batching**, about one MobileNet inference per request: batch throughput fell from
  584 to 439 img/s between 1 and 300 req/s.
- **With batching**, about a sixth of that: from 461 to 315 img/s between 300 and 2,000 req/s.

**Batch size and API workers (E8, E9) barely matter at this load.** From batch 32 to batch
256, batch throughput rises only 6%, and API P95 stays between 5 and 9 ms. Batch 256 peaks at
3.5 GB, and no run came near the card's 12 GB. Extra API workers have nothing to absorb when
requests rarely overlap.

## 9. What this prototype does not claim

- **No isolation.** MPS caps and the memory registry are limits and accounting, not security
  or hard partitions.
- **No guarantees.** It measures latency; it does not guarantee it.
- **One GPU, one machine.** No Kubernetes, MIG, multi-GPU or distributed inference.
- **Random-weight models.** Valid for cost and timing; meaningless for accuracy.

## 10. Glossary

| Term | Meaning |
|---|---|
| Admission control | Deciding up front whether to accept work (memory reservations, the 429 queue limit) instead of failing later |
| Context | A process's state on the GPU; separate contexts are time-sliced |
| Kernel | One function launched on the GPU |
| MPS | Multi-Process Service; merges clients into one context so their kernels can run concurrently |
| NVML | NVIDIA's library for reading GPU telemetry |
| Open loop | Traffic sent on a fixed schedule, regardless of replies |
| P95 | The latency that 95% of requests beat |
| P-state | The GPU's power and performance state (P0 fastest, P8 idle) |
| SM | Streaming multiprocessor; the RTX 3060 has 28 |
| Tenant | One of the workloads sharing the GPU |
| Time-slicing | The default sharing: the GPU alternates between contexts |
| Warm-up | Untimed runs at startup that absorb one-off costs (CUDA setup, memory allocation) |
