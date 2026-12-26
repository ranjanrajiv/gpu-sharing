# The wake-up cost after long idle gaps

Both full matrices found the API's tail latency *worse* when it ran alone (E1) than next to
the batch job (E3). The slow requests were always the ones sent after the intermittent
schedule's longest quiet gaps, 19 s and 23 s. This document traces that cost to its cause in
the NVIDIA driver, and measures a fix.

**In short:**
- While a process submits work, the CUDA driver holds a request to boost the GPU's
  performance state.
- About **15.5 s** after the process's last GPU work, a background CUDA thread clears that
  boost.
- The process's next submission re-requests it through a **blocking driver call**,
  `NV2080_CTRL_CMD_PERF_BOOST`. That call delays the request by about **8–15 ms** when the GPU
  has dropped to a low power state, and **3–8 ms** when another process keeps it busy.
- The GPU work itself runs at normal speed.
- A **keep-warm** thread that submits a tiny kernel every 5 s keeps the boost in place and
  removes the cost. With the API alone, it cuts API P95 from 11.1 to 2.1 ms, for about 2 W of
  extra average power.

All measurements below are from 2026-12-23, on the project's RTX 3060 with driver 580.196.07,
the SM clock locked at 1695 MHz and the CPU governor set to `performance`.

## 1. The symptom

In the second matrix, E1's requests split cleanly by the gap before them (`results.md`, §4.1):

| | Requests | Host-timed GPU work, median | CUDA-event time, median |
|---|---|---|---|
| E1, gap ≤ 12 s | 75 | 1.15 ms | 1.14 ms |
| E1, gap ≥ 19 s | 27 | **10.50 ms** | 1.12 ms |
| E3, gap ≤ 12 s | 75 | 2.24 ms | 2.22 ms |
| E3, gap ≥ 19 s | 27 | **6.02 ms** | 2.12 ms |

The host timer brackets the inference with synchronization. CUDA events time the same work
on the GPU, starting only when the GPU reaches it. So after a long gap, the extra time is spent
**before the work reaches the GPU**.

The idle GPU did drop to P-state 5, with an 810 MHz memory clock instead of 7301 MHz. But
E3's memory clock never dropped, and its requests slowed down too. So the low clock alone
couldn't be the cause.

## 2. Tools

Two diagnostics, built with the project:

- **`build/wake_probe`** (`src/tools/wake_probe.cpp`) loads MobileNetV3-Small on its own CUDA
  stream. It then repeats, in a shuffled order:
  1. sleep for a chosen idle gap;
  2. sample the GPU's P-state and clocks through NVML;
  3. time one batch-1 request layer by layer.

  The layers it times:
  - **launch:** CPU time until the forward pass has been launched;
  - **total:** launch to completion, on the host clock;
  - **GPU:** the same work timed by CUDA events.

  In half the trials, two trivial steps run first: an *empty round trip* (record one CUDA event
  and wait for it) and a *tiny kernel*. Whichever step runs first absorbs any wake-up cost.
  `--keep-warm-ms` adds a keep-warm thread.
- **`build/librm_ioctl_logger.so`** (`src/tools/rm_ioctl_logger.cpp`) is an `LD_PRELOAD`
  library. It wraps `ioctl()` and logs every NVIDIA resource-manager control call
  (`NV_ESC_RM_CONTROL`) slower than 1 ms, with its command ID. It also logs every
  performance-boost call, with the boost's flags and duration decoded.

```bash
build/wake_probe --gaps 4,8,12,14,15,16,17,18,20,25 --repetitions 2 --output alone.csv
LD_PRELOAD=build/librm_ioctl_logger.so build/wake_probe --gaps 2,20 --output spy.csv 2> driver.log
```

Neither tool is used in measured runs.

## 3. What the investigation found

### 3.1 The cost is in launching, and any first operation pays it

A first probe, API alone, three trials per gap and mode:

| Gap | P-state before | Launch, forward first | Total, forward first | GPU time | Empty round trip, when first |
|---|---|---|---|---|---|
| 2 s | P2 | 1.1 ms | 1.1 ms | 1.0 ms | 0.1 ms |
| 10 s | P2 | 1.1 ms | 1.1 ms | 1.0 ms | 0.1 ms |
| 20 s | **P5** | **13.5–14.2 ms** | 13.5–14.2 ms | 1.0–1.1 ms | **12.7–15.3 ms** |

- **The time is spent launching.** After a 20 s gap, the CPU needed about 14 ms just to launch
  the forward pass. The GPU then ran it in the usual 1.1 ms.
- **The model has nothing to do with it.** When an empty round trip ran first, *it* took
  13–15 ms, and the forward pass after it was normal. So the cost sits below LibTorch, in the
  CUDA driver or the GPU.

With a `batch_process` running alongside, the GPU stayed in P2 throughout. Even so, after a
20 s gap the launch took 3.7–8.2 ms, and the empty round trip 7.3–9.2 ms. So the cost isn't
only the GPU leaving a low power state: something tied to the idle process goes cold too.

### 3.2 The waiting thread is inside one driver call

`strace` on the probe showed a clear pattern:
- **After every 20 s gap:** the first submission made exactly one `ioctl` to the NVIDIA driver
  (`NV_ESC_RM_CONTROL` on `/dev/nvidiactl`). It blocked for 8.8–14.7 ms.
- **After 2 s gaps:** the thread made no system call at all. CUDA submits work from user space,
  without entering the kernel.

The ioctl logger identified the call as command **`0x2080200a`**. NVIDIA's open-source driver
headers (`ctrl2080perf.h` in `open-gpu-kernel-modules`) name it `NV2080_CTRL_CMD_PERF_BOOST`:
"boost P-State up one level or to the highest for a limited duration". Its parameters are a
flags word and a duration in seconds.

### 3.3 CUDA holds a boost, drops it after 15.5 s, and re-requests it on demand

Every boost call the logger recorded was one of two kinds:

| Thread | Flags | Meaning | Duration field | Time taken |
|---|---|---|---|---|
| the submitting thread | `0x12` | CUDA, boost to maximum | infinite (`0xffffffff`) | 2.5–10.8 ms |
| a background CUDA thread | `0x10` | CUDA, clear the boost | 0 | about 0.4 ms |

The sequence:
1. A process submits work. The CUDA driver requests "boost to maximum, until cleared."
2. **About 15.5 s after the process's last GPU work**, a background thread clears the boost.
   The two intervals logged were 16.0 s and 15.5 s.
3. With no boost held, an idle GPU falls to P5 within a couple of seconds.
4. The next submission re-requests the boost before its work is queued. That request is
   synchronous: the thread waits while the driver handles it, raising the P-state if needed.

Boosts are tracked per client, so each process holds its own. That explains E3: the batch job
keeps the GPU in P2, but the idle API process has lost *its* boost and must ask again. The
request is cheaper when no clock change is needed, but it isn't free.

### 3.4 The threshold is sharp

The threshold sweep, API alone, with gaps from 4 to 25 s. Each gap had 4 trials (2 per
mode). "Extra time" is the first step's excess over its usual time:

| Gap | Extra time on the first operation | P-state before |
|---|---|---|
| 4–15 s | 0.0–0.2 ms | P2 |
| 16 s | 2.6–2.9 ms | P2 |
| 17 s | 8.1–8.4 ms | P2 |
| 18–25 s | 7.8–10.9 ms | P5 |

The edge at about 15.5 s is the driver's boost-hold timer. Requests just past it (16 s) pay
less, because the GPU hasn't yet dropped its clocks when the boost is re-requested.

### 3.5 Keep-warm prevents it

The same probe, with a keep-warm thread submitting a tiny kernel every 5 s on another stream:

| Gap | Without keep-warm | With keep-warm |
|---|---|---|
| 2–10 s | about 1.1 ms | about 1.1 ms |
| 20 s | 9.1–9.3 ms (P5) | **1.01–1.10 ms** (P2) |
| 25 s | 9.3–9.4 ms (P5) | **1.02–1.13 ms** (P2) |

In the keep-warm run, the driver requested the boost once, at startup, and never cleared it.

## 4. Keep-warm in the API server

`api_server` now has the same mechanism, off by default:

- **`api.keep_warm_interval_ms`** (or `--keep-warm-ms`): after warm-up, an
  `inference::GpuKeepWarm` thread submits a tiny kernel on its own CUDA stream at that
  interval. Requests never queue behind a tick, or a tick behind a request.
- The value must be 0 (off) or 1–15000 ms, below the driver's ~15.5 s hold.
- The server records `keep_warm_interval_ms`, `keep_warm_ticks` and any `keep_warm_error` in
  its summary's metadata.
- **`E1_kw` and `E3_kw`** are E1 and E3 with keep-warm every 5 s. A test checks that each
  matches its twin in every other resolved setting.

### 4.1 Results

All four experiments ran in one session, 3 × 300 s each (`results/keepwarm`):

| | E1 | E1_kw | E3 | E3_kw |
|---|---|---|---|---|
| API P50 | 1.85 ms | 1.88 ms | 3.24 ms | 2.80 ms |
| **API P95** | **11.1 ms** | **2.14 ms** | **8.23 ms** | **3.88 ms** |
| Pooled P95 (105 requests) | 10.6 ms | 2.10 ms | 7.34 ms | 3.95 ms |
| Median after a gap > 15 s | 10.3 ms | **1.77 ms** | 6.34 ms | **2.76 ms** |
| Worst after a gap > 15 s | 15.4 ms | 2.04 ms | 10.9 ms | 3.96 ms |
| Mean GPU power | 34.8 W | 37.0 W | 114.1 W | 114.0 W |
| Batch throughput | — | — | 582 img/s | 584 img/s |
| Keep-warm ticks per run | 0 | 60 | 0 | 61 |

- **The long-gap penalty is gone.** Requests after long gaps are now as fast as any other.
  API P95 fell 5× with the API alone and 2× next to the batch job.
- **E1 is now a sound baseline.** Alone, the API is faster than shared (P95 2.1 against
  3.9 ms), so the slowdown ratio is about 1.8. Without keep-warm it came out at 0.74 (0.68 in
  matrix 2), which can't be read as a real slowdown.
- **It costs very little:**
  - With the API alone, average power rose about 2 W (34.8 to 37.0 W). The GPU stays in P2
    instead of sinking to P5 during long gaps; in matrix 2's E1, idle P2 drew 36.9 W against
    25.6 W in P5. So a service that sits idle for long stretches would pay up to about 11 W.
  - With the batch job running, there was no measurable power cost and no throughput cost.

## 5. What this means

- **For this project:**
  - The E1 baseline in both matrices was distorted by this driver behaviour, not by the GPU's
    clocks or the host CPU. Threat 2 in `threats_to_validity.md` has its explanation.
  - Ratios against E1 in the two matrices understate the cost of sharing. E1_kw is the better
    baseline.
- **For any sparse, latency-sensitive GPU service:**
  - The first request after about 15 s of quiet pays a driver round trip, whatever the
    hardware is doing.
  - A tiny periodic kernel is a cheap fix. A periodic NVML query is not: the 1 Hz telemetry in
    every run didn't prevent the cost.
- **Locking clocks doesn't help:**
  - The SM clock was locked throughout these measurements.
  - Locking the memory clock wouldn't stop the per-process boost request, which costs 3–8 ms
    even when the GPU is already in P2.

## 6. Limits

- **One setup:** one GPU model, one driver (580.196.07) and the CUDA 12.6 runtime bundled with
  LibTorch 2.7.1. The boost protocol is internal to NVIDIA's driver; other drivers may use
  other timers, or none.
- **The threshold is measured, not documented:** 15.5 s comes from two logged clear calls and
  the sweep's sharp edge between 15 and 16 s.
- **The diagnostics perturb a little.** `strace` and the preload library add overhead to each
  driver call. The probe's own NVML samples bracket each trial. The comparisons above use runs
  without `strace`, and the server results use neither diagnostic.
- **Small samples:** each probe point has 3–4 trials, and the server comparison 27 long-gap
  requests per experiment. The effects (8–15 ms against about 1 ms) are far larger than the
  spread.
- **Keep-warm under MPS** wasn't measured. It should behave the same, since the boost is
  requested per client, but that is untested.
