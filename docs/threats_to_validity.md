# Threats to validity

This document lists what could make the experiment's numbers mean something other than what
their names say. For each threat it records the evidence, which way it pushes the results, how
much it matters, and what would remove it. It was written while the first full matrix was
running, before its results were interpreted, so that the conclusions are judged against
known weaknesses rather than explained away afterwards.

The statuses below were updated after the second full matrix (2026-12-22 and 23, 108 runs),
which ran with the host tuning, a seed per repetition, true FP32 and `E7_burst40`. Its results
are in [`results.md`](results.md).

Severity means the threat's likely effect on the project's conclusions:
- **High:** could change a conclusion.
- **Medium:** could change a number enough to matter in a close comparison.
- **Low:** worth knowing; unlikely to change anything.

## Summary

| # | Threat | Pushes results toward | Severity | Status |
|---|---|---|---|---|
| 1 | Thermal throttling differs between conditions | capped MPS runs look slightly better | Medium | **fixed in matrix 2:** SM clock locked at 1695 MHz; no throttling in any of 108 runs |
| 2 | The idle API baseline (E1) runs slower | API slowdown ratios understated (even below 1) | High | **explained and fixed:** the CUDA driver's performance boost lapses after ~15.5 s idle; keep-warm (`E1_kw`) removes the cost |
| 3 | The desktop shares the GPU | extra noise; slight bias against every run | Medium | recorded at the start of each run, not controlled; still present in matrix 2 (about 0.2 GB) |
| 4 | Host CPU power management and unpinned threads | noise in API latency; E1 slower | Medium | governor fixed in matrix 2; threads still unpinned; ruled out as the cause of threat 2 |
| 5 | Other activity on the host during runs | noise in API latency | Medium | not recorded |
| 6 | Few requests per intermittent run | P95 ≈ second-slowest, P99 ≈ slowest request | High for P99, medium for P95 | inherent in the spec's profile; pooled percentiles in matrix 2 agree with per-run medians within 1.5 ms |
| 7 | Fixed seeds: identical traffic in every repetition | spread across repetitions understated | Medium | fixed: seeds vary per repetition (Poisson traffic and inputs); used in matrix 2 |
| 8 | Fixed run order, short cooldown | order and heat effects mixed with conditions | Medium | not controlled |
| 9 | "fp32" convolutions may run as TF32 | none measured | Low | fixed: the engine disables TF32; first matrix checked; matrix 2 ran true FP32 |
| 10 | Unoptimized TorchScript, random weights, synthetic input | absolute numbers unlike production | Low for comparisons | by design |
| 11 | `gpu_execution_elapsed_ms` includes waiting | misread as kernel time | Low if read correctly | documented |
| 12 | "GPU utilization 100%" doesn't mean saturated SMs | overstated saturation | Low | documented here |
| 13 | 1 Hz telemetry misses short events | spikes and transients invisible | Low | the per-request clock sample helps |
| 14 | Per-process memory under MPS is unreliable | memory comparisons across MPS modes | Low | use device-level memory |
| 15 | Sweeps run with MPS off | rate, batch-size and worker results don't carry over to MPS | High, for generalising | open decision; both sweeps in matrix 2 ran with MPS off |
| 16 | E7's burst (10) is smaller than the queue (32) | no 429s are possible in E7 | Medium, for spec §13 Q4 | fixed: `E7_burst40` rejected 17.5% of requests in matrix 2 |
| 17 | Client and server share one host, over loopback | client latency includes the client's CPU scheduling | Low | inherent |
| 18 | One GPU, one driver, one machine | limits generalisation | Medium | out of scope |

## A. The GPU's own state

### 1. Thermal throttling differs between conditions

**Evidence.** The first 27 runs of the full matrix (from `gpu_metrics.csv`; share of 1 Hz
samples whose clock-event reasons include `sw_thermal_slowdown`):

| Runs | Thermal slowdown | Temperature | Mean SM clock |
|---|---|---|---|
| E1 (API only) | 0% | 48–52 °C | 1533–1603 MHz |
| E2, E3, E4, E7, E8 (batch uncapped) | 62–90% | 62–86 °C | 1789–1809 MHz |
| E5, E6 (batch capped by MPS) | 0% | 73–82 °C | 1846–1852 MHz |

The GPU spends most of every uncapped run at its thermal limit, about 85 °C. A capped batch job
uses fewer SMs, draws less power, stays below the limit, and runs about **3% faster clocks**.

**Effect:**
- **E5 and E6** get a small clock advantage. Their batch-throughput loss is slightly
  *understated*, and their API latency slightly flattered.
- **Uncapped conditions:** differences of a few percent between E2, E3, E4 and E7 (594 / 588 /
  594 / 599 img/s in the development data) are within thermal noise and should not be read as
  effects.
- **The large results** (E5/E6 losing 21–33% of batch throughput; E4's 6× API slowdown) are far
  bigger than this.

**Remedies, in order of strength:**
- Lock the SM clock below the throttle point (`nvidia-smi -lgc`, needs root), so every
  condition runs at the same clock.
- Improve case cooling.
- At minimum, report the clock and throttling share next to each result. The data is already
  recorded.

**Status.** `scripts/host_tuning.sh apply` locks the SM clock (default 1695 MHz, below the
throttled average of about 1795 MHz) and records the lock in `/run/gmt-host-tuning.json`. Every
run's baseline records that state, the report's Setup table shows it, and
`--require-host-tuning` refuses to run without it. It needs root, so it takes effect from the
next matrix. A pilot should confirm that `sw_thermal_slowdown` no longer appears at that clock.

**Matrix 2: fixed.** Every run held 1695 MHz. No sample in any of the 108 runs showed a
throttling reason, and the hottest runs peaked at 79 °C. Capped and uncapped runs now run at
the same clock. The capped runs' batch losses came out the same as in the first matrix (×0.82
and ×0.68, against ×0.81 and ×0.68), so the thermal bias was small.

### 2. The idle API baseline (E1) runs slower

**Evidence.**
- E1's mean SM clock is 1533–1603 MHz, against about 1790–1850 MHz whenever the batch job runs.
- In the development data, E1's P95 (13.8 ms) was *higher* than E3's (7.3 ms) with the batch job
  running.
- `docs/clock_investigation.md` ruled out GPU idle down-clocking as the main cause: the P-state
  stays P2 while a context is open. Lower boost clocks and host CPU power saving (threat 4)
  remain.

**Effect.** This is the most important threat. Every API slowdown ratio in spec §7.4 divides
by E1, so a slow baseline understates every slowdown, and can turn a real cost into a ratio
below 1. Comparisons *between* shared conditions (E3 against E4, E5, E6) are not affected,
because none of them uses E1.

**Remedies:**
- Lock GPU clocks (as in threat 1).
- Run E1 with the `performance` CPU governor, or with the API's worker thread pinned to a P-core.
- Add a "warm baseline": E1 with a light, constant GPU load that keeps clocks up, reported next
  to the plain E1.
- In the meantime, base conclusions on comparisons between the shared conditions, and report the
  E1 ratios with this caveat.

**Status.** The clock lock and the `performance` governor (threats 1 and 4) are now available
through `scripts/host_tuning.sh`. With the SM clock locked and a CUDA context open, E1 should no
longer clock down between requests. The next matrix will show how much of the E1 gap this
removes.

**Matrix 2: the gap remains, and it is not a clock effect.**
- E1's median improved a lot: P50 1.9 ms, against 4.8 ms in the first matrix.
- Its tail didn't: P95 was 13.9 ms, against 9.4 ms for E3 with the batch job running.
- The slow requests are always those sent after the intermittent schedule's longest gaps,
  19 s and 23 s. After gaps of 12 s or less, nothing is slow.
- After a long gap, the host-timed GPU execution takes 10.5 ms at the median in E1 (6.0 ms in
  E3), but the CUDA-event time stays at its usual 1.1 ms (2.1 ms in E3). The extra time is
  spent *before* the work reaches the GPU.
- The idle GPU does drop to P-state 5, with an 810 MHz memory clock, in 117 of E1's 900
  samples. But E3's memory clock never drops, and its requests slow down too. So the memory
  clock is not the cause either.

**Explained after matrix 2** ([`wake_up_cost.md`](wake_up_cost.md)).
- While a process submits work, the CUDA driver holds a performance boost on the GPU.
- About 15.5 s after the process's last GPU work, a background CUDA thread clears it, and an
  idle GPU drops to P5.
- The next submission re-requests the boost (`NV2080_CTRL_CMD_PERF_BOOST`) through a blocking
  driver call. That call costs 8–15 ms when the GPU must leave P5, and 3–8 ms when another
  process keeps it in P2, because boosts are tracked per process.

The `wake_probe` tool and an ioctl logger traced the delay to that call, and an idle-gap sweep
found a sharp threshold between 15 and 16 s.

**Fixed with keep-warm.** `api.keep_warm_interval_ms` runs a tiny kernel every few seconds so
the boost never lapses. In a session of 3 × 300 s each:
- E1_kw's API P95 was 2.1 ms, against 11.1 ms for E1 in the same session;
- the API alone is now faster than shared (E3_kw, 3.9 ms), as a baseline should be;
- average power rose about 2 W.

**Remaining effect.** The ratios against E1 in both full matrices are still distorted; use
E1_kw as the baseline in future runs.

### 3. The desktop shares the GPU

**Evidence.** During the matrix, `nvidia-smi` lists graphics processes on the same GPU: Xorg
(185 MiB), Firefox (157 MiB), VS Code (91 MiB), gnome-shell (33 MiB), Nautilus (18 MiB) and
another 12 MiB. That is about 500 MiB in total (`docs/environment.md` recorded about 717 MiB
earlier).

**Effect:**
- Graphics work is time-sliced with the CUDA contexts, so screen redraws, browser animation or
  scrolling add unscheduled interruptions, mostly to latency.
- The memory is visible to NVML, so it is counted correctly in admission headroom, but it is not
  constant.
- The effect is probably small while the desktop is idle, and larger while someone uses it.

**Remedies:**
- Run the matrix headless: switch to a text console and stop the display manager.
- Or use a second GPU for the display.
- At minimum, avoid using the desktop during runs. Each run's baseline does record the GPU
  state, desktop included, at its start.

## B. The host

### 4. Host CPU power management and unpinned threads

**Evidence.** The CPU is an i7-13700F with 8 P-cores and 8 E-cores. It runs `intel_pstate`
with the `powersave` governor and `balance_performance` EPP; each run's metadata records this
policy. No thread is pinned to a core.

**Effect.** MobileNet at batch 1 is limited by how fast the CPU can launch kernels
(`docs/gpu_cuda_cpu.md`, section 4). Two things can slow the launch thread:
- **Ramp-up:** a CPU that has dropped to low frequency between requests ramps up slowly.
- **Core type:** a launch thread scheduled on an E-core is slower.

Both add noise, and both plausibly make E1 slower, since nothing keeps the CPU busy then.

**Remedies:**
- Run with the `performance` governor (needs root).
- Pin the API workers and the batch loop to P-cores (`taskset`, or affinity set in code).
- Record the governor as an experimental condition, as `docs/clock_investigation.md` suggests.

**Status.** `scripts/host_tuning.sh` sets every CPU to `performance` and restores the saved
governors afterwards. Every run's baseline records all CPUs' governors, and the
`--require-host-tuning` check fails if any CPU isn't on `performance`. Threads are still unpinned.

**Matrix 2.** Every run had the `performance` governor. The host was ruled out as the cause of
the wake-up cost in threat 2: the delay is spent inside one NVIDIA driver call
([`wake_up_cost.md`](wake_up_cost.md)).

### 5. Other activity on the host during runs

**Effect.** Anything else running on the host competes for CPU and memory bandwidth, and can
use the GPU through the desktop: editing, browsing, builds, or the tooling used to watch the
run. Rebuilding the project mid-matrix would be worse still: it replaces the binaries and
changes the code under test between runs.

**Remedies:**
- Keep the host idle during matrix runs, and never rebuild during one.
- A future run could sample host CPU load alongside the GPU metrics to make this visible.

### 17. Client and server share one host, over loopback

**Effect.** `client_latency_ms` includes the load generator's own scheduling and the loopback
network. Both are small (client and network overhead was 0.45–0.9 ms per request in the
development data, and 3.5 ms in E7's bursts), but they share the CPU with everything else (threats 4 and 5). At high
request rates in the rate sweep, the generator's sender threads add CPU load of their own.

**Remedy.** Compare `server_total_ms` alongside client latency. The report's latency breakdown
already separates the two.

## C. Statistics and design

### 6. Few requests per intermittent run

**Evidence.** The intermittent profile sends 35 requests in 300 s, 7 per minute. With linear
interpolation:
- **P95** of 35 values falls between the 33rd and 34th smallest: essentially the second-slowest
  request.
- **P99** falls between the 34th and the slowest: essentially the maximum.

**Effect.**
- One unlucky request moves P95. P99 is a single sample, not a tail estimate.
- With 3 repetitions, the median of three such values is still fragile.
- E7 (10 bursts of 10, so 100 requests per run) and the rate sweep (thousands of requests per
  step) are much better off.

**Remedies:**
- Read P95 for E1–E6 as an indicator, and don't report P99 there as a tail estimate.
- Add pooled percentiles over all repetitions (105 requests) next to the per-repetition medians.
- Or run more repetitions or longer windows.

**Status.** The report now has a "Pooled client latency" table: one distribution per experiment
across all its repetitions, with the tail rank behind each percentile. For E1–E6, P95 then rests
on the 6th-slowest of 105 requests instead of about the 2nd of 35. On the first matrix the
pooled P95 and P99 agree with the per-run medians within about 0.5 ms for E1, E3, E4, E5 and E7.
E6 is the exception: pooled P95 8.8 ms against a median of 7.6, and pooled P99 11.7 ms against
8.4. One slow request in one repetition moves E6's per-run figures a lot, which shows how loose
they are.

In matrix 2, the pooled values agree with the per-run medians within about 1.5 ms for E1–E6
(for example E1 pooled P95 14.5 ms against a median of 13.9, E6 4.9 against 4.7).

### 7. Fixed seeds: identical traffic in every repetition

**Evidence.**
- Every repetition uses `seed: 42`, so the traffic is the same in every repetition.
- The intermittent and burst profiles are deterministic anyway.
- For Poisson traffic, `std::exponential_distribution` turns the same random draws into gaps
  divided by the rate. So each rate-sweep step replays *the same arrival pattern*, compressed in
  time.

**Effect.**
- Repetitions differ only by system noise, not by traffic, so their spread understates the real
  variability.
- A cluster of close arrivals in the seed-42 pattern appears in every step and every repetition.
- This is good for controlled comparison and bad for generalisation.

**Remedy.** Vary the seed per repetition (for example `seed + repetition`), keeping it fixed
across conditions, so conditions still see the same traffic in matched repetitions.

**Status: fixed.** With `experiment.vary_seed_per_repetition: true` (the default), repetition N
uses `seed + (N − 1)` for the batch, API and load-generator seeds. Each run's
`resolved_config.json` records its seed. Matched repetitions of different conditions still share
a seed. Within one repetition the rate-sweep steps still replay one pattern at different
speeds, but each repetition now has its own pattern. The intermittent and burst schedules are
fixed by the spec, so for those experiments only the synthetic inputs change.

### 8. Fixed run order, short cooldown

**Evidence.**
- The matrix always runs E1, E2, …, E9 and then the rate sweep, with repetitions back to back.
- There are 10 s between repetitions.
- E1 runs first, on a cold GPU. Everything after E2 starts hot (threat 1).

**Effect.** Anything that drifts over the hours (temperature, background activity, desktop use)
is mixed up with the experiment's conditions.

**Remedies:**
- Interleave the repetitions (E1 rep 1, E2 rep 1, …, then rep 2), or randomise the order.
- Use a longer cooldown, or wait until the temperature is stable before each run.

### 15. Sweeps run with MPS off

**Effect.** E8, E9 and the rate sweep use E3's conditions (time-slicing). Their conclusions,
such as the sustainable rate (about 300 req/s in the probe) or whether batch size matters,
describe time-slicing only. Under uncapped MPS, where E4 shows about 60 ms GPU time per
request, the sustainable rate would be far lower.

**Remedy.** Decide which sharing mode the sweeps should represent. This was raised in PR #6 and
is still open. Ideally, repeat the rate sweep under the most promising MPS setting.

**Matrix 2.** Both sweeps, with and without dynamic batching, ran with MPS off. Their
sustainable rates (300 and 2,000 req/s) describe time-slicing only.

### 16. E7's burst (10) is smaller than the queue (32)

**Effect.** With one worker and 32 queue slots, a burst of 10 can never be rejected, so E7
cannot show a 429. Spec §13 Q4 asks whether bursts cause latency spikes *or* rejections. E7
answers only the first half. Rejections do appear in the rate sweep, at 400 req/s in the probe.

**Remedy.** Add an E7 variant with a burst larger than `max_queue_size + max_concurrency`
(for example 40), or with a smaller queue.

**Status: fixed.** `E7_burst40` is E7 with bursts of 40, and it is part of the default matrix.
A short pilot (2 × 40 s) rejected 7 requests in every burst, matching 40 − (1 running + 32
queued). Accepted requests waited up to about 1.8 s. The report shows E7 and `E7_burst40` side
by side.

**Matrix 2.** `E7_burst40` rejected 210 of 1,200 requests (17.5%, 7 per burst), and the worst
accepted request per burst took 1.9 s at the median. With dynamic batching (`E7_burst40_db`),
rejections fell to 8.0%.

### 18. One GPU, one driver, one machine

**Effect.** All results come from one RTX 3060 with driver 580.196.07, on one host. Time-slice
lengths, MPS scheduling and boost behaviour are not publicly specified by NVIDIA and can change
between GPUs, drivers and cooling setups. Data-centre GPUs add MIG and different MPS behaviour.

**Remedy.** Present the results as measurements of this setup. The *mechanisms*, such as blocks
not being interrupted and caps trading throughput for latency, generalise better than the
numbers.

## D. Workload realism

### 9. "fp32" convolutions may run as TF32

**Evidence.** PyTorch's default `cudnn.allow_tf32` is True on this install. The engine used for
the first full matrix (2026-12-22) didn't change it (`docs/gpu_cuda_cpu.md`, section 2.6).

**Status: fixed.** An fp32 `InferenceEngine` now calls `setAllowTF32CuDNN(false)` and
`setAllowTF32CuBLAS(false)`. Both workloads record the setting in their summary's
`metadata.tf32` (for example `"cudnn=0 cublas=0"`), and the report shows it in its Setup
table. Runs made before the fix have no `tf32` field.

**Did it affect the first matrix?** It was checked on 2026-12-22 by running the same
models with TF32 allowed and then disallowed:
- **ResNet-50** at batch sizes 32, 64, 128 and 256: the outputs are **bit-for-bit identical**.
  cuDNN didn't choose TF32 kernels, so the batch tenant ran true FP32.
- **MobileNetV3-Small** at batch 1: outputs differ by 2.5 × 10⁻⁶ relative, with the same
  predicted class. That is far smaller than the error TF32 usually introduces (about 10⁻³).
  Batch-1 latency was 0.91 ms either way.
- **The workload itself:** `batch_process` (batch 128, 60 s) ran at 590 img/s before the fix
  and 591 img/s after.

So the first matrix's numbers stand as FP32 results. The "fp32" label is now enforced
rather than merely assumed. The second matrix ran with TF32 disabled in both engines.

### 10. Unoptimized TorchScript, random weights, synthetic input

**Effect.**
- The models run as plain TorchScript: no operator fusion, no TensorRT, and cuDNN algorithms
  chosen by heuristic rather than benchmarking. Absolute latencies and throughputs are higher
  and lower, respectively, than in a tuned deployment.
- Random weights and random inputs cost the same compute as real ones, since nothing in these
  models skips work based on values.
- Comparisons between conditions are what the project claims, and those remain valid.

**Remedy.** None needed for the project's questions. Say so when quoting absolute numbers.

## E. What the metrics mean

### 11. `gpu_execution_elapsed_ms` includes waiting

This is host wall-clock time bracketed by synchronization. Under contention it includes time
spent waiting for SMs or for a time slice. In E4, almost all of the 62 ms was waiting. The
name follows the spec, which forbids calling it kernel time. `gpu_event_elapsed_ms` (CUDA
events) is recorded too. It starts only when the GPU reaches the work, so it includes waiting
for SMs or a time slice once the work has started, but not delays before that. In matrix 2,
the gap between the two exposed a wake-up cost after long idle periods (threat 2).
Kernel-level attribution needs Nsight on separate diagnostic runs.

### 12. "GPU utilization 100%" doesn't mean saturated SMs

NVML's utilization is the share of time during which *at least one* kernel was running. It
says nothing about how many SMs were busy. A batch-1 MobileNet stream can show high
utilization while using a fraction of the GPU. Do not use this metric to argue that the GPU
was saturated. Throughput, clocks and the MPS probe are better evidence.

### 13. 1 Hz telemetry misses short events

Device samples come once a second. Spikes shorter than that, such as a context switch storm
or a brief throttle, are invisible in `gpu_metrics.csv`. Partial relief:
- each API request records the clock and P-state at its arrival, from a 100 ms cache;
- `batch_metrics.jsonl` records every iteration's duration.

### 14. Per-process memory under MPS is unreliable

Under MPS, the CUDA context belongs to the MPS server, and NVML's per-process figures for the
clients change meaning. In the development data, the API's peak was 200 MB in E3 and E4 but
134 MB in E5. Compare memory across MPS modes using device-level used memory, and treat
per-process figures under MPS with caution.

## Recommended changes for the next matrix run

The first matrix's list, with its status after the second matrix. In order of value for effort:

1. **Lock GPU clocks** below the throttle point, and if possible set the `performance` CPU
   governor (threats 1, 2 and 4). Both need root. This is the biggest single improvement.
   *Done, and used in matrix 2:* `sudo scripts/host_tuning.sh apply`, then run the matrix with
   `--require-host-tuning`. It removed the throttling but not the E1 gap (threat 2).
2. **Run headless**, and keep the host idle (threats 3 and 5).
3. **Vary the seed per repetition, and interleave repetitions** across experiments (threats 7
   and 8). *Seeds done;* interleaving is still open.
4. **Add pooled percentiles** to the report, and stop presenting P99 for E1–E6 as a tail
   estimate (threat 6). *Pooled percentiles done.*
5. **Decide the sweeps' sharing mode**, and add an E7 variant whose burst exceeds the queue
   (threats 15 and 16). *`E7_burst40` done;* the sweeps' sharing mode is still open.
6. ~~**Disable TF32 for cuDNN**, so "fp32" means FP32 (threat 9).~~ Done; it made no
   measurable difference.

7. ~~**New after matrix 2:** investigate the wake-up cost after long idle gaps (threat 2).~~
   Done: the CUDA driver's boost lapses after ~15.5 s idle. Turn keep-warm on
   (`api.keep_warm_interval_ms`) in future matrices, at least for E1.

None of these changes should be made while a matrix is running.
