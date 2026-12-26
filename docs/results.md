# Results: the second experiment matrix

This document gives the results of the second full experiment matrix and interprets them. It
answers the seven questions in spec §13, and it says how far each answer can be trusted.

The second matrix repeats the first with a tuned host and adds **dynamic batching** in the API
server. The first matrix's numbers are kept in §10 for comparison; other documents cite them.

The raw numbers are in the generated report, `results/matrix2/report/report.md`. That report
isn't version-controlled; rebuild it with
`python3 scripts/make_report.py --results results/matrix2`. The figures below are copies of the
report's figures. Weaknesses in the method are catalogued in
[`threats_to_validity.md`](threats_to_validity.md). This document cites them as "threat N"
wherever they affect a conclusion.

## 1. Summary

**Without batching, the best setting for this pair of tenants is still the default:
time-slicing, with MPS off.** The API keeps a P95 of about 9 ms while the batch job runs, and
the batch job keeps its full throughput. Capping the batch client under MPS gives the API its
best latency (P95 under 5 ms) but costs the batch job 18–32% of its throughput. Uncapped MPS is
the worst setting: API P95 is about 12× worse than under time-slicing, for a 6% batch gain.

**Dynamic batching is the largest improvement measured.** With the server serving every
queued request in one inference call:
- the slowest request in a burst of 40 fell from 1.9 s to 0.2 s, and rejections halved;
- the sustainable API rate with the batch job running rose from **300 to 2,000 req/s**;
- at equal traffic the batch job loses nothing, and per request served it gives up about a
  sixth as much throughput as before.

| Question (spec §13) | Short answer |
|---|---|
| Q1. Does the batch job raise API P95/P99? | Not measurably under time-slicing. P95 was 9.4 ms with the batch job against 13.9 ms without it, but the API-only baseline is slowed by a driver wake-up cost after long idle gaps (§4.1). With that cost removed (keep-warm), API P95 is 2.1 ms alone and 3.9 ms shared. |
| Q2. Does MPS help? | Uncapped, no: API P95 rose from 9.4 to 110.7 ms for +6% batch throughput. Capped, API P95 halves (4.7–4.9 ms) but the batch job loses 18–32%. |
| Q3. Effect of the thread limits | 100/100: API P95 110.7 ms, batch ×1.06. 70/30: 4.9 ms, ×0.82. 50/50: 4.7 ms, ×0.68. |
| Q4. Bursts | Large spikes: the slowest request in a burst of 10 took about 580 ms. Bursts of 40 took 1.9 s and 17.5% were rejected with 429. Dynamic batching cut these to 156 ms and 201 ms, with 8% rejected. |
| Q5. The bottleneck | Not memory. Under uncapped MPS, compute contention on the GPU; under bursts and high rates, queueing behind one worker. With batching, the 32-slot queue. No thermal throttling in this matrix. |
| Q6. Maximum sustainable rate | **300 req/s** without batching (fails at 350: 1.9% rejected). **2,000 req/s** with batching (fails at 2,250: 1.2% rejected in one of three runs). Both with MPS off. |
| Q7. What to add next | Admission control that predicts wait time, a cooperative batch job, and a larger queue and batch limit for the batched server (§7). The wake-up cost is now fixed by keep-warm (§4.1). |

The **trade-off the spec asks for** holds in both matrices. Without batching, batch throughput
can only be traded for API latency by capping the batch client, at about 18% for 70/30.
Batching changes the terms: the API's demand on the GPU per request falls, so more API traffic
fits before the batch job, or the API's latency target, gives way.

## 2. What was run

| Item | Value |
|---|---|
| Code | base commit `60c0c6f` plus the dynamic-batching change, later merged as `95c310b` (PR #23) |
| Run | 2026-12-22 18:35 UTC to 2026-12-23 04:05 UTC, with `scripts/run_experiment.sh -- --require-host-tuning` |
| Runs | 108, all completed: 36 experiment steps × 3 repetitions |
| Window | 300 s of measurement per run after warm-up; 10 s cooldown between runs |
| Hardware | RTX 3060 12 GB (28 SMs, 170 W limit), i7-13700F, 16 GB RAM, Ubuntu 24.04.3 |
| Software | driver 580.196.07, LibTorch 2.7.1, CUDA runtime 12.9, cuDNN 9.5.1, g++ 13.3.0 |
| Precision | true FP32: TF32 disabled in both engines |
| Tenants | ResNet-50 batch 128 fp32, input on the GPU; MobileNetV3-Small fp32 |
| API settings | `max_concurrency` 1 (except E9), `max_queue_size` 32, target P95 100 ms, error limit 1%; `max_batch_size` 1, or 32 in the batched experiments |
| Host state | SM clock locked at 1695 MHz, CPU governor `performance` on all 24 CPUs (`scripts/host_tuning.sh`), checked before every run; desktop session still running (threat 3) |
| Seeds | seed + (repetition − 1), so each repetition sends different traffic |

What changed since the first matrix (§10):
- **The host was tuned.** The locked clock is below the card's boost clock (about 1795–1846 MHz
  in the first matrix), so absolute batch throughput is about 6% lower. In exchange, no run was
  throttled and every run used the same clock.
- **New experiments:**
  - `E7_burst40`, a burst of 40, larger than the queue;
  - `E7_db` and `E7_burst40_db`, the two burst experiments with dynamic batching;
  - `rate_sweep_db`, the rate sweep with dynamic batching.

  Each batched experiment differs from its unbatched twin only in batching and in the API's
  memory request.

Sharing modes:
- **E1–E6** use the sharing modes in the spec's matrix.
- **E7 and its variants** use MPS with 100/100 limits, as the spec requires.
- **E8, E9 and both rate sweeps** use MPS off.

Traffic:
- **E1–E6, E8, E9:** the spec's intermittent schedule, which gives 35 requests per 300 s
  window.
- **E7:** a burst of 10 requests every 30 s, 100 requests per window. `E7_burst40` sends 40
  at a time.
- **The rate sweeps:** Poisson arrivals.

Every value below is the **median of the 3 repetitions**. Bracketed figures are the min–max
across repetitions.

### Dynamic batching, in brief

When a worker takes a request, it also takes the requests already queued behind it, up to
`max_batch_size` in all, and serves them with one inference call. Each request gets its own
row of the output.

The worker never waits for more requests to arrive (`max_batch_wait_ms` 0). A request that
finds the queue empty is therefore served alone, exactly as without batching.

Admission is unchanged: one running call per worker plus 32 waiting requests, and 429 beyond
that.

Batching costs memory. An engine that can run 32 images at once holds more, so the API's
process peak rose from 200 MB to 508 MB.

## 3. Results

### 3.1 E1–E7: sharing modes

| Exp | Setup | API P50 ms | API P95 ms | API P99 ms | API P95 vs E1 | Batch img/s | Batch vs E2 |
|---|---|---|---|---|---|---|---|
| E1 | API only | 1.9 | 13.9 [12.0–16.6] | 14.9 | 1.00 | – | – |
| E2 | batch only | – | – | – | – | 548 [543–552] | 1.00 |
| E3 | both, MPS off | 3.3 | 9.4 [7.6–10.5] | 10.3 | 0.68 | 546 [535–549] | 1.00 |
| E4 | MPS 100/100 | 64.6 | **110.7** [107.5–116.4] | 116.2 | **7.95** | 583 [544–585] | 1.06 |
| E5 | MPS 70/30 | 2.5 | 4.9 [4.5–5.3] | 6.1 | 0.35 | 447 [446–447] | 0.82 |
| E6 | MPS 50/50 | 1.9 | 4.7 [4.6–4.9] | 5.3 | 0.34 | 373 | 0.68 |
| E7 | MPS 100/100, bursts | 317 | **579** [573–583] | 612 | 41.6 | 585 | 1.07 |

No run timed out or ran out of memory, and only E7_burst40, E7_burst40_db and the sweeps'
failing steps rejected requests. In every run with the batch job, GPU utilization was 100%.

![Trade-off between batch throughput and API tail latency](figures/results/tradeoff.png)

![API latency by experiment](figures/results/latency_by_experiment.png)

![Batch throughput by experiment](figures/results/batch_throughput.png)

**Where API latency goes.** The report splits each request's mean latency into its parts. The
last two columns are medians per request, from the server's records:

| Exp | Client ms | Queue wait ms | GPU exec ms | GPU exec P50 ms | CUDA-event P50 ms |
|---|---|---|---|---|---|
| E1 | 4.64 | 0.06 | 3.98 | 1.17 | 1.13 |
| E3 | 4.21 | 0.05 | 3.55 | 2.69 | 2.20 |
| E4 | 70.72 | 0.07 | **70.02** | 67.8 | 66.3 |
| E5 | 2.99 | 0.08 | 2.35 | 1.74 | 1.53 |
| E6 | 2.54 | 0.08 | 1.91 | 1.28 | 1.19 |
| E7 | 320.53 | **262.07** | 57.31 | 47.2 | 46.2 |

"GPU exec" is `gpu_execution_elapsed_ms`: the time from the request's launch to its
completion, bracketed by synchronization. Under contention it includes waiting for the GPU.
"CUDA event" is `gpu_event_elapsed_ms`, timed by events on the stream: it starts only when the
GPU reaches the work.

**Pooled percentiles.** With 35 requests per run, a run's P95 is about its second-slowest
request. Pooling the three repetitions gives 105 requests per experiment:

| Exp | Pooled P50 ms | Pooled P95 ms | Pooled P99 ms | Max ms |
|---|---|---|---|---|
| E1 | 1.90 | 14.48 | 16.58 | 20.00 |
| E3 | 3.28 | 9.81 | 11.22 | 11.37 |
| E4 | 68.59 | 112.00 | 124.17 | 124.68 |
| E5 | 2.45 | 5.07 | 6.29 | 9.09 |
| E6 | 1.94 | 4.86 | 5.52 | 6.70 |

The pooled values agree with the medians of the per-run values to within about 1.5 ms.

**Heat and power.** No sample in any run showed a throttling reason; the only clock-event
reason NVML reported was `gpu_idle`. Every run held the SM clock at 1695 MHz.

| Exp | Mean power W | Max temperature °C |
|---|---|---|
| E1 | 35 | 65 |
| E2, E3 | 110 | 79 |
| E4, E7 and its variants | 113–114 | 79 |
| E5 | 96 | 76 |
| E6 | 88 | 73 |

### 3.2 Bursts and dynamic batching

All four experiments run the batch job with MPS 100/100. Each run has 10 bursts, and 30 bursts
are measured per experiment.

| Measure | E7 | E7_db | E7_burst40 | E7_burst40_db |
|---|---|---|---|---|
| Requests per burst | 10 | 10 | 40 | 40 |
| `max_batch_size` | 1 | 32 | 1 | 32 |
| Requests per inference call (mean) | 1.0 | 5.0 | 1.0 | 18.4 [17.8–19.1] |
| Worst client latency per burst, ms (median [min–max] over bursts) | 577 [502–632] | **156** [99–199] | 1,901 [1,831–1,947] | **201** [152–232] |
| Worst queue wait per burst, ms | 521 | 83 | 1,842 | 83 |
| Rejected (429) | 0 of 300 | 0 of 300 | 210 of 1,200 (17.5%) | 96 of 1,200 (8.0%) |
| Pooled client P95 ms | 583 | 195 | 1,836 | 225 |
| API process GPU memory peak | 200 MB | 508 MB | 200 MB | 508 MB |
| Batch img/s | 585 | 585 | 585 | 585 |

The batch job's throughput was the same in all four.

### 3.3 E8: batch size

| Batch size | Batch img/s | Batch peak VRAM | API P50 ms | API P95 ms | Device VRAM peak |
|---|---|---|---|---|---|
| 32 | 560 | 566 MB | 3.0 | 5.0 [4.7–7.0] | 1.6 GB |
| 64 | 575 | 878 MB | 3.0 | 7.6 [7.0–9.4] | 1.9 GB |
| 128 | 585 | 1,896 MB | 3.0 | 8.8 [5.8–9.0] | 2.9 GB |
| 256 | 595 | 3,538 MB | 3.4 | 6.9 [6.8–7.1] | 4.5 GB |

Batch size barely matters to either tenant under time-slicing, as in the first matrix.
Throughput rises by only 6% from batch 32 to batch 256. API P95 stays between 5 and 9 ms, with
no trend. The 256 step fitted its memory budget and ran.

### 3.4 E9: API workers

| `max_concurrency` | API P50 ms | API P95 ms | Batch img/s |
|---|---|---|---|
| 1 | 3.2 | 8.5 | 585 |
| 2 | 3.2 | 7.4 | 585 |
| 4 | 3.3 | 10.2 | 585 |

All configured workers served requests in every run. But at 35 requests per 5 minutes,
requests almost never overlap, so extra workers have nothing to absorb. The differences
between rows are within the run-to-run spread. E9 shows that the worker pool works; it doesn't
show what concurrency is worth under load.

### 3.5 The sustainable-rate sweeps

These runs use MPS off and Poisson arrivals, with the batch job running throughout. A step
passes only if every repetition meets the P95 target, the error limit, has no CUDA OOM and no
growing queue. Each sweep stops at its first failing step.

**One request per inference call (`rate_sweep`):**

| Rate req/s | Client P95 ms | Error rate | Max queue depth | Batch img/s | Verdict |
|---|---|---|---|---|---|
| 1–20 | 3.6–3.9 | 0 | 0–1 | 575–584 | pass |
| 50 | 4.5 | 0 | 1 | 560 | pass |
| 100 | 5.6 | 0 | 2 | 536 | pass |
| 150 | 7.3 | 0 | 2 | 512 | pass |
| 200 | 9.9 | 0 | 5 | 487 | pass |
| 250 | 15.2 | 0 | 10 | 463 | pass |
| **300** | **32.2** [29.8–32.2] | 0 [0–0.00007] | 22 | 439 | **pass** |
| **350** | 91.1 | **0.019** [0.018–0.020] | 32 (full) | 418 | **fail**: rejected requests |

**Dynamic batching, up to 32 per call (`rate_sweep_db`):**

| Rate req/s | Client P95 ms | Error rate | Max queue depth | Requests per call | Batch img/s | Verdict |
|---|---|---|---|---|---|---|
| 300 | 5.8 | 0 | 3 | 1.3 | 461 | pass |
| 400 | 6.0 | 0 | 4 | 1.4 | 438 | pass |
| 1,000 | 6.8 | 0.00002 | 10 | 3.2 | 372 | pass |
| 1,500 | 9.9 | 0.0007 | 12 | 5.5 | 339 | pass |
| **2,000** | **17.3** [17.2–19.2] | 0.003 | 29 | 12.2 | 315 | **pass** |
| **2,250** | 22.6 | 0.009 [0.009–0.012] | 32 (full) | 19.8 | 304 | **fail**: one run at 1.19% rejected |

![Rate sweep, one request per call](figures/results/rate_sweep.png)

![Rate sweep with and without dynamic batching](figures/results/rate_sweep_db.png)

## 4. Interpretation

### 4.1 Under time-slicing the API doesn't suffer, and its baseline is misleading

E3's API P95 (9.4 ms) is again *lower* than E1's (13.9 ms), where the API had the GPU to
itself. In the first matrix this was put down to the idle GPU's lower clocks. The clock is now
locked, and the effect remains, so that explanation was at best incomplete.

**What the data shows.** The slow requests in E1 are always the same ones: those sent after
the longest gaps in the intermittent schedule, 19 s and 23 s. Splitting E1's and E3's requests
by the gap before them:

| | Requests | Host-timed GPU exec, median | CUDA-event time, median |
|---|---|---|---|
| E1, gap ≤ 12 s | 75 | 1.15 ms | 1.14 ms |
| E1, gap ≥ 19 s | 27 | **10.50 ms** | 1.12 ms |
| E3, gap ≤ 12 s | 75 | 2.24 ms | 2.22 ms |
| E3, gap ≥ 19 s | 27 | **6.02 ms** | 2.12 ms |

![Client latency against the gap before each request](figures/article/idle_gpu.png)

After a long gap, the GPU work itself takes its usual time: the CUDA-event timing doesn't
change. The extra 9 ms (E1) or 4 ms (E3) is spent *before* the work reaches the GPU.

**The cause, found after this matrix** ([`wake_up_cost.md`](wake_up_cost.md)):
- While a process submits work, the CUDA driver holds a request to boost the GPU's
  performance state.
- About 15.5 s after the process's last GPU work, it clears that boost, and the idle GPU drops
  to P-state 5.
- The next submission re-requests the boost (`NV2080_CTRL_CMD_PERF_BOOST`) through a blocking
  driver call: about 8–15 ms when the GPU must leave P5. When another process keeps the GPU in
  P2, it costs 3–8 ms, because boosts are tracked per process. That is why E3 pays less than E1
  but still pays.
- The low memory clock in E1's samples (810 MHz in 117 of 900) is a consequence of the lost
  boost, not the cause of the delay.

**The fix.** With a keep-warm thread submitting a tiny kernel every 5 s, the boost never lapses.
In a separate session of 3 × 300 s each (`results/keepwarm`, [`wake_up_cost.md`](wake_up_cost.md)
§4):

| | E1 | E1_kw | E3 | E3_kw |
|---|---|---|---|---|
| API P95 | 11.1 ms | **2.14 ms** | 8.23 ms | **3.88 ms** |
| Median after a gap > 15 s | 10.3 ms | 1.77 ms | 6.34 ms | 2.76 ms |
| Mean GPU power | 34.8 W | 37.0 W | 114.1 W | 114.0 W |

With keep-warm, the API alone is faster than shared, as a baseline should be: the P95 ratio
is about 1.8.

So **this matrix's E1 is a poor reference for slowdown ratios**. Every "API P95 vs E1" ratio
below 1 is the driver's wake-up cost, not isolation. Within this matrix, a fairer measure of
what time-slicing costs is the median GPU exec time:

| | E1, alone | E6, MPS 50/50 | E3, time-slicing |
|---|---|---|---|
| GPU exec P50 | 1.17 ms | 1.28 ms | 2.69 ms |

Sharing the GPU by time-slicing costs the API about 1.5 ms per request at the median, which is
small against a 100 ms target.

Time-slicing also costs the batch job nothing (E3 ×1.00). At 35 requests in 5 minutes the API
uses well under 1% of GPU time.

### 4.2 Uncapped MPS hurts the API because running blocks aren't preempted

In E4, queue wait is still 0.1 ms, but GPU exec rises to about 68 ms at the median. The request
gets a worker at once, then waits *on the GPU*. The CUDA-event time (66 ms) confirms that the
wait happens while the work is on the GPU:
- MPS runs both clients' kernels concurrently. The batch job's ResNet-50 kernels fill all 28
  SMs with thread blocks.
- A running block is never interrupted, so each MobileNet kernel waits for SMs to free up,
  layer after layer.
- MobileNet's batch-1 forward pass is about 1 ms of GPU work when the GPU is idle. In E4 it
  takes about 60× longer.

Time-slicing (E3) gives the API context the *whole* GPU during its slice, so this doesn't
happen.

The batch job's gain in E4 is larger this time: 583 against 546 img/s in E3, +7%. With the
clock locked and no throttling, this is now a fair comparison. But one of the three E4 runs
reached only 544 img/s, so the gain isn't certain. Either way, it doesn't justify a 12× worse
API tail.

### 4.3 Capped MPS buys API latency with batch throughput

Capping the batch client leaves SMs free, so API kernels start at once. E5 and E6 have the
lowest API latency of any shared run: P95 4.7–4.9 ms, GPU exec median 1.3–1.7 ms, close to
the API running alone.

The batch job's loss is smaller than its share of SMs would suggest:

| Setting | Batch SMs (approx.) | Share of SMs | Batch throughput vs E2 |
|---|---|---|---|
| 70/30 | about 20 of 28 | 71% | 82% |
| 50/50 | 14 of 28 | 50% | 68% |

`docs/mps.md` records the 14-SM figure for 50%. ResNet-50 doesn't scale perfectly with SM
count, because parts of it are limited by memory bandwidth.

In the first matrix, part of the capped runs' advantage was thermal: uncapped runs were
throttled to about 1795 MHz while capped runs ran at about 1846 MHz (§10). **In this matrix
every run ran at 1695 MHz without throttling, and the batch ratios came out the same** (0.82
and 0.68, against 0.81 and 0.68). The cost of a cap is therefore a property of MPS and the
workload, not of heat.

Capping also lowers power: E5 drew 96 W and E6 88 W, against 110–114 W for the uncapped runs.

### 4.4 Bursts queue up behind one worker, and batching collapses the queue

**Without batching (E7, E7_burst40).** The queue holds the burst, and the single worker serves
it one request at a time, at about 50 ms each under uncapped MPS (the E4 effect). Request *k*
in a burst therefore waits about (*k* − 1) × 50 ms. For a burst of 10, the slowest request
took about 580 ms, of which about 520 ms was queue wait. A burst of 40 doesn't fit:
- the worker takes one request;
- the queue holds 32;
- the other 7 are rejected at once (17.5%).

The 33 accepted requests then take about 1.9 s to drain.

In the figure below, each E7 burst shows up as a column of points stretching from about 40 to
600 ms: the burst's 10 requests, served one after another.

![API latency over the measurement window](figures/results/latency_over_time.png)

**With batching (E7_db, E7_burst40_db).** The worker takes the first request alone. While that
call runs, the rest of the burst queues up, and the next call takes all of it. The worst
queue wait drops from 521 ms to 83 ms. Calls averaged 5.0 requests for bursts of 10 and 18.4
for bursts of 40.

A burst of 40 still overflows sometimes: 4 rejections per burst on average, against 7. The
requests arrive faster than the first call finishes, so the queue can fill before the worker
comes back for it. Batching doesn't change admission.

The bigger calls take longer on the GPU (median GPU exec 70 ms for E7_db and 107 ms for
E7_burst40_db, against 47 ms for E7), but far less than the serial sum.

The batch job's throughput didn't change (585 img/s in all four). Bursts are rare enough that
the API's GPU time is small either way.

### 4.5 The sweeps' limits: the worker's service rate, then the queue

**Without batching**, one request's GPU exec time at high rates is about 2.9 ms at the median.
One worker can therefore serve at most about 350 req/s. The sweep finds exactly that boundary:
- **At 300 req/s** the queue builds up but drains. P95 rises to 32 ms, and the queue reaches a
  depth of 22.
- **At 350 req/s** arrivals outpace service. The queue fills to 32, and 1.9% of requests are
  rejected with 429.

**With batching**, the cost per request falls as calls get bigger, so the worker keeps up far
longer:

| Rate | Requests per call | GPU exec P50 per call |
|---|---|---|
| 300 req/s | 1.3 | 2.8 ms |
| 2,000 req/s | 12.2 | 7.4 ms (about 0.6 ms per request) |

The limit at 2,250 req/s is not latency: P95 was only 22.6 ms. With about 20 requests arriving
during each 8.6 ms call, random fluctuations sometimes fill the 32-slot queue before the
worker returns. So the limit is now set by the queue size and the batch limit (both 32), not
by the GPU's per-request cost. The step failed narrowly: two runs rejected 0.88% and 0.90%, one 1.19%.

**What the API traffic costs the batch job:**

| | Rates | Batch throughput | Cost per API request |
|---|---|---|---|
| One request per call | 1 → 300 req/s | 584 → 439 img/s | about 0.48 img/s per req/s, about 0.8 ms of batch GPU time each |
| Batched | 300 → 2,000 req/s | 461 → 315 img/s | about 0.09 img/s per req/s, about 5.6× less |

One image takes about 1.7 ms of batch GPU time. The unbatched cost per request is about one
MobileNet inference. At the same rate (300 req/s), batching *helps* the batch job (461 against
439 img/s) and cuts API P95 from 32 ms to 5.8 ms.

### 4.6 What the host tuning changed

| | First matrix (untuned) | Second matrix (tuned) |
|---|---|---|
| E1 API P50 / P95 | 4.8 / 17.6 ms | 1.9 / 13.9 ms |
| E2 batch img/s | 584 | 548 |
| E3 API P95 | 10.3 ms | 9.4 ms |
| E4 API P95 | 110.6 ms | 110.7 ms |
| E5 / E6 API P95 | 9.4 / 7.6 ms | 4.9 / 4.7 ms |
| E5 / E6 batch vs E2 | 0.81 / 0.68 | 0.82 / 0.68 |
| E7 API P95 | 563 ms | 579 ms |
| Sustainable rate | 300 (fails at 350) | 300 (fails at 350) |
| Thermal throttling | 75–86% of samples in uncapped runs | none |

- **Batch throughput dropped 6%** because the clock is locked below boost.
- **The API's median improved** most where the GPU idles between requests: E1's P50 fell from
  4.8 to 1.9 ms. The performance CPU governor and the locked clock both help the launch path.
- **The capped runs' tails roughly halved.**
- **Every conclusion of the first matrix still holds**, with the thermal confound gone.

## 5. Answers to spec §13

**Q1. How much does the batch process increase API P95 and P99?** Under time-slicing, no
increase was measured:
- Against the API-only baseline, P95 went from 13.9 to 9.4 ms (×0.68) and P99 from 14.9 to
  10.3 ms (×0.69).
- That baseline is distorted by a driver wake-up cost after long idle gaps (§4.1). With
  keep-warm removing it, P95 is 2.1 ms alone against 3.9 ms shared, a slowdown of about ×1.8.
- Measured by median GPU time instead, time-slicing costs the API about 1.5 ms per request.

Pooled across repetitions (105 requests), P95 is 14.5 ms alone and 9.8 ms shared, so the
conclusion doesn't depend on the small per-run sample (threat 6).

**Q2. Does MPS improve API latency, batch throughput, or both?** Not both at once.
- **Uncapped MPS** raises batch throughput by about 6–7%, with one run showing no gain. It
  makes API P95 about 12× worse than time-slicing: 110.7 against 9.4 ms.
- **Capped MPS** halves API P95 (4.9 or 4.7 ms against 9.4), but costs the batch job 18%
  (70/30) or 32% (50/50).

Without batching, time-slicing gives the best combination of the two goals.

**Q3. How do the active-thread limits affect the two workloads?**

| Limits | API P95 | Batch vs batch only |
|---|---|---|
| 100/100 | 110.7 ms (misses the 100 ms target) | ×1.06 |
| 70/30 | 4.9 ms | ×0.82 |
| 50/50 | 4.7 ms | ×0.68 |

The limit on the *batch* client is what matters. Any cap frees SMs for the API, and a smaller
cap only costs batch throughput. The ratios are the same as in the untuned first matrix, so
they don't depend on heat.

**Q4. Does the API see latency spikes or rejections during bursts?** Yes, both. Under MPS
100/100 with one request per call:
- **Bursts of 10:** the worst request per burst took 577 ms at the median, and none was
  rejected.
- **Bursts of 40:** the worst took 1.9 s, and 17.5% of requests were rejected with 429, because
  40 requests exceed one worker plus the 32-slot queue.

Dynamic batching cut the worst latency to 156 ms (bursts of 10) and 201 ms (bursts of 40), and
the rejections to 8.0%. P95 in the batched burst runs (195 and 225 ms) still misses the
100 ms target, because the big calls run under uncapped MPS.

**Q5. What is the bottleneck?** It depends on the setting:
- **Not VRAM or memory capacity.** The device's peak use was 4.5 GB of 12 GB (E8 at batch
  256), and nothing ran out of memory.
- **Compute contention on the GPU** under uncapped MPS: queue wait stays at 0.1 ms while GPU
  exec rises to about 68 ms (§4.2).
- **Request queueing** for bursts (E7, queue wait 521 ms) and at high rates (the unbatched
  sweep's limit of about 350 req/s, §4.5). Both come from one worker serving one request at a
  time.
- **With batching, the queue and batch limits** (32 each) rather than GPU time (§4.5).
- **A driver wake-up cost** after about 15.5 s of idleness, worth 3–15 ms on the first
  request: the CUDA driver re-requests its performance boost (§4.1). Keep-warm removes it.

Thermal limits were a background factor in the first matrix; with the clock locked, they are
gone. Memory bandwidth was not measured directly. It probably explains why ResNet-50 loses
less throughput than its share of SMs (§4.3), but that's an inference.

**Q6. What is the maximum sustainable API rate with the batch job running?**
- **Without batching: 300 req/s.** Every repetition at 300 req/s met all four criteria: P95
  32 ms, errors at most 0.007%, no OOM, no growing queue. The first failing rate is 350 req/s, where
  1.8–2.0% of requests were rejected. Steps tested: 1, 2, 5, 10, 15, 20, 50, 100, 150, 200,
  250, 300 and 350 req/s.
- **With dynamic batching: 2,000 req/s.** P95 was 17 ms, errors 0.3%. The first failing rate
  is 2,250 req/s, where one of three runs rejected 1.19%. Steps tested: 300, 400, 1,000,
  1,500, 2,000 and 2,250 req/s.
- Both were measured with MPS off (threat 15). The sweeps stop at their first failing step, so
  higher steps weren't run.

**Q7. What should be added next?** See §7.

## 6. How far to trust these results

The main threats, and their effect on the conclusions above:

| Threat | Effect on these results |
|---|---|
| Clocks and throttling (threat 1) | Fixed: SM clock locked at 1695 MHz in every run, no throttling. Absolute throughput is about 6% below what the card does at boost. |
| Idle baseline (threats 2, 4) | Explained after this matrix: the CUDA driver's performance boost lapses after about 15.5 s idle, and re-requesting it delays the next request (§4.1). This matrix's E1 remains a poor reference; keep-warm (E1_kw) fixes it. |
| 35 requests per intermittent run (threat 6) | Reduced: pooled percentiles over 105 requests agree with the per-run medians to within about 1.5 ms. Differences of 1–2 ms between E3, E8 and E9 rows are still not significant. |
| Fixed seed in every repetition (threat 7) | Fixed: each repetition used a different seed. |
| Fixed run order (threat 8) | Still present: repetitions ran one after another. With no throttling, heat-order effects are smaller. |
| Desktop session on the GPU (threat 3) | Still present: about 0.2 GB of VRAM and some background GPU work, equal in every run. |
| Sweeps run with MPS off (threat 15) | Still present: both sustainable rates apply to time-slicing only. |
| E7's burst fits in the queue (threat 16) | Fixed: `E7_burst40` overflows the queue and measures rejections. |
| TF32 (threat 9) | Fixed: both engines run true FP32. |
| Batched sweep's failing step | 2,250 req/s failed in one run of three, by 0.19 points. The true limit lies between 2,000 and 2,250 req/s, nearer the top. |

The **qualitative conclusions are robust**:
- time-slicing is cheap for this pair;
- uncapped MPS is harmful to the API;
- caps trade batch throughput for API latency, at a fixed price;
- one worker serving one request at a time limits the API to about 350 req/s;
- dynamic batching raises that limit about sevenfold and cuts burst latency 4–10×.

They hold across all three repetitions and both matrices, by margins much larger than the
noise.

## 7. Recommendations: what to add next (spec §13 Q7)

The first matrix's top recommendation, dynamic batching, is now built and measured (§3.2,
§3.5). In order of expected value:

1. **Admission control based on predicted wait, not queue length.** Reject a request when the
   predicted wait would exceed the latency target, rather than when 32 slots are full.
   - **Why:** at 350 req/s without batching, accepted requests already waited up to 91 ms
     before rejections began.
   - With batching, the prediction must use the batch cost curve, not one request's cost.
2. **A larger queue and batch limit for the batched server.** At 2,250 req/s the batched
   server failed on queue overflow while its P95 was 22.6 ms.
   - **Why:** raising `max_queue_size` and `max_batch_size` (for example to 64) should push
     the limit higher.
   - **Cost:** more API memory (the batch-32 engine already holds 508 MB) and a larger bite
     out of the batch job.
   - This is a hypothesis to measure.
3. **A batch job that cooperates.** When the API has queued work, the batch job pauses
   between iterations or splits its batch into smaller pieces.
   - **Why:** this gives the API priority under any sharing mode without capping the batch
     job all the time. It costs batch throughput only while the API is busy.
   - Under uncapped MPS, it would also attack the E4 effect, which batching doesn't fix
     (batched burst P95 is still about 200 ms).
4. **A sharing policy: never run MPS with an uncapped batch client.** Use time-slicing by
   default. Use MPS only with a cap on the batch client, and only when API latency matters
   more than about 20% of batch throughput.
   - **Why:** the client limit is fixed when a process starts, so the policy has to be set at
     launch.
5. ~~**Remove the wake-up cost.**~~ Done after this matrix: `api.keep_warm_interval_ms` keeps
   the driver's boost from lapsing (§4.1, [`wake_up_cost.md`](wake_up_cost.md)). It should be
   on in any future matrix, at least for the API-only baseline.
6. **A short batching window.** Measure `max_batch_wait_ms` of 1–2 ms. Waiting briefly for
   company may raise throughput further, at a small cost to latency under light load.

## 8. Remaining method work

From `threats_to_validity.md`, still open after this matrix:

1. **Run without a desktop session**, so nothing else uses the GPU (threat 3).
2. **Interleave repetitions across experiments**, to separate order effects from conditions
   (threat 8).
3. **Run the sweeps and E9 under each sharing mode** (threat 15). E9 under load would show
   what extra workers are worth.
4. ~~**Investigate the wake-up cost.**~~ Done: see [`wake_up_cost.md`](wake_up_cost.md). Locking
   the memory clock is no longer needed, since the boost request costs time even with the GPU
   in P2.
5. **Rerun the matrix with keep-warm on**, so E1 is a sound baseline for every ratio.

## 9. Reproducing

The source code is private, so the commands to rebuild and rerun the matrix aren't included in
this showcase. In outline: build with CMake, export the two TorchScript models, lock the GPU
clock and CPU governor, run the full matrix (about 9.5 hours), then generate the report.

Each run's directory holds:
- the resolved configuration;
- the warm-up log;
- the per-request, per-iteration and 1 Hz GPU records;
- a `run_summary.json` with the sustainability verdict.

All records share the join keys `experiment_id`, `run_id`, `repetition`, `timestamp_ms` and
`monotonic_ms`.

## 10. The first matrix, for comparison

The first full matrix ran on 2026-12-22 from 09:11:55 to 16:19:11 UTC, at commit `b438bc0`.
It had 81 runs: 27 experiment steps × 3 repetitions.

Its host was untuned:
- CPU governor `powersave`;
- unlocked GPU clocks;
- the same seed in every repetition;
- TF32 allowed (later shown to make no difference to the results).

It had no batched experiments and no `E7_burst40`.

| Exp | Setup | API P50 ms | API P95 ms | API P99 ms | Batch img/s | Batch vs E2 |
|---|---|---|---|---|---|---|
| E1 | API only | 4.8 | 17.6 [17.2–17.9] | 18.9 | – | – |
| E2 | batch only | – | – | – | 584 [577–590] | 1.00 |
| E3 | both, MPS off | 3.3 | 10.3 [7.3–10.6] | 11.2 | 582 [575–599] | 1.00 |
| E4 | MPS 100/100 | 61.5 | 110.6 [104.3–111.1] | 114.2 | 600 [599–600] | 1.03 |
| E5 | MPS 70/30 | 2.2 | 9.4 [9.2–9.5] | 10.4 | 471 [471–472] | 0.81 |
| E6 | MPS 50/50 | 2.4 | 7.6 [5.2–11.1] | 8.4 | 396 [396–398] | 0.68 |
| E7 | MPS 100/100, bursts | 307 | 563 [553–583] | 584 | 599 [586–600] | 1.02 |

Where API latency went (mean per request):

| Exp | Client ms | Queue wait ms | GPU exec ms | GPU exec P50 ms | Mean SM clock MHz |
|---|---|---|---|---|---|
| E1 | 7.54 | 0.10 | 6.31 | 3.4 | 1588 |
| E3 | 4.28 | 0.05 | 3.63 | 2.6 | 1795 |
| E4 | 65.69 | 0.08 | 64.94 | 60.8 | 1793 |
| E5 | 3.67 | 0.09 | 2.99 | 1.5 | 1846 |
| E6 | 3.65 | 0.08 | 2.95 | 1.7 | 1847 |
| E7 | 311.67 | 254.85 | 55.43 | 42.1 | 1792 |

**Heat.** The uncapped runs drew about 140 W and reached 85–86 °C. NVML reported
`sw_thermal_slowdown` in 75–86% of their samples, and their SM clock averaged about 1795 MHz.
The capped runs (E5 at 123 W, E6 at 112 W) stayed at or below 82 °C, were never throttled, and
averaged about 1846 MHz.

**The sweep** passed at 300 req/s (P95 37.0 ms) and failed at 350 req/s, with 3.3–4.0% of
requests rejected.

The first matrix's report is rebuilt with
`python3 scripts/make_report.py --results results`.
