# Two Models, One GPU: What Happens When a Batch Job and a Live API Share an RTX 3060

*I measured nine hours of GPU sharing on a consumer card. The defaults surprised me, MPS made latency worse before it made it better, and a small change to request handling beat every scheduling knob I tried.*

---

GPUs are expensive, and most of them sit idle a lot of the time. So the obvious move is to put more than one workload on the same card. A classic pairing is a **batch job** that wants all the throughput it can get, next to a **live API** that mostly idles but has to answer quickly when a request comes in.

The question is what that costs. How much slower does the API get with a neighbour? How much does the batch job lose? Do NVIDIA's sharing tools help? And how much traffic can the API take before it falls over?

I built a small testbed to find out, on hardware you might have under your desk.

## The setup

![Architecture: a load generator sends HTTP requests to the API tenant, which queues them and runs MobileNetV3 on a GPU worker; a separate batch tenant runs ResNet-50 nonstop on the same RTX 3060](figures/article/architecture.png)
*Two tenants, two processes, one GPU.*

- **GPU:** NVIDIA GeForce RTX 3060, 12 GB, Ubuntu 24.04, driver 580.
- **Batch tenant:** ResNet-50 inference on batches of 128 synthetic images, nonstop, in its own process. Alone, it does about **548 images/s**.
- **API tenant:** an HTTP service in C++ running MobileNetV3-Small, one image per request, with a bounded queue (32 deep) that rejects with HTTP 429 when it is full. Alone, a request takes about **2 ms**.
- **Traffic:** a separate load generator sends either a sparse trickle (about 35 requests in 5 minutes), bursts of 10 or 40 simultaneous requests, or a steady random (Poisson) stream at a fixed rate.
- **Everything in C++14** with LibTorch, plus NVML for GPU telemetry and a small SQLite registry so the two processes can't over-book GPU memory between them.

To make the numbers trustworthy, a coordinator runs every experiment the same way:

1. start the processes and wait for them to be ready;
2. measure for 300 seconds;
3. shut everything down cleanly;
4. repeat three times.

I locked the GPU's core clock and set the CPU governor to performance, so the card's boost behaviour wouldn't add noise. All of it is strict FP32, with TF32 turned off. The final matrix was **108 runs, about nine hours of measurement**, and every run completed.

## Four ways to share one GPU

On a card like the 3060 (no MIG partitioning), you have two basic options:

- **Time-slicing (the default).** Each process gets the GPU in turn. Their kernels never run at the same moment.
- **CUDA MPS (Multi-Process Service).** A daemon funnels both processes into one GPU context, so their kernels *can* run at the same time. You can optionally cap how much of the GPU each process may use with `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`.

Here's how the four configurations compare, with the batch job running and the API getting its sparse trickle:

![Bar charts: API P95 latency 9.4 ms without MPS, 111 ms with uncapped MPS, 4.9 ms at 70/30, 4.7 ms at 50/50; batch throughput 546, 583, 447 and 373 images/s](figures/article/sharing.png)
*Median of three 300-second runs per configuration.*

**Time-slicing is a fine default.** The API's P95 latency is 9.4 ms, and the batch job loses essentially nothing (546 vs 548 images/s).

**Uncapped MPS is the trap.** The batch job gains 6% throughput, but the API's P95 goes from 9 ms to **111 ms**, and even its *median* hits 65 ms. Breaking the latency down shows where the time goes: queueing is negligible (0.1 ms). Almost all of it is inside the GPU call, which takes 70 ms on average instead of 3.6. With MPS, the API's small kernels run *alongside* ResNet's large ones, so they have to wait for room on the GPU. With time-slicing, the API at least gets the whole GPU when its turn comes.

**Capped MPS gives the best latency you can buy, at a price.** Capping the processes at 70/30 or 50/50 brings the API down to **under 5 ms at P95**, better than without MPS. But the batch job pays 18% and 32% of its throughput.

So there's no free lunch. Each configuration is a point on a trade-off curve between "batch throughput" and "API latency". The sharing mechanism just picks where you sit on it.

## Bursts: where things really hurt

A trickle of requests is easy. Real APIs also get bursts. When 10 requests arrive at once and the server handles one request per GPU call, the tenth has to wait for the nine in front of it. Every one of those calls competes with ResNet, so a 2 ms request turns into a long wait.

With MPS uncapped and the batch job running:

- a burst of **10** requests: the slowest request in a typical burst took **577 ms**;
- a burst of **40**: the slowest took **1.9 seconds**, and 17.5% were rejected outright, because 40 requests don't fit in one worker plus a 32-slot queue.

## The fix that beat every knob: dynamic batching

The API runs MobileNet on one image at a time, and that wastes the GPU. On this card, one image takes about 0.8 ms per call; 32 images take about 6 ms, or 0.2 ms each. So the fix is to **serve everything that's waiting in a single call**.

The rule I implemented is deliberately simple:

```text
worker loop:
    request = queue.pop()                # block until something arrives
    batch   = [request] + queue.pop_up_to(MAX_BATCH - 1)   # take what's already waiting
    outputs = model(stack(inputs of batch))                # one GPU call
    reply to each request with its own row of outputs
```

It **never waits** for more requests. A request that arrives at an empty queue is served alone, exactly as before, so light traffic pays no added latency. Batching only kicks in when requests are already piling up, which is exactly when it's needed. Admission and the 429 behaviour didn't change.

![Bar chart: slowest request per burst falls from 577 to 156 ms for bursts of 10, and from 1,901 to 201 ms for bursts of 40, where rejections fall from 17.5% to 8.0%](figures/article/bursts.png)
*Same GPU, same batch job, same MPS setting; only the batching changed.*

- Bursts of 10: the slowest request dropped from 577 ms to **156 ms** (3.7× faster).
- Bursts of 40: from 1,901 ms to **201 ms** (9.5× faster), with **half the rejections** (8.0%).
- The batch job's throughput was **unchanged**: 585 images/s in all four runs.

## How much traffic can it take?

The last question: what's the highest steady request rate the API can sustain with the batch job running? I defined "sustainable" strictly: over a 5-minute window, **every** one of three runs must keep P95 under 100 ms, reject fewer than 1% of requests, and show no ever-growing queue.

![Three stacked panels against request rate on a log scale: API P95 latency, percentage of requests rejected, and batch throughput, for one-request-per-call and dynamic batching](figures/article/rate_sweep.png)
*No MPS here: plain time-slicing, the safe default from earlier.*

- **One request per call:** sustainable up to **300 requests/s**. At 350, 1.9% of requests got rejected.
- **With dynamic batching:** sustainable up to **2,000 requests/s**, with P95 at 17 ms. At 2,250, one of the three runs rejected 1.2%, just over the limit, so it counts as a failure. That's **about 6.7× the capacity** from the same hardware.

The bottom panel shows the bill. The API's GPU time comes out of the batch job's share. At 300 requests/s, batching actually *helps* the batch job (461 vs 439 images/s), because many small calls became fewer bigger ones. But pushing to 2,000 requests/s takes the batch job down to about 315 images/s. That's a real trade, and you can choose it deliberately: the API can now serve 7× the traffic, and the batch job gives up about a third of what it had at 300 requests/s.

## A bonus mystery: the slow first request, solved

One result looked backwards. The API's P95 was *worse* when it ran **alone** (14 ms) than next to the batch job (9 ms).

The slow requests were always the same ones: those that arrived after the longest quiet gaps in the schedule (19 and 23 seconds). After a gap of 12 seconds or less, nothing unusual happened.

![Scatter plot: client latency against seconds since the previous request; requests after gaps of 19 to 23 seconds take 5 to 20 ms, others 2 to 5 ms](figures/article/idle_gpu.png)
*The API alone (blue) and next to the batch job (orange).*

GPU timing with CUDA events showed something interesting. **The kernels themselves weren't slower.** They took the usual 1.1 ms. All the extra time, about 9 ms alone and 4 ms next to the batch job, was spent *before* the work started on the GPU.

So I wrote a small probe that sleeps for a chosen gap, then times one request step by step. After a 20-second gap, even an *empty* GPU round trip took 13–15 ms. Whatever went first paid, so the cost sat below the model, in the driver. Tracing the system calls showed exactly one call into the NVIDIA driver on that first submission, blocking for 9–15 ms. After short gaps, there was no driver call at all.

The call was a **performance-boost request**. While a process is submitting work, the CUDA driver holds a "boost the GPU to maximum" request on its behalf. About **15.5 seconds** after the process's last GPU work, the driver quietly drops it, and an idle GPU sinks to a low-power state. The next request has to ask for the boost again and wait for it. Boosts are tracked per process, which is why the API still paid next to the busy batch job, though less (3–8 ms instead of 8–15 ms).

A sweep of idle gaps confirmed a sharp edge: no extra cost up to 15 seconds, about 3 ms at 16, and 8–11 ms from 17 seconds on.

The fix is almost embarrassingly simple: a background thread in the API that runs a tiny kernel every 5 seconds, on its own stream, so the boost never lapses.

| | API alone | API alone + keep-warm | Shared | Shared + keep-warm |
|---|---|---|---|---|
| API P95 | 11.1 ms | **2.1 ms** | 8.2 ms | **3.9 ms** |
| After a gap of more than 15 s (median) | 10.3 ms | 1.8 ms | 6.3 ms | 2.8 ms |

API-alone P95 improved 5×, and the "alone is slower than shared" paradox disappeared. The price is about 2 W of average GPU power, since the GPU no longer drops to its low-power state between requests.

The lesson for anyone running a sparse, latency-sensitive GPU service: **a quiet service is not a fast service.** If your traffic has gaps longer than about 15 seconds, your first request after each one pays a driver round trip, and a tiny keep-warm kernel may be worth more than any scheduler.

## What I'd take away

1. **Time-slicing is a sensible default** for a latency-sensitive API next to a throughput job: small latency cost, no throughput cost.
2. **Don't turn on MPS without caps** if latency matters. It helped throughput by 6% and made API latency 12× worse.
3. **Capped MPS buys the lowest latency**, but you pay for it in throughput, and the price grows as the cap tightens.
4. **Request batching was the best single change.** A small change to the server, with no added waiting: 9.5× better burst latency and 6.7× more sustainable traffic.
5. **Keep a sparse GPU service warm.** The CUDA driver drops its performance boost after about 15 seconds idle; a tiny kernel every 5 seconds made the API alone 5× better at P95.
6. **Measure carefully.** Lock clocks, repeat runs, look at the distribution, and check what a slow request is actually waiting for. Two of my more interesting findings came from numbers that looked wrong.

Next on my list:
- **priority scheduling**, so the API's work jumps ahead of the batch job's;
- **adaptive MPS caps** that tighten only when the API is busy;
- a short **batching window** (waiting a millisecond or two for company) to see whether it raises the 2,000 requests/s ceiling further.

---

*The testbed is a C++14/CMake project using LibTorch, NVML, cpp-httplib and SQLite, with 87 GoogleTest tests. The source is private, but I'm happy to walk through it. Get in touch.*
