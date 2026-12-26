# Learning the project in nine lessons

A guided tour of the project, from the question it asks to how far its answers can be
trusted. Each lesson builds on the one before and ends with questions to check yourself;
the answers are folded below them.

Lessons 1–4 explain the concepts (GPUs, sharing, measurement) in technical terms. A worked
example of E4 and E7 follows them. Lessons 5–9 use a kitchen as a picture: the GPU is a
stove, the batch job is a **soup cook** making a huge pot nonstop, and the API is an
**order cook** serving one dish per customer.

For the full numbers, see [`results.md`](results.md). For the method's weak points, see
[`threats_to_validity.md`](threats_to_validity.md).

| Lesson | Topic |
|---|---|
| [1](#lesson-1-the-question) | The question |
| [2](#lesson-2-how-a-gpu-runs-work) | How a GPU runs work |
| [3](#lesson-3-how-two-programs-share-one-gpu) | How two programs share one GPU |
| [4](#lesson-4-what-we-measure-and-why) | What we measure, and why |
| [Example](#worked-example-e4-and-e7) | E4 and E7, step by step |
| [5](#lesson-5-how-the-system-is-built) | How the system is built |
| [6](#lesson-6-what-we-found) | What we found |
| [7](#lesson-7-dynamic-batching) | Dynamic batching |
| [8](#lesson-8-the-wake-up-cost) | The wake-up cost |
| [9](#lesson-9-how-much-can-we-trust-the-results) | How much can we trust the results? |

---

## Lesson 1: The question

Picture one GPU and two jobs that want it:

- **A batch job** (ResNet-50) classifies images nonstop, 128 at a time. Nobody waits on any
  single image. All that matters is **throughput**: images per second.
- **An API** (MobileNetV3) answers one request at a time. Requests are rare, but when one
  comes in, someone is waiting for it. All that matters is **latency**: how long that one
  request takes, especially the slowest ones.

These goals pull against each other. The batch job wants the GPU 100% of the time. The API
wants the GPU *instantly* when a request arrives, which means the GPU must sometimes be free.

So the project's question is: **when they share one GPU, how much does each hurt the other,
and which sharing method gives the best trade-off?** The spec calls this "the trade-off
between sustained batch throughput and predictable latency."

Why it matters: GPUs are expensive. Giving each job its own GPU wastes most of the API's GPU,
because it idles 99% of the time. Sharing saves money, but only if the API still answers on
time.

---

## Lesson 2: How a GPU runs work

**Hardware.** The RTX 3060 has **28 SMs** (streaming multiprocessors). Think of an SM as a
small factory floor with many workers. All the parallelism comes from having lots of SMs and
lots of workers in each.

**Software: kernels.** A neural network doesn't run on the GPU as one piece. Each layer (a
convolution, an activation) becomes one or more **kernels**: small GPU programs. One
MobileNet forward pass is about a hundred kernels in sequence.

**A kernel is split into blocks.** When a kernel launches, its work is cut into many
**thread blocks**. The GPU hands blocks out to SMs. A big ResNet kernel has enough blocks to
fill all 28 SMs; a tiny MobileNet kernel may need only a few.

**Key fact #1: a running block isn't interrupted.** Once a block starts on an SM, it runs to
completion. This matters a lot in Lesson 3.

**The CPU drives everything.** The GPU doesn't decide what to run; the CPU tells it:
1. The program (on the CPU) calls the CUDA library: "launch this kernel."
2. The CUDA driver writes that command into a queue the GPU reads.
3. The call returns immediately. The CPU doesn't wait; the GPU works through its queue on its
   own.

That queue is a **stream**. Launching is **asynchronous**: the CPU can line up a hundred
kernels in a fraction of a millisecond, then do something else.

**Key fact #2: to know when work is done, you must synchronize.** Because launches return
early, a timer around them would measure only "how fast the CPU queued it." So the project
brackets each inference with a synchronize ("wait until the GPU has finished"). That's why
its timer is called `gpu_execution_elapsed_ms`: wall-clock time from launch until the GPU is
done, *including any waiting*. Lesson 8's wake-up cost hid inside exactly that waiting.

**Key fact #3: small work is limited by the CPU, not the GPU.** One MobileNet image needs very
little arithmetic. Its ~100 kernels each finish in microseconds, so the CPU's speed at
*launching* them sets the pace. That's why the API's latency (about 1–2 ms) is sensitive to
CPU and driver behaviour, and why the CPU governor setting mattered.

**In one picture:**

```
CPU (your program)              GPU
  launch k1 ─┐
  launch k2 ─┤  stream (queue)  ──►  SMs run k1's blocks, then k2's, ...
  launch k3 ─┘
  synchronize ... waits ...     ◄──  "done"
```

**Check yourself:**
1. Why can't you time a GPU operation with a plain timer around the launch call?
2. A huge ResNet kernel is running on all 28 SMs, and a MobileNet kernel arrives. Given key
   fact #1, what has to happen before MobileNet can start?

<details><summary>Answers</summary>

1. The launch call returns as soon as the command is queued, before the GPU has done the
   work. You must synchronize (or use CUDA events) to time the work itself.
2. Some SMs must be freed by ResNet blocks finishing. It's blocks that free SMs, not the
   whole kernel, so MobileNet waits for *some* ResNet blocks, not all of them. Under MPS,
   freed space doesn't automatically go to MobileNet: ResNet's thousands of queued blocks
   compete for it too. And MobileNet's forward pass is about a hundred kernels, so it has to
   win space again for every layer. The waits add up, which is why in E4 a 1 ms inference
   took about 68 ms.

</details>

---

## Lesson 3: How two programs share one GPU

Each program that uses CUDA gets a **context**: its own private view of the GPU (memory,
streams, kernels). Two programs means two contexts. The question is how the GPU serves both.

### Option A: Time-slicing (the default, no setup)

The GPU runs **one context at a time** and switches between them, like a CPU switching
between processes:

```
time ──►
GPU:  [ResNet ctx][API ctx][ResNet ctx][ResNet ctx][API ctx] ...
          slice      slice
```

- When it's the API's turn, the API gets the **whole GPU**, all 28 SMs. Its kernels never
  fight ResNet's blocks for space.
- The cost is waiting for your turn. If ResNet holds the current slice, the API waits for the
  switch: typically up to a couple of milliseconds.
- The GPU can stop a context mid-kernel to switch (context-level preemption). That's
  different from MPS, where nothing stops a running block.

**What the results showed:** E3 (time-slicing) had an API P95 of 9.4 ms, and the batch job
lost nothing. That's a good deal.

### Option B: MPS (Multi-Process Service)

MPS is a daemon that merges both programs into **one shared context**, so their kernels can
run **at the same time** on different SMs:

```
SMs:  [R][R][R][R][R][R][R][M][R][R] ...   R = ResNet block, M = MobileNet block
```

- **The upside:** no switching, and idle SMs get used. If MobileNet uses 3 SMs, ResNet can
  keep the other 25 busy. So batch throughput rose about 6%.
- **The downside:** blocks aren't interrupted, so MobileNet waits for ResNet's blocks to free
  up space, layer after layer. API P95 went from 9.4 ms to **111 ms**.

### Option B with caps: limit each client's share

MPS lets you cap each process with `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`. At 70/30, ResNet can
use only about 20 of the 28 SMs, so there's **always free space** for MobileNet's blocks.

| Setting | API P95 | Batch throughput |
|---|---|---|
| Time-slicing (E3) | 9.4 ms | 100% |
| MPS, no caps (E4) | 111 ms | 106% |
| MPS 70/30 (E5) | 4.9 ms | 82% |
| MPS 50/50 (E6) | 4.7 ms | 68% |

The cap reserves room for the API, so the API gets its best latency. But the reservation is
paid for in batch throughput, even while the API is idle, because ResNet can never use those
SMs.

### Option C: MIG (hardware partitions)

Data-centre GPUs like the A100 and H100 can be split into hardware-isolated slices. **The RTX
3060 doesn't support MIG**, so it's out of scope here. It's worth knowing it exists.

### One thing none of them partition: memory

Time-slicing and MPS both share one pool of 12 GB of VRAM. Nothing stops one program from
allocating it all. That's why the project has its own **memory admission registry** (a SQLite
database): before loading a model, each process reserves its budget there. It's accounting
that both sides agree to follow, not enforcement. Lesson 5 covers how it's used.

**Check yourself:**
1. Under time-slicing, why can't ResNet's big kernels slow down each of MobileNet's
   individual kernels the way they do under MPS?
2. MPS at 50/50 gives the API its best latency. Why isn't it the obvious choice?

<details><summary>Answers</summary>

1. During the API's slice, the API has the whole GPU: no ResNet blocks are on the SMs at all,
   so there's nothing to compete with. The API pays once per request, waiting for its turn,
   instead of once per layer.
2. The cap is a ceiling on ResNet, not a loan. ResNet can never use more than its share, even
   when the API is idle and its share sits empty. Two more points make it worse:
   - **The API is idle almost all the time.** At 35 requests in 5 minutes, it uses well under
     1% of the GPU. So you give up 32% of batch throughput permanently to protect a workload
     that barely runs.
   - **The cap can't adapt.** It's read once, when the process starts. Changing it means
     restarting the batch job.

   That's why time-slicing wins for this pair: good API latency, no throughput cost.

</details>

---

## Lesson 4: What we measure, and why

A benchmark is only as good as its measurements. Each choice here guards against a specific
way of fooling yourself.

### 4.1 Latency, split into parts

A request's life, and the timer for each part:

```
client sends ──► HTTP thread ──► queue ──► GPU worker runs model ──► reply ──► client receives
              │                 │ queue_wait │  gpu_execution_elapsed  │
              │                 └───────── server_total ──────────────┘
              └────────────────────── client_latency ────────────────────────┘
```

- **`client_latency_ms`:** what a user experiences, end to end.
- **`server_total_ms`:** time inside the server.
- **`queue_wait_ms`:** time waiting for a free GPU worker.
- **`gpu_execution_elapsed_ms`:** launch until the GPU finishes, bracketed by
  synchronization.
- **`gpu_event_elapsed_ms`:** timed by CUDA events *on the GPU*. It starts only when the GPU
  reaches the work.

**Why split it?** The split tells you *where* time goes, and that points to the cause:
- **E4:** queue wait 0.07 ms, GPU time 70 ms. So the problem is on the GPU (MPS contention),
  not queueing.
- **E7 bursts:** queue wait 262 ms, GPU time 57 ms. So the problem is queueing behind one
  worker.
- **The wake-up cost:** host GPU time 10.5 ms, CUDA-event time 1.1 ms. So the time was lost
  *before* the GPU got the work. That gap started the investigation in Lesson 8.

### 4.2 Percentiles, not averages

Sort all request latencies:
- **P50 (median):** half the requests are faster. The typical experience.
- **P95:** 95% are faster. The slow tail.
- **P99:** 99% are faster. The rare worst cases.

**Why not the average?** Averages hide the tail. 99 requests at 2 ms plus 1 at 500 ms
averages 7 ms, which looks fine. But 1 user in 100 waited half a second. Service targets are
set on the tail: here, "P95 under 100 ms."

**A trap:** with only 35 requests per run, P95 is about the *second-slowest* request, and P99
is just the slowest. One unlucky request moves them. Hence the **pooled percentiles**:
combine all 3 repetitions, 105 requests, so P95 rests on more data.

### 4.3 Throughput, inside a fixed window

Batch throughput = images processed ÷ seconds, counted only during the 300 s measurement
window, **after warm-up**.

**Why exclude warm-up?** The first iterations are slow while CUDA loads kernels, cuDNN picks
algorithms and memory gets allocated. Including them would mix "starting up" into "running."

### 4.4 Ratios against baselines

- **API slowdown** = API P95 with the batch job ÷ API P95 alone (E1).
- **Batch throughput ratio** = batch throughput shared ÷ batch alone (E2).

**Why ratios?** They answer "how much does sharing cost?" independently of absolute speed.

**The catch:** a ratio is only as good as its baseline. In both full matrices, E1 was
*slower* at the tail than E3, so the "slowdown" came out at 0.68, which makes no sense if read
literally. Lesson 8 explains why (the wake-up cost) and how keep-warm fixed the baseline.

### 4.5 GPU telemetry

Once a second, NVML (NVIDIA's monitoring library) records utilization, memory, temperature,
power, clocks and P-state. Each request also records the clock and P-state at its arrival.

**Why?** To check the conditions behind a number. The first matrix showed uncapped runs
**thermally throttled** to slower clocks. That's a hidden variable, which is why matrix 2
locked the clock.

**One trap:** "GPU utilization 100%" means *at least one kernel was running*, not that all
SMs were busy. Don't read it as "the GPU was saturated."

### 4.6 Repeatability

- **3 repetitions** of every experiment, reporting the median and the min–max range.
- **A different seed per repetition**, so each sees different random traffic.
- **A locked GPU clock and the CPU in `performance` mode**, so every run has the same
  conditions.
- **Everything recorded:** the configuration, versions and host state.

**Why?** One run can be a fluke. If three runs agree, and the effect is far bigger than their
spread, you can trust it. E4's 111 ms against E3's 9.4 ms is far outside any noise. A 1 ms
difference between E3 and E9 isn't.

**Check yourself:**
1. E7 shows queue wait of 262 ms but GPU time of only 57 ms. What would you change to fix it:
   the sharing mode, or how the server handles requests?
2. Why is the average a bad target for a latency service?

<details><summary>Answers</summary>

1. How the server handles requests. Most of the time is spent in the queue behind one worker,
   so serving queued requests together (dynamic batching, Lesson 7) or adding workers helps
   far more than changing the sharing mode.
2. The average hides the slow tail: a few very slow requests barely move it, but those are
   the users who wait. Targets are set on percentiles such as P95.

</details>

---

## Worked example: E4 and E7

Both use the **same sharing setup**: the batch job and the API running together under MPS
with no caps (100% / 100%). What differs is the **traffic** the API receives. E4 shows the
cost of MPS contention by itself; E7 adds queueing on top.

### E4: MPS without caps, sparse traffic

**Setup**
- Batch job: ResNet-50, 128 images per batch, nonstop.
- API: MobileNetV3, one GPU worker, 32-slot queue.
- MPS on, both clients at 100%. Either may use all 28 SMs.
- Traffic: the spec's intermittent schedule. Requests at 0, 2, 3, 15, 17, 40 and 41 s,
  repeating every minute, 35 per run. They almost never overlap.

**What happens to one request**
1. It arrives. The worker is free, so **queue wait is about 0.07 ms**.
2. The worker launches MobileNet's ~100 kernels.
3. Each kernel needs SMs, but ResNet's blocks fill all 28. MobileNet's blocks wait for ResNet
   blocks to finish and then compete with ResNet's queued blocks for the freed space.
4. That repeats for every layer. A forward pass that takes **1.1 ms** on an idle GPU takes
   about **68 ms**.

| | E3 (time-slicing) | E4 (MPS, no caps) |
|---|---|---|
| API P50 | 3.3 ms | 64.6 ms |
| API P95 | 9.4 ms | **110.7 ms**, over the 100 ms target |
| Queue wait | 0.05 ms | 0.07 ms |
| GPU time per request | 3.6 ms | 70 ms |
| Batch throughput | 546 img/s | 583 img/s (+7%) |

The slowdown is entirely *on the GPU*, not in the server: queue wait is still near zero. MPS
lets ResNet keep the GPU full, which helps throughput a little, but the API has to squeeze
into the gaps.

### E7: the same setup, with bursts

Identical to E4, except the traffic is **10 requests at exactly the same moment, every 30 s**:
10 bursts, 100 requests per run.

1. Ten requests arrive at once. The one worker takes the first; the other **9 go into the
   queue** (32 slots, so they all fit).
2. The worker serves them **one at a time**. Each takes about 50 ms under uncapped MPS.
3. So request *k* waits for the *k*−1 before it:

```
request 1:  serve 50 ms                                    →  ~50 ms
request 2:  wait 50, serve 50                              → ~100 ms
request 3:  wait 100, serve 50                             → ~150 ms
...
request 10: wait 450, serve 50                             → ~500 ms
```

The measured worst request per burst was **577 ms** at the median, and **521 ms** of that was
queue wait.

| | E4 | E7 |
|---|---|---|
| API P95 | 110.7 ms | **579 ms** |
| Queue wait (mean) | 0.07 ms | **262 ms** |
| GPU time (mean) | 70 ms | 57 ms |
| Rejected | 0 | 0 |
| Batch throughput | 583 img/s | 585 img/s |

E7 stacks **two** problems: slow service from MPS contention, multiplied by **queueing**
(one worker, ten requests).

### The variants

- **E7_burst40: bursts of 40.** A burst of 10 always fits in the queue, so E7 can never show
  a rejection. Forty can't fit: 1 being served plus 32 queued is 33, so **7 of every 40 are
  rejected at once** with HTTP 429 (17.5%). The 33 accepted wait up to **1.9 s**.
- **E7_db and E7_burst40_db: the same bursts with dynamic batching.** The worker takes the
  first request alone. While that runs, the rest of the burst queues up, and the next call
  serves them together.

| Burst | Worst latency, one at a time | Worst latency, batched | Rejected, one at a time → batched |
|---|---|---|---|
| 10 requests | 577 ms | **156 ms** | 0 → 0 |
| 40 requests | 1,901 ms | **201 ms** | 17.5% → **8.0%** |

**The arc in one line:** E4 shows MPS makes each request slow. E7 shows bursts multiply that
slowness by queueing. E7_burst40 shows bursts that overflow the queue get rejected. The
batched variants show that serving the queue together removes most of the queueing.

**In kitchen words:** the GPU is a kitchen whose stoves are all covered by the caterer's
(batch job's) pots. Under E4, the snack cook must wait for a free stove at *every* step of
every snack. Under E7, ten customers arrive together and the last one waits for nine slow
snacks before theirs. With batching, the cook makes the group's snacks in one pan.

---

## Lesson 5: How the system is built

### The big idea

We want to know: *what happens when two programs share one GPU?* To find out, we need:
- two programs that use the GPU (the two "tenants");
- someone to send them work;
- someone to watch the GPU;
- someone to run the whole test the same way every time.

Each of those is its own small program.

### The kitchen

Think of the GPU as **one stove** in a restaurant.

```
                 ┌──────────────────────────────┐
                 │   MANAGER                    │
                 │   (experiment_coordinator)   │
                 │   starts, times, stops all   │
                 └──────────────┬───────────────┘
           ┌──────────────┬─────┴────────┬──────────────────┐
           ▼              ▼              ▼                  ▼
     CUSTOMERS       ORDER COOK      SOUP COOK         THERMOMETER
  (load_generator)  (api_server)   (batch_process)  (metrics_collector)
           │              │              │                  │
           └─ orders ────►│              │                  │
                          ▼              ▼                  ▼
                    ┌─────────────────────────────────────────┐
                    │         THE STOVE  =  the GPU           │
                    └─────────────────────────────────────────┘
```

| Who | Program | Job |
|---|---|---|
| **Soup cook** | `batch_process` | Cooks a giant pot nonstop: ResNet-50 on 128 images at a time, again and again. Counts how many images per second. |
| **Order cook** | `api_server` | Waits for orders. Each order is one image for MobileNet; it cooks it quickly and sends the answer back. |
| **Customers** | `api_load_generator` | Place orders on a timetable (a few here and there, or 10 at once) and time how long each one takes. |
| **Thermometer** | `gpu_metrics_collector` | Every second, notes how busy the stove is, how full the fridge (GPU memory) is, the temperature and the power. |
| **Manager** | `experiment_coordinator` | Runs the whole test, the same way every time. |
| **Fridge booking book** | `memory_registry` | Notes how much GPU memory each cook has claimed. |

**Why are the cooks separate programs?** In real life, two tenants are two different
programs, often from two different teams. The GPU treats separate programs differently from
one program doing two jobs (Lesson 3: each program has its own context). So to measure real
sharing, the cooks must be separate.

### What the manager does in one test

Take E3 (both cooks, normal sharing):

1. **Look at the stove.** Make sure nobody else is cooking, and note its starting state.
2. **Switch on MPS if needed.** MPS lets both cooks use the stove at the same moment. E3
   doesn't use it; E4–E7 do.
3. **Start the order cook, and wait until it says "ready".** It first loads its recipe (the
   model) and cooks a few practice dishes. Practice dishes are slow, and we don't want them in
   the results.
4. **Start the soup cook.**
5. **Let the customers in, and start the thermometer.** The clock starts now.
6. **Wait 5 minutes.**
7. **Close in a safe order:** customers, then cooks, then MPS.
8. **File everything** in one folder for this run.

Then do it **3 times**, because one test could be a fluke.

### Three house rules

1. **The waiting line has 32 spots.** If it's full, a new customer is told right away "sorry,
   too busy" (HTTP 429). A quick "no" is better than an endless wait.
2. **Book fridge space before using it.** Before loading its model, each cook writes in the
   booking book how much GPU memory it needs. If there isn't enough room, it doesn't start,
   and says why. This is good manners, not a lock: a cook who skips the book can still
   overfill the fridge.
3. **Always clean up.** Even after Ctrl+C or a crash, the manager stops everyone it started.
   Leftovers would spoil the next test.

### Stopwatches

Each order is timed in three ways:

```
customer sends order ───────────────────────────────► customer gets answer
                    │◄── waiting in line ──►│◄─ at the stove ─►│
                         (queue_wait_ms)     (gpu_execution_elapsed_ms)
│◄──────────────── total, by the customer (client_latency_ms) ──────────►│
```

If an order was slow, these tell us **why**: did it wait in line, or wait at the stove? In
the burst test E7, the slow orders took about 579 ms, and **521 ms** of that was in the line.
So the problem was the queue, not a slow stove.

### The report

At the end, a Python script (`make_report.py`) reads every run folder. It works out the
typical (median) times and the slow-end (P95/P99) times, compares each test with its
baseline, and writes the tables and pictures.

**Check yourself:**
1. Why do the customers wait until the order cook says "ready"?
2. 40 customers arrive at once. There's one order cook and 32 spots in the line. What happens
   to the last few?

<details><summary>Answers</summary>

1. The first dishes are slow: CUDA loads kernels, cuDNN picks algorithms and memory is
   allocated. Measuring them would mix "starting up" into "running", so warm-up is done first
   and recorded separately (`warmup.jsonl`).
2. One is being cooked and 32 wait, so 33 fit. The other 7 are turned away at once with
   HTTP 429 (17.5% of the burst).

</details>

---

## Lesson 6: What we found

We care about two things:
- **How fast orders come back** (API latency). Our target: 95 out of 100 orders within
  **100 ms** (P95 ≤ 100 ms).
- **How much soup gets made** (batch throughput, in images per second).

### Finding 1: Taking turns is gentle on both cooks

**E3: normal sharing (time-slicing).** The cooks take turns at the stove.

| | Order time, typical (P50) | Order time, slow end (P95) | Soup made |
|---|---|---|---|
| Order cook alone (E1, with keep-warm) | 1.9 ms | **2.1 ms** | — |
| Soup cook alone (E2) | — | — | **548 img/s** |
| Both, taking turns (E3) | 3.2 ms | **3.9–9.4 ms** | **546 img/s** |

- **Orders get slower, but only by a few milliseconds:** about 2 ms alone, about 4–9 ms
  shared. That's far inside the 100 ms target.
- **The soup cook loses nothing:** 546 against 548 img/s.
- **Why so gentle?** About 35 orders in 5 minutes is very little work. The order cook uses
  the stove for well under 1% of the time.

(The 3.9 ms comes from the keep-warm session, and the 9.4 ms from the matrix, where the
wake-up cost of Lesson 8 still added a few milliseconds.)

### Finding 2: Cooking at the same time with no rules is the worst for orders

**E4: MPS with no limits.** Both cooks use the stove *at the same moment*.

| | Order P50 | Order P95 | Soup made |
|---|---|---|---|
| Taking turns (E3) | 3.2 ms | 9.4 ms | 546 img/s |
| **MPS, no limits (E4)** | **64.6 ms** | **110.7 ms** | **583 img/s** |

- **The soup cook gains a bit:** about 6% more. The stove never sits idle between turns.
- **But each order takes about 20 times longer.** The slow end (110.7 ms) **misses the
  100 ms target.**
- **Why?** The soup cook spreads across all the burners. When an order arrives, it gets
  squeezed into the gaps instead of getting a turn of its own. In GPU terms: ResNet's kernels
  fill the SMs, and MobileNet's kernels wait among them.

### Finding 3: With limits, orders get fast, but the soup pays

**E5 and E6: MPS with limits.** Each cook may use only part of the stove.

| | Limits (soup / orders) | Order P95 | Soup made, compared with alone |
|---|---|---|---|
| E5 | 70% / 30% | **4.9 ms** | **×0.82** (18% less) |
| E6 | 50% / 50% | **4.7 ms** | **×0.68** (32% less) |

Orders are now very fast, but the soup cook loses a lot, because part of the stove is kept
free for orders even when there are none. So there's a **trade-off**:

```
         better for orders  ◄────────────────────►  better for soup
  E6 (50/50)    E5 (70/30)    E3 (taking turns)    E4 (MPS, no limits)
  P95 4.7 ms    4.9 ms        ~4–9 ms              111 ms (misses target)
  soup ×0.68    ×0.82         ×1.00                ×1.06
```

**Taking turns (E3) is the best overall** for this kind of light, occasional order traffic:
orders well within target, and no soup lost.

### Finding 4: Bursts fill the waiting line

**E7: 10 customers at once, every 30 s,** under MPS with no limits.
- The slowest order in each burst took about **577 ms**; **521 ms** of it was waiting in
  line behind the other nine.
- **E7_burst40:** 40 at once overflow the 33 places, so **17.5%** got "too busy" (429), and
  the slowest took about **1.9 s**.

### Finding 5: How many orders per second can the order cook handle?

The **rate sweep:** raise the order rate step by step, with the soup cook running, until the
target breaks.

| Orders per second | Result |
|---|---|
| … up to 300 | passes (P95 32 ms at 300) |
| 350 | **fails:** 1.9% of orders turned away |

So **about 300 orders per second** while the soup cook runs. Lesson 7 pushes this to about
2,000.

### Finding 6: What is the real bottleneck?

- **Not GPU memory.** The API used about 200 MB and the batch job a few GB, out of 12 GB.
- **Competition for the stove**, when both cook at once (E4). How the stove is shared matters
  more than how big it is.
- **The waiting line**, during bursts (E7). One cook serves one order at a time, so a crowd
  waits.

**In one sentence:** on a shared GPU, **taking turns** keeps occasional orders fast and costs
the big job nothing; **cooking at once with no rules** helps the big job a little but breaks
the latency target; **limits** make orders fastest but cost the big job 18–32%.

**Check yourself:**
1. Why does E4 make the soup cook a little *faster* but the orders much *slower*?
2. In E7, the slow orders spent 521 of 579 ms waiting in line. Would a bigger stove help
   much? What would help more?

<details><summary>Answers</summary>

1. Under MPS, ResNet keeps every SM busy with no gaps for switching turns, so it gets a bit
   more done. But a running block isn't interrupted, so each of MobileNet's ~100 kernels must
   wait for ResNet blocks to free space, layer after layer.
2. Not much: a faster GPU would shorten only the cooking part (about 50 ms per order), and
   most of the time is spent in line. Changing how the line is served helps far more:
   cooking queued orders together (Lesson 7) or adding order cooks.

</details>

---

## Lesson 7: Dynamic batching

### The problem

The order cook cooks **one order at a time**. When 10 customers arrive together, order 10
waits for orders 1 to 9 to finish, one by one. That waiting was most of the delay in E7.

### The idea

Picture the order cook making one pancake per pan. The pan is big, and one pancake uses a
tiny corner of it. **Cooking 10 pancakes in one pan takes hardly longer than cooking 1.**

The GPU is the same:
- One image (batch 1) uses only a small part of the GPU's thousands of cores.
- Every round also has a fixed setup cost: launching the kernels, moving the data, waiting
  for the answer.
- So 10 images in one round take much less than 10 times as long as one.

**Dynamic batching:** when the cook starts an order, it also takes everyone already waiting
in line, up to 32, and cooks them all in one round. Each customer gets their own answer.

```
Without batching:            With batching:
line: [2][3][4]...[10]       line: [2][3][4]...[10]
cook: 1 → 2 → 3 → ... → 10   cook: 1 → (2,3,4,...,10 together)
       10 rounds                    2 rounds
```

- **The cook never waits for more customers** (`max_batch_wait_ms: 0`). A lone order is
  cooked straight away, exactly as before.
- **It's "dynamic"** because the batch size isn't fixed: it's however many are waiting, from
  1 to 32 (`max_batch_size`).

### What it did to bursts

| | Without batching | With batching |
|---|---|---|
| **10 at once (E7)**, P95 | 579 ms | **156 ms** |
| **40 at once (E7_burst40)**, P95 | 1,901 ms | **201 ms** |
| 40 at once, orders turned away (429) | 17.5% | **8.0%** |
| Orders per round, on average | 1 | 5.0 (E7), 18.4 (burst of 40) |

Bursts became about 4–9 times faster, and fewer orders were turned away. Not zero: when 40
arrive in the same instant, the line can still overflow before the cook gets to it.

### What it did to the maximum order rate

| | Highest rate that passed | First rate that failed |
|---|---|---|
| One order per round | 300 orders/s (P95 32 ms) | 350 orders/s |
| **Batching** | **2,000 orders/s** (P95 17 ms) | 2,250 orders/s |

About 6–7 times more orders per second, and faster ones too.

### It's kinder to the soup cook

Soup lost per extra order per second: about **0.48** img/s one order per round, about
**0.086** with batching, **5.6 times less**. Even so, at 2,000 orders per second the soup cook
was down to **315 img/s**, against 546 with light traffic. Huge traffic still costs
something.

### The price

- **A bigger pan:** the server must be ready for a batch of 32, so it uses about **508 MB** of
  GPU memory instead of 200 MB.
- **Orders in one round finish together.** A round takes a bit longer than a single order, so
  one order can be a few ms slower than it would have been alone. But nobody waits for 19
  separate rounds any more.

**Why this matters:** batching changes **how the cook works**, not how the stove is shared.
It improved bursts and the maximum rate far more than any MPS setting did. Often the biggest
win isn't in GPU settings but in **how the work is fed to the GPU**.

**Check yourself:**
1. Why does batching not slow down a single order that arrives when the line is empty?
2. At 2,250 orders per second the test failed, but the stove wasn't full. What was the limit,
   and how could you raise it?

<details><summary>Answers</summary>

1. The cook never waits for company (`max_batch_wait_ms: 0`). An order that finds the line
   empty is cooked alone, exactly as without batching.
2. The 32-spot waiting line. Orders arrive at random, so sometimes several come in a clump
   while the cook is busy, and the line overflows for a moment. In one run those moments
   added up to just over 1% of orders (1.19%), breaking the 1% error limit. To raise it: a
   longer line (`max_queue_size`), a bigger pan (`max_batch_size`), or more order cooks
   (`max_concurrency`).

</details>

---

## Lesson 8: The wake-up cost

The full investigation is in [`wake_up_cost.md`](wake_up_cost.md).

### The puzzle

The order cook alone (E1) had a **worse** slow end than when sharing the stove (E3): P95
13.9 ms against 9.4 ms in matrix 2. Alone, the cook has the whole stove. It should be the
fastest case.

### Clue 1: Which orders were slow?

**They all came after a long quiet spell.** The timetable has some long gaps, 19 and 23
seconds with no orders. The order right after such a gap took about **10 ms**; orders after
short gaps took about **1–2 ms**. Something "falls asleep" when the kitchen is quiet.

### Clue 2: The cooking itself was not slow

Two stopwatches on each order:
- one held by the **manager** (the CPU), started when the order is handed over;
- one built into the **stove** (CUDA events), which starts only when cooking begins.

After a long gap, the manager's stopwatch said 10 ms, but the stove's said the usual
**1.1 ms**. **The time was lost before the order reached the stove.**

### Wrong guesses along the way

1. **"The stove cools down"** (the GPU lowers its clock when idle). We locked the clock at
   full speed; the problem stayed. ❌
2. **"The fridge slows down"** (the memory clock drops when idle). Alone, the GPU did drop to
   a low-power state (P5). But in E3 the soup cook kept the GPU fully awake, and orders after
   long gaps were *still* slow (about 6 ms). ❌
3. **"The manager (CPU) is sleepy."** The time turned out to be spent inside one driver call,
   not in the CPU's own code. ❌

### Clue 3: A special test program

`wake_probe` waits for a chosen gap, then sends one order and times each step separately.
- After a 20 s gap, just **handing over the order** took about 14 ms.
- If a **tiny empty order** went first, *that* took 13–15 ms, and the real order after it was
  normal.

**Whatever goes first pays.** The cost has nothing to do with the model; it's in the NVIDIA
driver beneath it.

### Clue 4: Catching the driver in the act

- **After short gaps:** the program sent work to the GPU without asking the driver anything.
- **After long gaps:** the first order made **one call** to the driver, and it took **9–15
  ms** to come back.

`rm_ioctl_logger` read the call's ID. NVIDIA's public driver code names it **`PERF_BOOST`**:
"please boost the GPU's performance level".

### The answer

```
order arrives  ──►  driver: "boost the GPU, please, until I say stop"   (costs time)
   ... orders keep coming: the boost stays, no extra cost ...
15.5 s with no orders  ──►  driver quietly cancels the boost
   ... the GPU drops to low power (P5) ...
next order  ──►  driver must ask for the boost again, and WAIT for it   ◄── the 10 ms
```

In kitchen words: while orders keep coming, the order cook holds a **"keep the burner on
high" ticket**. After about **15.5 seconds** with no orders, the ticket is quietly torn up.
The next order must first **queue at the office for a new ticket**.

**Why E3 paid less:** the ticket is **per cook**. The soup cook kept the stove hot, so the
order cook's new ticket took less time (3–8 ms). But it still had to get one.

**Why 15.5 s:**

| Gap | Extra time on the first order |
|---|---|
| 4–15 s | about 0 |
| 16 s | about 3 ms |
| 17 s and more | 8–11 ms |

### The fix: keep-warm

Never be silent that long. **Keep-warm** is a small helper in the order cook that cooks a tiny
dummy dish **every 5 seconds**: a kernel that adds 1 to a single number, on its own side
burner (CUDA stream), so it never gets in the way of real orders.

| | E1 | E1 + keep-warm | E3 | E3 + keep-warm |
|---|---|---|---|---|
| Slow end (P95) | 11.1 ms | **2.1 ms** | 8.2 ms | **3.9 ms** |
| Order after a long gap (median) | 10.3 ms | **1.8 ms** | 6.3 ms | **2.8 ms** |
| Average power | 34.8 W | 37.0 W | 114 W | 114 W |
| Soup made | — | — | 582 img/s | 584 img/s |

- **The slow first order is gone:** the slow end is 5× better alone, 2× better shared.
- **The puzzle is solved:** alone (2.1 ms) is now faster than shared (3.9 ms).
- **The cost:** about 2 W more on average; up to about 11 W for a service idle for long
  stretches, since the GPU no longer drops to low power.

### Why this lesson matters

1. **A strange result is a clue, not a mistake.**
2. **Measure in layers.** The two stopwatches told us *where* the time went.
3. **Rule out guesses with tests.**
4. **It matters in real life.** Any service that sits quiet for 15 seconds and then gets an
   order pays this cost.

**Check yourself:**
1. Why didn't the soup cook's activity fully protect the order cook from the wake-up cost?
2. Keep-warm ticks every 5 seconds. Why would a tick every 20 seconds not work?

<details><summary>Answers</summary>

1. The boost is held per program. The soup cook keeps the GPU itself awake, so the
   re-request is cheaper (3–8 ms instead of 8–15 ms), but the order cook's own boost still
   expires after 15.5 s idle, and its next order must wait for the driver to grant a new one.
   The delay is in handing the order to the GPU, not in the waiting line.
2. 20 s is longer than the driver's ~15.5 s hold, so the boost lapses between ticks and every
   tick (or an order arriving before it) pays for a new one. Any interval safely below 15.5 s
   works; 5 s leaves a good margin, and the server refuses settings above 15 s.

</details>

---

## Lesson 9: How much can we trust the results?

The list of "what could have fooled us" is called the **threats to validity**
([`threats_to_validity.md`](threats_to_validity.md)).

### Part 1: Problems found and fixed

| What could fool us | Kitchen version | What we did |
|---|---|---|
| **The GPU slows itself when hot** (thermal throttling) | The stove turns down when it overheats | Locked the GPU clock at 1695 MHz and logged temperature every second. Highest: 79 °C, no slowdowns. ✅ |
| **The baseline was slow for the wrong reason** (wake-up cost) | The lone cook kept losing its "high burner" ticket | Found the cause (Lesson 8) and fixed it with keep-warm. ✅ (see the catch below) |
| **The CPU changing speed** | The manager dozes off between orders | Set the CPU to full speed (`performance` governor) for every run. ✅ |
| **A hidden math shortcut** (TF32) | The cook quietly uses a quicker, less exact recipe | Turned TF32 off everywhere, so every run computes the same way. ✅ |
| **Same random numbers every time** | Same customers, same orders, every day | Each repetition uses a different seed. ✅ |
| **A burst too small to test the line** | 10 customers can never overflow 32 spots | Added a burst of 40 (E7_burst40). ✅ |
| **Measuring the wrong thing** | The manager's stopwatch includes paperwork | Timed on the GPU's own clock too (CUDA events). ✅ |

**The catch:** both full matrices ran *before* the wake-up cost was found, so every "compared
with E1" ratio in them is distorted. The fair baseline is E1_kw, and a future matrix should
run with keep-warm on.

### Part 2: Problems still open

1. **The desktop was running** (threat 3). The screen's graphics also use the GPU a little.
   *Fix: run without a desktop session.*
2. **Experiments always ran in the same order** (threat 8). If the machine slowly changed
   over the night, it would look like a difference between experiments. *Fix: interleave the
   order.*
   - A real hint this matters: in the keep-warm session, E3's soup cook made **582 img/s**; in
     the matrix, **546**. Same setup, different day. So compare only experiments **run in the
     same session**.
3. **Few orders per run** (threat 6). About 35 per run, 105 over 3 runs. With 35 orders, P95
   is roughly the 2nd-slowest order and P99 just the slowest. **Trust P50 most, P95 fairly,
   P99 only loosely.**
4. **The rate sweeps ran only with taking turns** (threat 15). The maximum order rate under
   MPS with limits is unknown.
5. **Only 3 repetitions.** Enough to spot flukes (one E4 run made only 544 img/s while the
   others made more), not enough for fine differences.

### Part 3: Limits of the whole setup

- **One GPU** (RTX 3060), one driver version, one machine. The 15.5 s boost timer is a driver
  detail and may change.
- **Two specific models** with random weights. Real weights compute exactly the same way, so
  speed isn't affected, but other models could share differently.
- **Synthetic traffic.** Real customers arrive in patterns we didn't test.
- **MPS limits are caps, not guarantees.** "30%" means at most 30%; it doesn't promise speed.

### Part 4: So what can we trust?

**Strongly** (big effects, seen in every run):
- Uncapped MPS (E4) made orders about 20 times slower (about 3 → 65 ms typical).
- MPS limits cost the soup cook 18–32%.
- Batching made bursts 4–9 times faster and raised the maximum rate from about 300 to about
  2,000 orders/s.
- Keep-warm removed the 10 ms wake-up cost.

**Moderately:** small differences of a few milliseconds or a few percent, such as E3 against
E1, or E5 against E6.

**Loosely:** P99 and single worst orders, and comparisons across different days.

**Rule of thumb:** a difference much bigger than the spread between repetitions is real. A
difference about the same size as that spread may be noise.

**Check yourself:**
1. Matrix 2 says the soup cook made 546 img/s in E3; the keep-warm session says 582. Does that
   mean something changed in E3? How should you compare results?
2. Why should you be careful about a P99 value from a single 5-minute intermittent run?

<details><summary>Answers</summary>

1. E3's setup didn't change; the machine's state differed between sessions (a different day,
   different background conditions). That's why each comparison should use experiments run
   in the same session, like E3 and E3_kw here, and why interleaving the order is on the
   to-do list.
2. A single run has about 35 requests, so its P99 is just the slowest request. One unlucky
   request decides it. Pool the repetitions, or run longer, before trusting it.

</details>
