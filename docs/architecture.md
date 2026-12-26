# Architecture and design

This document describes how the prototype is built and why it is built that way: its
processes and their roles, how the code is split into modules, how each component works
inside, the concerns that run through all of them, and the main design decisions.

Related documents:
- [`overview.md`](overview.md): the background on GPU sharing.
- `README.md`: commands and file formats.
- The specification, `.claude/CLAUDE.md`: requirements.

## 1. Design goals

Five goals shape almost every decision below:

1. **Measurements you can trust.** Every number must mean what its name says. Warm-up stays
   out of the steady-state data. Clocks are monotonic. Traffic is open loop. Latency is broken
   into parts.
2. **Real multi-tenancy.** Each tenant is a separate OS process with its own CUDA context,
   exactly as on a shared server.
3. **Repeatable runs.**
   - Seeds are fixed.
   - Each run's resolved config is saved with it.
   - Every repetition follows the same lifecycle.
   - Every record carries common join keys.
4. **No silent failure.**
   - Overload, out-of-memory, a failed MPS attachment and leftover processes are all detected
     and recorded.
   - Each one fails the run rather than quietly changing the experiment.
5. **C++14 and testability.** The code is C++14 apart from a firewalled LibTorch wrapper.
   Most logic can be tested without a GPU.

## 2. Runtime view: processes

```text
                          ┌─────────────────────────────────────────────┐
                          │          experiment_coordinator             │
                          │  plan → per repetition: baseline, MPS, API, │
                          │  batch, window, teardown, analysis          │
                          └──┬──────────┬──────────┬──────────┬─────────┘
             fork/exec, own  │          │          │          │   reads files they write
             process groups  ▼          ▼          ▼          ▼
   start_mps.sh /      ┌──────────┐ ┌─────────┐ ┌───────────┐ ┌──────────────────────┐
   stop_mps.sh         │api_server│ │ batch_  │ │api_load_  │ │gpu_metrics_collector │
   (MPS daemon)        │          │ │ process │ │generator  │ │ NVML, 1 Hz           │
                       └────┬─────┘ └────┬────┘ └─────┬─────┘ └──────────────────────┘
                            │  HTTP ◄────┼────────────┘
                            ▼            ▼
                     ┌──────────────────────────┐   ┌─────────────────────────────┐
                     │     GPU (RTX 3060)       │   │ memory_admission.sqlite     │
                     │ time-sliced or via MPS   │   │ (WAL; both tenants reserve  │
                     └──────────────────────────┘   │  here before allocating)    │
                                                    └─────────────────────────────┘
```

| Process | Role | Uses the GPU |
|---|---|---|
| `experiment_coordinator` | Runs the experiment plan; owns every other process's lifetime | no |
| `api_server` | Tenant B: HTTP inference with a bounded queue and GPU workers | yes |
| `batch_process` | Tenant A: continuous ResNet-50 inference | yes |
| `api_load_generator` | Open-loop traffic; records client-side latency | no |
| `gpu_metrics_collector` | Device and per-process telemetry over the window | NVML only |
| `start_mps.sh` / `stop_mps.sh` | MPS daemon lifecycle and pre-flight checks | smoke test only |
| `cuda_smoke_test` | MPS pre-flight client: compute probe and SM count | yes |
| `memory_registry` | Command-line tool to inspect and reconcile the registry | no |
| `wake_probe` | Diagnostic: times a request layer by layer after chosen idle gaps (`docs/wake_up_cost.md`); not used in measured runs | yes |

**How the processes communicate.** Deliberately, almost only through files and exit codes:

- **Readiness.** A tenant writes a ready file when it is ready to serve.
- **Results.** Every process writes JSONL and JSON files into the run directory.
- **Lifecycle.** The coordinator sends signals and collects exit statuses.

The only network traffic is the HTTP the experiment itself measures. Nothing else runs inside
the measured system, and every interaction leaves a file behind that can be checked later.

## 3. Module view: build targets

```text
                      ┌──────────────────────────────┐
                      │ gmt_inference   (C++17)      │  the only code that includes torch
                      │ inference_engine.cpp         │──► LibTorch (PRIVATE)
                      └──────────────▲───────────────┘
                                     │ C++14-clean header (pimpl)
   ┌──────────────────┐   ┌──────────┴────────┐   ┌────────────────────────────┐
   │ gmt_api (C++14)  │──►│ gmt_common (C++14)│──►│ yaml-cpp, nlohmann_json,   │
   │ api_service.cpp  │   │ config, logging,  │   │ SQLite3, NVML, pthreads    │
   │ (routes, no CUDA)│   │ metrics, ...      │   └────────────────────────────┘
   └──────────────────┘   └───────────────────┘
          ▲                          ▲
          │   executables link what they need:
   api_server = gmt_api + gmt_common + gmt_inference
   batch_process = gmt_common + gmt_inference
   api_load_generator = gmt_common + cpp-httplib
   experiment_coordinator, gpu_metrics_collector, memory_registry = gmt_common
   cuda_smoke_test = gmt_inference
   wake_probe = gmt_common + gmt_inference
   librm_ioctl_logger.so (LD_PRELOAD diagnostic) = libdl only
```

### 3.1 `gmt_common` (C++14)

| Module | Responsibility |
|---|---|
| `config` | Strict YAML configuration model, defaults and validation |
| `cli` | Command-line parsing; flags override config values |
| `logging` | Run identity (`RunContext`, `make_run_id`), the two clocks, `JsonlWriter` with join keys, stderr diagnostics, `make_dirs` |
| `metrics` | Percentiles, summaries, safe ratios, Jain's index |
| `run_control` | Stop policy, termination reasons, async-signal-safe SIGINT/SIGTERM flag |
| `work_pool` | Bounded queue plus a fixed set of worker threads |
| `gpu_monitor` | NVML session (RAII, pimpl): device and process samples, clocks, P-state |
| `tenant_runtime` | `ProcessTelemetry` (NVML view and a cached clock thread) and `TenantAdmission` (the reservation lifecycle) |
| `memory_admission` | SQLite registry, `MemoryReservation` RAII handle, stale-reservation reconciliation |
| `load_schedule` | Builds intermittent, burst and Poisson schedules up front |
| `process` | `ChildProcess`: fork/exec into its own process group, environment control, log capture, terminate with escalation |
| `experiment_plan` | Loads `experiments.yaml` and resolves overlays and sweeps into per-variant configs |
| `run_analysis` | Windowed throughput, queue-growth test, aggregation, sustainable verdict |
| `experiment_coordinator` | The per-repetition lifecycle (`Repetition`) and the plan runner |

### 3.2 The C++17 firewall

The spec fixes the project at C++14, but LibTorch ≥ 2.1 headers do not compile below C++17.
The solution is a compilation firewall:

- **One translation unit.** `inference_engine.cpp` is the only file that includes torch
  headers, and its library, `gmt_inference`, is the only C++17 target.
- **A C++14-clean header.** `inference_engine.hpp` exposes only standard types: `EngineOptions`,
  `RunResult`, `AllocatorStats`, and the exceptions `InferenceError` / `CudaOutOfMemory`.
  `InferenceEngine` holds a pointer to a hidden implementation (pimpl).
- **Torch stays private.** LibTorch is linked `PRIVATE`, so its headers and compile flags do
  not reach other targets.
- **CMake enforces it.** The build fails if any target other than `gmt_inference` raises its
  C++ standard.

Torch exceptions are translated at the boundary. An out-of-memory error
(`c10::OutOfMemoryError` / `cudaErrorMemoryAllocation`) becomes `CudaOutOfMemory`; anything
else becomes `InferenceError`.

### 3.3 `gmt_api`: the service without CUDA

`ApiService` contains the routes, the admission logic and the request records, but no CUDA
code. The actual inference is passed in as a function, `InferFn(worker_index) → InferenceOutcome`.
`api_server` passes a function backed by real engines. The tests pass fakes that sleep, fail
or report out-of-memory. As a result, the 18 API tests cover overload, timeouts, draining,
bursts and socket behaviour without a GPU.

## 4. Component design

### 4.1 Inference engine

- **Loading.** The constructor loads a TorchScript model (random weights, exported by
  `scripts/export_models.py`), calls `eval()`, and pre-allocates a seeded synthetic input on
  the GPU. `input_on_cuda: false` keeps the input on the host and times the copy instead.
- **`run()`.** Runs one forward pass under `torch::InferenceMode` and takes the argmax. It
  returns two timings:
  - `gpu_execution_elapsed_ms`: host time bracketed by synchronization;
  - `gpu_event_elapsed_ms`: CUDA-event time on the engine's stream.
- **Synchronization mode** (`dedicated_stream`):
  - `false`: default stream with `cudaDeviceSynchronize`, as the spec's baseline. The batch
    tenant uses this.
  - `true`: the engine's own stream, with stream-scoped synchronization. Needed when several
    engines share one process (E9): a device-wide sync would make each worker wait for, and
    time, the others' kernels.
- **Instances.** One engine is not safe to call from two threads at once, so the API creates
  one per worker.

### 4.2 `batch_process`

```text
parse CLI + config → install signal handlers → ProcessTelemetry
  → TenantAdmission.admit()            (before any CUDA allocation)
  → InferenceEngine(...)               (model load)
  → warm-up loop → warmup.jsonl
  → write ready file, set measurement start
  → loop: check_stop() → engine.run() → batch_metrics.jsonl (per iteration)
                                        + device sample about once a second
  → final summary record, batch_summary.json → admission.release(reason) → exit code
```

- **Stopping.** `check_stop` is evaluated *between* iterations, with precedence signal,
  then iteration cap, then duration. The signal handler only sets a flag, so an in-flight GPU
  iteration always finishes and is recorded before shutdown.
- **Exit codes.** 0 for a clean stop, 1 for a usage or config error, 2 for a runtime error,
  3 for CUDA out-of-memory, 4 for admission denied. Each comes with a `termination_reason`.

### 4.3 `api_server`

**Threads:**

```text
 cpp-httplib thread pool (max_concurrency × max_batch_size + max_queue_size + 8 threads)
   parse request → WorkPool::try_submit(job)
       ├─ kQueueFull     → 429 + Retry-After        (instant, never blocks)
       ├─ kShuttingDown  → 503
       └─ kAccepted      → wait on job's future (≤ request_timeout) → 200 / 500 / 504
 WorkPool: max_concurrency GPU worker threads
   worker i: owns InferenceEngine i (own CUDA stream); runs the inference function
             for its job, plus (dynamic batching) the jobs it takes from the queue
 main thread: 1 Hz metrics sampler (queue depth, active workers, VRAM)
 ProcessTelemetry clock thread: caches clocks/P-state every 100 ms
```

**Startup order:**

1. Bind the port and start the listener, so `/health` answers immediately and `/ready`
   returns 503.
2. Reserve memory (`admit`).
3. Load and warm up one engine on each worker, through `run_on_each_worker`. With dynamic
   batching, warm-up also runs each batch size from 2 to `max_batch_size` once.
4. Mark ready and write the ready file.

Warm-up runs on the worker threads themselves. cuDNN and cuBLAS create their handles per
thread, and warming up on the main thread left about 40 ms of setup in the first real request.

**Timing points.** Arrival is time-stamped as soon as the HTTP handler runs:

- `queue_wait_ms` runs from arrival to the moment a worker picks the job up;
- `gpu_execution_elapsed_ms` comes from the engine;
- `server_total_ms` runs from arrival to the response being ready.

The `gpu_at_arrival` annotation reads the cached clock sample, so there is no NVML call on
the request path.

**Backpressure.** `WorkPool` caps the number of *waiting* jobs at `max_queue_size`. Running
jobs do not count toward the cap. When the queue is full, `try_submit` refuses at once rather
than blocking, which turns overload into an explicit 429 instead of hidden latency. The HTTP
thread pool is sized so that every queued request can have a thread waiting on it, plus
headroom.

**Dynamic batching** (`api.max_batch_size` > 1; off by default, an extension beyond the
spec). Each job is a named `JobTask` in the pool. When a worker starts one, it calls
`WorkPool::take_queued` to take up to `max_batch_size − 1` more jobs from the queue, oldest
first. It recognises its own jobs by type (`std::function::target<JobTask>()`) and serves
them all with one inference call on the first n rows of its engine's input. Each job's
response gets its own row of the result, and `batch_size` and `batch_index` are recorded
for it.
- Admission is unchanged. Taken jobs leave the queue at once, so `max_queue_size` still
  counts only waiting requests.
- With `max_batch_wait_ms` 0 the worker never waits for more requests, so a lone request is
  served exactly as without batching.
- A batch's `queue_wait_ms` runs to the moment its call starts, and every request in it
  reports the whole call's `gpu_execution_elapsed_ms`.

**Keep-warm** (`api.keep_warm_interval_ms` > 0; off by default, an extension beyond the
spec). After warm-up, `api_server` starts an `inference::GpuKeepWarm`: a thread that submits
a one-element kernel on its own CUDA stream at that interval and waits for it.
- **Why:** the CUDA driver drops its performance boost about 15.5 s after the process's last
  GPU work. Re-requesting it delays the next request by 3–15 ms (`docs/wake_up_cost.md`).
- **Own stream:** ticks never queue behind requests, and requests never queue behind ticks.
- **Stopping:** the thread waits on a condition variable, so stopping is immediate. It's
  stopped after the service drains and before the engines are destroyed.
- **Recording:** tick counts and any error go into the summary's metadata.

**Shutdown.** On SIGTERM, `begin_drain()` makes `/ready` and new `/predict` requests return
503. Queued and running jobs finish, the workers are joined, and the memory reservation is
released.

**Socket choices:**
- `bind_server` uses `SO_REUSEADDR` instead of cpp-httplib's default `SO_REUSEPORT`, so a
  second server cannot share a port that is in use.
- It re-issues `listen()` with a backlog of 1024. cpp-httplib's compiled-in 5 made bursts
  lose connections at the kernel.

### 4.4 `api_load_generator`

- **Schedule first.** `build_schedule(config)` computes every send offset in advance from the
  profile and seed (`std::mt19937_64` with an exponential distribution for Poisson). The
  schedule is pure data: it can be printed with `--schedule-only` and checked in unit tests.
- **Open-loop sending.** A dispatcher sleeps until each offset, then hands the request to a
  sender thread from a slot pool of size `max_in_flight`. If no slot is free, the request is
  recorded as `client_saturated` and not sent late, because sending late would hide the
  server's queueing.
- **Records.** Each request has:
  - its scheduled offset, actual send time and completion time;
  - `client_latency_ms` (completion minus send) and send lag;
  - the HTTP status and an outcome class;
  - the server's own timings, echoed back.
- **Ready gating.** It waits for `/ready` before starting and exits 2 if the server never
  becomes ready.

### 4.5 Memory admission

**Storage.** SQLite in WAL mode with a busy timeout, holding four tables:

| Table | Contents |
|---|---|
| `schema_info` | Schema version |
| `tenants` | Name and `budget_mb` |
| `reservations` | Tenant, pid, process start time, requested, estimated, reserved, observed and peak MB, state, termination reason |
| `events` | An audit log: reserve, deny, release, stale |

**Admission.** One `BEGIN IMMEDIATE` transaction takes the database write lock, so admissions
from different processes run one at a time. A request of R MB from tenant T is admitted if:

```text
accounted(T) + R ≤ budget(T)
R ≤ nvml_free − memory_reserve_mb − pending
    pending = Σ over active reservations of max(0, reserved − observed)
```

`pending` is the important term. It counts memory another tenant has been admitted for but
has not yet allocated, which a fresh NVML reading cannot see. Without it, two tenants starting
together could both be admitted for the same free memory.

**Lifecycle:**

```text
TenantAdmission.admit()    → MemoryReservation (RAII handle) created
TenantAdmission.observe()  → record_observed(NVML per-process MB); warn once if > reserved
release(reason) / handle destructor → state=released, reason stored
process crashed (no unwind) → next reserve() or `memory_registry --reconcile`
                               marks it stale: pid gone, or pid reused (start time differs)
```

The registry is accounting by agreement, not a partition. Its header and the README both say
so.

### 4.6 Telemetry

- **`GpuMonitor`** wraps one NVML session (init and shutdown via RAII). It hides NVML types
  behind a pimpl and reports anything the device doesn't expose as -1.
- **`ProcessTelemetry`** adds thread safety, peak tracking for this process's own VRAM, and
  the 100 ms clock cache thread. If NVML is unavailable it degrades to nulls and never fails
  the workload.
- **`gpu_metrics_collector`** is a separate process that samples at a fixed interval during
  the window. It writes `gpu_metrics.csv` (utilization, memory, power, temperature, clocks,
  P-state, clock-event reasons) and `gpu_process_memory.csv`.
- **Run metadata** in each summary records:
  - the GPU and driver;
  - the runtime versions (torch, CUDA runtime, cuDNN);
  - the compiler;
  - the precision and input device;
  - the host CPU frequency policy.

### 4.7 MPS scripts

`mps_common.sh` holds the shared logic: resolving the directories, a `mps_cmd` wrapper that
retries transient socket refusals, and a `mps_quit` helper with timeouts.

**`start_mps.sh`.** Runs as the workload user, never with sudo, and checks in order:

1. The MPS utilities are installed.
2. It is not running as root, and the directories are private (mode 700).
3. No other MPS daemon is running.
4. The daemon starts and answers.
5. A smoke-test client completes, and the daemon's log shows it attaching (`NEW CLIENT <pid>`).
6. `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is honoured. This is measured: SM count and matmul
   throughput at 100% against 50%.
7. The daemon logs contain no warnings.

If a check fails after the daemon has started, the daemon is stopped again. Exit codes are
0 ready, 1 usage, 2 environment, 3 daemon, 4 smoke test.

**`stop_mps.sh`.** Waits for clients to detach, then sends `quit`. With `--force` it sends
`quit -t`. A pending quit is retried, which handles a client that attaches late.

**`mps_status.sh --check-client <pid>`.** Answers whether a process really attached. A client
with the wrong pipe directory silently runs without MPS, so the coordinator calls this for
both tenants.

### 4.8 `experiment_coordinator`

**Planning (`experiment_plan`).**
- `experiments.yaml` defines named experiments (E1–E7) and sweeps (E8, E9, `rate_sweep`).
- Each entry is an *overlay* deep-merged onto the base config. A sweep adds `parameter`,
  `values`, optional `per_value` overrides (E8's memory requests) and `stop_at_first_failure`.
- `resolve_variant_config` produces a full `Config` per variant, then runs the normal
  validation, so a typo in an overlay fails before anything starts.
- One parameter is special: `load_generator.rate_rps` sets the Poisson profile and its mean
  inter-arrival time.

**Per repetition (class `Repetition`):**

```text
baseline ─► mps (optional) ─► api (wait ready file) ─► batch (wait ready file,
   │            │                   │                    check MPS attachment)
   │            │                   │                          │
   ▼            ▼                   ▼                          ▼
 refuse if busy GPU, live MPS,   fail fast if a child exits early or a ready
 live reservation, port taken    timeout expires
                                                               │
                window: start collector + load generator together,
                record window_start/window_end in coordinator.jsonl
                                                               │
 teardown: SIGTERM all ─► SIGKILL after 30 s ─► stop_mps (--force if anything was killed
           or the run was interrupted) ─► registry check ─► analysis ─► run_summary.json
```

**Children.** `ChildProcess` forks each child into its own process group:

- environment changes are explicit (for example the MPS variables, or clearing a stale
  `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`);
- stdout and stderr go to `<name>.log`;
- an exec failure is reported back through a pipe that closes on exec, so a missing binary
  fails immediately rather than looking like a crash.

**Coordinator signals.** SIGINT and SIGTERM set a flag. Every wait loop checks it, so an
interrupt tears down the current repetition through the same path as a normal stop. The
coordinator then exits 130.

**Events.** `coordinator.jsonl` is flushed after every event, so a post-mortem sees events
right up to the failure.

**Analysis (`run_analysis`):**

- **Batch throughput:** counts only iterations that both start and finish inside the window.
- **Queue growth:** needs at least 6 samples. The queue counts as growing if the last third of
  the window averages at least max(2, 25% of `max_queue_size`) more than the first third.
- **Sustainable verdict:**
  - client P95 at or under the target;
  - error rate at or under the limit;
  - no CUDA OOM;
  - no growing queue.

  A sweep step passes only if every repetition passes.
- **Aggregation:** median, quartiles, min and max across repetitions, written to
  `variant_summary.json`.

**E8 memory gate.** A batch-size step whose `request_mb` exceeds the batch budget or the
device headroom is skipped, with the reason recorded, rather than left to run out of memory.

### 4.9 Report generator

`scripts/make_report.py` is offline Python with matplotlib. It reads the summaries and the raw
request logs and writes `report.md`, `report_data.json` and seven figures.

It is kept out of the C++ code on purpose. The spec allows plotting scripts, the report changes
far more often than the measurement code, and the measurement code should not depend on a
plotting stack.

## 5. Cross-cutting concerns

### 5.1 Configuration

- **One model** (`Config`) serves every binary. It is loaded from YAML on top of built-in
  defaults, and command-line flags override it.
- **Unknown keys are rejected**, so a typo cannot silently fall back to a default.
- **`validate()` reports every problem at once**, one per line: percentages outside 1–100,
  non-positive sizes or durations, and so on.
- **Every run saves its resolved config** (`resolved_config.json` and the per-process copies).
  Results can be traced to the exact settings that produced them.

### 5.2 Records, identity and time

- **Run identity.** `RunContext` holds `experiment_id`, `run_id`
  (`E5_rep1_20261222T120000Z`), `repetition` and the measurement-start time point.
- **Join keys.** `JsonlWriter` adds the five join keys to every record and is thread-safe.
- **Two clocks, two jobs:**
  - `timestamp_ms` uses the system clock (UTC epoch) to line up records *across* processes;
  - `monotonic_ms` uses `steady_clock` relative to the measurement start, for durations
    *within* a process. It is negative during warm-up.
- **Warm-up is kept separate.** Warm-up records go to `warmup.jsonl` and never to the
  steady-state files.
- **Output channels.** Diagnostics go to stderr; per-request output never goes to stdout.
  The data itself lives in the files.

### 5.3 Errors and exit codes

Failures are classified, never swallowed:

| Situation | Where it surfaces |
|---|---|
| Config or usage error | Exit 1, with every validation problem listed |
| CUDA out of memory | `CudaOutOfMemory` → batch exit 3 / `oom_error`; API 500 with `cuda_out_of_memory`; counted as `cuda_oom` in the run |
| Memory admission refused | `AdmissionDenied` → exit 4 / `admission_denied` |
| API overload | 429 (queue full), 503 (not ready or draining), 504 (timeout) |
| Client could not send | `client_saturated` / `transport_error` outcomes |
| Child exits early, or isn't ready in time | Run `failed`, with the child's exit status described |
| MPS pre-flight fails, or a client didn't attach | Run `failed`; the daemon is stopped |
| Leftover reservation after a run | Reconciled and recorded in `registry_after` |

### 5.4 Resource ownership (RAII)

| Resource | Owner | Released by |
|---|---|---|
| NVML session | `GpuMonitor` | its destructor |
| SQLite connection | `MemoryAdmissionRegistry` | its destructor |
| Memory reservation | `MemoryReservation` | its destructor, or `release(reason)` |
| Worker threads | `WorkPool` | `shutdown(drain)`, called by its destructor |
| Child processes | `ChildProcess` | terminate with escalation, called by its destructor |
| MPS daemon | the coordinator's teardown | `stop_mps.sh` |

Member order inside `TenantAdmission` is deliberate: the reservation is destroyed before the
registry it lives in.

### 5.5 Concurrency rules

- **Only worker threads touch CUDA.** In the API, GPU work happens only on `WorkPool`
  workers, each with its own engine. HTTP threads only parse requests, submit them and wait.
- **Signal handlers only set flags.** The work loops check the flags between iterations.
- **No NVML on the request path.** Telemetry on latency-sensitive paths reads cached values.
- **Cross-process coordination goes through SQLite.** Its write lock is the only lock
  shared between processes.

## 6. Data layout

```text
results/<experiment>/summary.json                       per-variant status (sweeps: highest pass / first fail)
results/<experiment>/<variant>/variant_summary.json     aggregates across repetitions
results/<experiment>/<variant>/<run_id>/
  run_summary.json        status, failures, components, window, metrics, verdict, MPS, baseline
  coordinator.jsonl       lifecycle events (flushed live)
  resolved_config.json, baseline.json, mps.log, mps_preflight.json, mps_status.json
  warmup.jsonl            warm-up only
  batch_metrics.jsonl     per iteration + summary      batch_summary.json
  api_server_requests.jsonl, api_server_metrics.jsonl, api_server_summary.json
  api_requests.jsonl      client view, per request      api_load_summary.json
  gpu_metrics.csv, gpu_process_memory.csv
  <process>.log           each child's stdout/stderr
results/memory_admission.sqlite                         the shared registry
results/report/                                          report.md, report_data.json, figures/
```

## 7. Testing strategy

87 GoogleTest tests in 7 suites, all runnable without a GPU (`ctest --test-dir build`):

| Suite | Tests | Covers |
|---|---|---|
| `test_config` | 14 | defaults, YAML parsing, unknown keys, validation messages, batching and keep-warm keys |
| `test_api` | 25 | routes, 429/503/504, drain, timeouts, burst reaching the queue (backlog), port exclusivity and reuse, all workers concurrent, `take_queued`, dynamic batching (one call per queued burst, the batch cap, unchanged 429s, wrong prediction counts) |
| `test_coordinator` | 20 | plan loading, overlays and sweeps, per-value overrides, per-repetition seeds, the host-tuning check, batched and keep-warm experiments matching their twins, run analysis, `ChildProcess` (exec failure, escalation, process groups) |
| `test_memory_admission` | 10 | budget and headroom rules, concurrent admission, the pending-memory race, stale reconciliation, RAII release |
| `test_runtime` | 8 | stop policy precedence, signals, `WorkPool` |
| `test_metrics` | 5 | percentiles, summaries, ratios, Jain's index |
| `test_load_schedule` | 5 | schedule shapes, seed reproducibility |

The GPU paths are checked by running them:
- `cuda_smoke_test`;
- the MPS pre-flight;
- `wake_probe`, for keep-warm and the driver's boost behaviour;
- dry runs recorded in `docs/dry_run_batch.md` and `docs/mps.md`;
- the experiment matrix itself, where every run records its own health (`status`,
  `failures`, MPS attachment, registry state).

Several regression tests exist because a bug was found in measurement first: the listen
backlog, `SO_REUSEPORT`, and flushing coordinator events live.

## 8. Key design decisions

| Decision | Alternative rejected | Why |
|---|---|---|
| Tenants as separate processes | Both models in one process | One process means one CUDA context, which is not real multi-tenancy and changes how MPS and time-slicing behave |
| C++17 only behind a pimpl firewall | Raise the whole project to C++17 | The spec caps the standard at C++14; the firewall keeps torch's demands to one file |
| Inference passed into `ApiService` as a function | Call the engine directly | Overload, timeout and drain logic can be tested without a GPU |
| Bounded queue with an immediate 429 | Unbounded queue, or blocking | Overload becomes visible and countable, not hidden latency |
| One engine and stream per worker, warmed on its own thread | One shared engine | Engines are not thread-safe; per-thread CUDA handles otherwise land in the first request |
| Open-loop load generator with a fixed schedule | Closed loop (wait for each reply) | A closed loop slows down with the server and hides queueing |
| `client_saturated` instead of sending late | Delay the request | A late send corrupts the arrival process the experiment controls |
| SQLite with `BEGIN IMMEDIATE` and a pending-memory term | Independent startup checks | Independent checks race; the pending term sees admitted-but-unallocated memory |
| Readiness through files | Polling HTTP or parsing logs | Simple, no network calls inside the measured system, and inspectable afterwards |
| Windowed batch throughput | Total images ÷ total time | Warm-up and shutdown would distort the comparison |
| MPS attachment verified from the daemon log | Trust the environment variables | A misconfigured client silently runs without MPS |
| Report in Python, offline | Plots in C++ | Allowed by the spec; changes often; keeps plotting dependencies out of the measurement code |

## 9. Limits and extension points

- **Accounting, not isolation.** MPS caps and the registry are limits and accounting. A
  misbehaving tenant can still take memory or SMs.
- **The API's scheduler is FIFO.** Dynamic batching (above) is the one mechanism built so
  far. Further mechanisms (spec §13 Q7) would slot in at two points:
  - `WorkPool`: priorities, or deadline-aware admission;
  - the coordinator: dynamic MPS caps, or pausing the batch job while API requests are
    waiting.
- **Single GPU.** `device_id` is plumbed through everywhere, but multi-GPU is out of scope.
- **Synthetic input.** The API does not accept image payloads; adding them would add decoding
  variance, which the first prototype avoids on purpose.
