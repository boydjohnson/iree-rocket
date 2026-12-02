# Driver settings without environment variables: design note

Status: **proposal, not built.** Post-0.1.0 (issue #218); runtime API v1 stays
frozen for the release.

## Problem

The Rocket HAL driver reads 56 `ROCKET_*` environment variables (counting the
four `ROCKET_INT4_*` separately). None of them can be set through the C or Rust
runtime API, and the driver ignores IREE device params (`driver.rs`: "no
path/param parsing yet"). 29 are cached in a `OnceLock` on first read, so they
are effectively process-wide and set-once. An application has to `setenv`
before creating a session. That is racy with other threads and `unsafe` in
Rust 2024.

## 1. Inventory

"When read":
- **device**: read in `device::create` or in something it builds per device, such as the
  `BufferCache` or the worker threads.
- **once**: `OnceLock`, fixed by the first read in the process.
- **plan**: re-read every time a conv is planned.

### (a) Application settings

| Variable | Default | When read | Notes |
|---|---|---|---|
| `ROCKET_NPU_CORES` | `auto` (one context per core, 3 on RK3588); `1..=8` | device | `pool.rs::requested_contexts` |
| `ROCKET_PLACEMENT` | `home`; or `round-robin`/`rr` | device | `pool.rs::requested_placement` |
| `ROCKET_HOST_CPUS` | highest-`cpu_capacity` CPUs; `off`, or a `taskset -c` list | once | CPUs the NPU worker threads are pinned to (`cpu_affinity.rs`) |
| `ROCKET_PIN_WORKERS` | on; `0` = each worker takes the whole preferred set | device (per worker start) | |
| `ROCKET_BUFFER_CACHE_MB` | 256 | device | IREE buffer reuse cache, per device |
| `ROCKET_WEIGHT_CACHE_MB` | 256 + 512 x (contexts - 1) | once | Process-wide cache shared by every device |
| `ROCKET_SCRATCH_POOL_MB` | 256 x contexts | once | Process-wide pool shared by every device |
| `ROCKET_PROFILE` | off; `1` = phase report, `trace` = per-event | once | Report goes to stderr at device destroy and `atexit` |
| `ROCKET_DISPATCH_TIMES` | off | once | Per-dispatch timing lines on stderr |

### (b) Safety switches and off switches for recent features

| Variable | Default | When read | What it reverts |
|---|---|---|---|
| `ROCKET_BUFFER_CACHE` | on; `0` = no cache | device | Buffer reuse |
| `ROCKET_BUFFER_ORDERED` | on; `0` | device | P17 program-order frontier |
| `ROCKET_DEFERRED_SCRATCH` | on; `0` | once | P16 execute-time scratch |
| `ROCKET_SCRATCH_POOL` | on; `0` | once | Scratch pooling |
| `ROCKET_SYNC_CONSTANTS` | off; `1` = `FINI_BO` constants every dispatch | once | P3 sync-once |
| `ROCKET_WEIGHT_CACHE` | on; `0`, `verify` | once | Packed-coefficient reuse |
| `ROCKET_BIAS_CACHE` | on; `0`, `verify` | once | P14 lever 6 bias reuse |
| `ROCKET_PLAN_MEMO` | on; `0` | once | Per-site plan memo |
| `ROCKET_FANOUT` | on; `0` | once | All multi-context fan-out |
| `ROCKET_SLICE_FANOUT` | on; `0` | once | Channel-slice fan-out |
| `ROCKET_FANOUT_DIRECT_WEIGHTS` | off; `1` | once | Pre-P11 weight copy on tile fan-out |
| `ROCKET_SLICE_SPLIT` | on; `0` | once | P11 GEMV split policy |
| `ROCKET_SLICE_SPLIT_MIN_KB` | 1024 | once | Floor for the split above |
| `ROCKET_JOB_PER_TILE` | off; `1` | once | C4 multi-task jobs |
| `ROCKET_QUIESCE_ALL` | off; `1` | once | Retired quiesce dwell |
| `ROCKET_QUIESCE_DEPTHWISE` | off; `1` | once | Same, depthwise only |
| `ROCKET_MATMUL_INPUT` | row-major in place; `packed` | once | Old input packing |
| `ROCKET_MATMUL_OUTPUT` | row-major; `cube` | once | Old cube output |

### (c) Developer probes and debug dumps

| Variable | Default | When read |
|---|---|---|
| `ROCKET_ALLOC_LOG` | off; `1` | once |
| `ROCKET_BUFFER_TRACE` | off; `1` | once |
| `ROCKET_LAYOUT` | off; `debug` | once |
| `ROCKET_DUMP_REGSET` | off | once |
| `ROCKET_LEAK_REGCMD` | off | once |
| `ROCKET_PRE_POOL_DWELL_MS` | unset | once |
| `ROCKET_WEIGHTS_REFERENCE_PACKER` | unset (rocket-core) | once |
| `ROCKET_ALLOW_UNBACKED_CHANNELS` | unset (rocket-core, also the compiler) | plan |
| `ROCKET_ALLOW_LARGE_KERNEL_PROBING` | unset (rocket-core, also the compiler) | plan |
| `ROCKET_FEATURE_GRAINS`, `_MAX`, `_MIN_CIN` | unset | plan |
| `ROCKET_ACC_SURF_ADD`, `_SURF_ADD_MIN_CIN`, `_SIZE_E`, `_SIZE_E_MIN_CIN`, `_SURF_MULT`, `_MC_SURF_OUT` | unset | plan |
| `ROCKET_ACC_BS_ENGAGE`, `ROCKET_ACC_OD_ENGAGE`, `ROCKET_ACC_BRDMA` | off | plan |
| `ROCKET_ACC_VENDOR` | unset | once |
| `ROCKET_INT4_{OUT_PRECISION,MC_SURF_OUT,SIZE_E,SURF_ADD}` | unset | plan |
| `ROCKET_OW_SRC`, `ROCKET_CPEND`, `ROCKET_BS_OW_OP` | unset | plan |

## 2. API

### One mechanism: IREE device params

The driver parses the `params` that IREE already passes to
`create_device_by_id` and `create_device_by_path`. It turns them into a
`DeviceSettings` and hands that to `device::create`, which resolves every field
once, in this order: **param, then env, then default**. An unknown key, or a
value that doesn't parse, fails device creation with `INVALID_ARGUMENT` and
names the key. Today a bad env value only warns. Both API paths below end up
here, and so does the command line, for free:

```
iree-run-module --device='rocket://?cores=1&placement=round-robin' --device=local-task ...
```

Keys in this phase: `cores`, `placement`, `host_cpus`, `pin_workers`,
`buffer_cache_mb`, `weight_cache_mb`, `scratch_pool_mb`.

### C: an additive entry point; `rocket_runtime_session_options_t` is untouched

```c
// Keys for rocket_runtime_session_create_with_npu_params. Values are strings.
#define ROCKET_RUNTIME_NPU_PARAM_CORES            "cores"           // "auto" | "1".."8"
#define ROCKET_RUNTIME_NPU_PARAM_PLACEMENT        "placement"       // see values below
#define ROCKET_RUNTIME_NPU_PARAM_HOST_CPUS        "host_cpus"       // "auto" | "off" | "4-7"
#define ROCKET_RUNTIME_NPU_PARAM_PIN_WORKERS      "pin_workers"     // "1" | "0"
#define ROCKET_RUNTIME_NPU_PARAM_BUFFER_CACHE_MB  "buffer_cache_mb" // decimal MiB
#define ROCKET_RUNTIME_NPU_PARAM_WEIGHT_CACHE_MB  "weight_cache_mb"
#define ROCKET_RUNTIME_NPU_PARAM_SCRATCH_POOL_MB  "scratch_pool_mb"
#define ROCKET_RUNTIME_NPU_PLACEMENT_HOME         "home"
#define ROCKET_RUNTIME_NPU_PLACEMENT_ROUND_ROBIN  "round-robin"
#define ROCKET_RUNTIME_NPU_CORES_AUTO             "auto"

// rocket_runtime_session_create plus settings for the NPU device. Ignored
// under ROCKET_RUNTIME_DEVICES_CPU_ONLY. A key not given here falls back to
// its ROCKET_* environment variable, then to the default.
IREE_API_EXPORT iree_status_t rocket_runtime_session_create_with_npu_params(
    iree_runtime_instance_t* instance,
    const rocket_runtime_session_options_t* options,
    iree_host_size_t npu_param_count, const iree_string_pair_t* npu_params,
    iree_allocator_t host_allocator, rocket_runtime_session_t** out_session);
```

The session calls `iree_hal_driver_create_device_by_path` with the pairs as
they are, so nothing has to be URI-escaped. `ROCKET_RUNTIME_API_VERSION` stays
at 1: the change is a new symbol, the existing ABI is untouched, and the macro
is documented as bumping only on an incompatible change.

**Why string pairs rather than a versioned `struct_size` struct:**
- The driver has to parse string params for the URI form anyway, so this gives
  one parser and one set of error messages.
- Adding a setting later is a new macro, with no struct or ABI change.
- An older library given a newer key fails and names the key. It doesn't
  silently ignore it.

The cost: C callers write `"2"` instead of `2`. A typed
`rocket_runtime_npu_options_t { size_t struct_size; ... }` that the library
converts to the same pairs would be the alternative.

### Rust: a typed builder

```rust
let options = SessionOptions::new().npu(
    NpuOptions::new()
        .cores(NpuCores::Count(2))          // or NpuCores::Auto
        .placement(NpuPlacement::RoundRobin)
        .host_cpus(HostCpus::List(vec![4, 5, 6, 7]))
        .weight_cache_mb(1024),
);
```

`NpuOptions` serializes to the pairs above and calls the new C function.
`SessionOptions` has all-public fields today, so adding `npu` breaks code that
builds it with a struct literal. The crate is at 0.1, so this goes into 0.2.0,
and `SessionOptions` becomes `#[non_exhaustive]` at the same time so the next
field breaks nothing.

## 3. Per-device plumbing

| Setting | Becomes |
|---|---|
| `cores`, `placement`, `pin_workers`, `buffer_cache_mb` | Fields of `DeviceSettings`, read in `device::create`; no direct env read left in the code that uses them |
| `host_cpus` | The `OnceLock` in `cpu_affinity::preferred` goes; `WorkerPool::new` takes the resolved CPU set |
| `weight_cache_mb`, `scratch_pool_mb` | The caches are process-wide by construction (one cache, keyed by context, shared across devices). The budget moves from a `OnceLock` to an atomic that each `device::create` raises to its resolved value: **max over devices created so far**, so a later default session never shrinks an earlier session's explicit budget. This also fixes a latent issue: today the default is frozen by the first cache use, so a second device with more cores doesn't grow it. |

To let tests check that a setting reached the device without new API,
`query_i64` gains category `rocket.device` with keys `npu_contexts`,
`placement` (0 = home, 1 = round-robin), `weight_cache_bytes` and
`scratch_pool_bytes`. Callers reach it through IREE's own
`iree_hal_device_query_i64`.

## Open choices (my recommendation first)

1. **(b) stays env-only, and isn't accepted as a device param.** Each switch is
   an escape hatch for one recent feature and should be deleted once that
   feature has proven out. An API key would make it a compatibility promise.
2. **`ROCKET_PROFILE` and `ROCKET_DISPATCH_TIMES` stay env-only for now.** Both
   are process-wide by construction: an `atexit` report summed over every
   device, and a hot-path check with no device handle. Their output is stderr
   text, which isn't an API. The right API is a later stats query, not a
   toggle.
3. **(c) stays env-only, unchanged.**
4. **C shape: string pairs**, as above, rather than a typed `struct_size`
   struct.

## Tests

- **Host, `rocket-hal-driver`:** unit tests for param parsing and for the
  param > env > default precedence. The env lookup is injected as a closure,
  so the tests never call `set_var`.
- **Board, C** (`rocket-runtime/test/npu_params_test.c`, CTest):
  - `cores=1`/`placement=home` and `cores=2`/`placement=round-robin`, read back
    through `query_i64`.
  - With `ROCKET_NPU_CORES=3` set in that process before the session, `cores=1`
    still wins.
  - An unknown key returns `INVALID_ARGUMENT`.
- **Board, Rust** (`rocket-runtime/tests/npu_options.rs`): the same checks
  through `NpuOptions`.

## Docs

The tables above become `rocket-hal-driver/SETTINGS.md`: every variable, its
category, default, when it's read, and its API key if it has one.
`rocket-runtime/README.md` and the top-level README link to it. This note
becomes the PR description and is deleted from the tree.
