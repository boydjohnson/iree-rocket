# CI, in detail

Every workflow this repository runs, what each job does and why it is
configured the way it is. `README.md` carries the outside-facing summary --
which workflow gates what, and the live badges; this is the version for
someone changing a workflow or debugging a red run.

Four workflows, under [`.github/workflows/`](../.github/workflows).

| Workflow | Trigger | Jobs | Typical runtime |
|---|---|---|---|
| `ci.yml` -- CI | every push to `main`, every pull request | `check, build, test`; `same model, same bytes`; `cargo fmt --check` | ~1.5 min (~3 min for the determinism job, which downloads a 100 MB nightly) |
| `nightly.yml` -- Nightly artifacts | `cron 0 7 * * *` (07:00 UTC), `workflow_dispatch` | `compiler-host`, then `runtime-aarch64`; `runtime-deb` alongside | ~20 min warm ccache, up to ~3 h cold |
| `release.yml` -- Release | a `vX.Y.Z` tag (publishes); a `vX.Y.Z-rcN` tag (GitHub pre-release only); `workflow_dispatch` with a version (dry run) | `version`; `compiler-host`, `runtime-deb`; `github-release`, `crates`; `pypi`, `crates-publish` (tag only, approved) | like the nightly's two build jobs |
| `iree-build.yml` -- IREE build (reusable) | `workflow_call` only, so its runs are attributed to the caller and it has no badge of its own | one `build` job per `target` input | see above |

### CI -- `ci.yml`

The gate on every pull request. Rust only: it never configures CMake and never
builds IREE, so it cannot catch a C++ plugin or CMake break -- that is the
nightly's job.

- **`check, build, test`** (`ubuntu-latest`) -- `cargo check --workspace
  --all-targets`, then `cargo build --workspace`, then `cargo test
  --workspace` over the whole Cargo workspace (`rocket-core`,
  `rocket-plan-ffi`, `rocket-schema`, `iree-rocket-hal`, `rocket-hal-driver`,
  `rocket-compiler`). Installs `libclang-dev` first, because
  `rocket-hal-driver` and `iree-rocket-hal` both run bindgen over C headers
  (`vendor/iree-headers`, `rkt_registers.h`) from `build.rs`. Stable Rust,
  with `Swatinem/rust-cache`. The hardware tests -- the ones that open
  `/dev/accel/accel0` -- are `#[ignore]`d, so this covers the host-safe unit
  tests only; the real NPU gates are run by hand against a board
  ([developer tools](developer-tools.md#board-convolution-regression-gate)).
- **`same model, same bytes`** (`ubuntu-24.04`) -- the determinism gate from
  [device-placement-design.md](device-placement-design.md#determinism-contract):
  `tools/check_determinism.sh` compiles one input twice, the second time from
  a renamed copy in another directory, by a relative path, from another
  working directory, with a copied transform spec and on one CPU
  (`taskset -c 0`), and fails unless the two `.vmfb`s are byte-identical and
  `strings` finds no path in either. Inputs: `tools/fixtures/determinism/tiny_cnn.mlir`
  (an ONNX import that kept its node names; `make_tiny_cnn.py` beside it
  regenerates it) and the lit test `rocket_conv_layout.mlir` (no locations,
  so the parser fills in file positions), each on both arms. Then
  `tools/check_device_forms.sh` checks Phase 1 on the fixture: `--npu --cpu`
  builds the default's bytes and `--cpu` builds `--no-offload`'s, `--npu`
  alone refuses by naming its leftover dispatches. Its `--gpu` and `--npu --gpu` rows need a
  `vulkan-spirv` compiler, which no shipped build has, so it runs locally (`--gpu-row`). Then
  `rocket-compiler audit` on the fixture must name the ONNX nodes, and with
  three `--place` rules (`nodes:`, `op:`, `between:`) it must place each node
  by the last rule that matches it, report where each one ran, and reject a
  rule that matches nothing. A further row moves a node
  (`cpu nodes: /proj/*`) and checks that the conv runs on the CPU and the
  build is reproducible. A last step, `--strict names every node that fell
  back`, compiles the fixture with `--strict` and requires the failure to name
  `/head/Softmax` and `/pool/GlobalAveragePool` as running on the CPU. It needs the nightly's plugin to have
  `transform.rocket.match.npu_section` (PR #149), and every nightly since
  2026-11-29 does. `--cpu` likewise needs `rocket.no_npu` (PR #151), and the
  driver refuses an older library.
  The step `int8 in one command builds calibrate + compile's bytes` runs
  `tools/check_int8_one_command.sh` on `tools/fixtures/determinism/int8/`
  (tiny_cnn imported with `import_onnx.py --for-int8`; `make_tiny_cnn.py
  --int8` regenerates it), with no options and with `--quantize-classifier`.
  It writes 4 seeded calibration inputs, then fails unless `compile
  --data-type int8 --calibration-file` writes the same ranges file and
  `.vmfb`, byte for byte, as `calibrate` then `compile --quantize-ranges`,
  quantizes at least one conv, reuses its ranges on a second compile
  (agent-docs/compile-issues.md, issue 10), and `audit --strict-precision`
  reports every candidate the quantizer asked for at int8 as running at int8. onnxruntime comes from pip, in a
  venv. It needs the nightly's plugin to have `rocket-quantize-taps` (PR
  #176).
  This workflow builds no IREE, so the job downloads `iree-compile-x86_64`
  from the latest successful nightly on `main` (`gh run download`, hence
  `permissions: actions: read`) and copies this commit's debug
  `rocket-compiler` into that tarball's `bin/`, where it finds the library,
  `iree-lld` and the spec as a user's copy would. So it tests the *driver*
  against the last nightly's plugin and spec: a PR whose driver needs a newer
  plugin cannot pass until a nightly has one, and a PR that changes only the
  plugin or the spec is not covered until after it merges. It fails, rather
  than skips, when no nightly artifact is left (they expire after 14 days).
- **`cargo fmt --check`** (`ubuntu-latest`) -- `cargo fmt --all -- --check` on
  **nightly** rustfmt, not stable: `rustfmt.toml` sets `imports_granularity`,
  which is still unstable, and stable rustfmt would silently ignore it and
  disagree with how the code is actually formatted. A second step checks the
  Rust bindings in `rocket-runtime/rust`, their own workspace (building them
  needs the installed runtime package, which CI does not have; formatting
  does not).

There is no clippy job and no lit-test job.

### Nightly artifacts -- `nightly.yml`

Builds the three things this repo exists to produce and attaches them to the
run. All three jobs (`compiler-host`, `runtime-deb`, `runtime-aarch64`)
delegate to `iree-build.yml`; `runtime-aarch64` `needs:`
`compiler-host`, because the aarch64 configuration points `IREE_HOST_BIN_DIR`
at the host build's `tools/` for the codegen tools IREE runs on the host even
when cross-compiling. Runs overlapping an earlier nightly cancel it
(`concurrency: cancel-in-progress`) rather than fight it for the shared
ccache. `workflow_dispatch` takes a `retention-days` input, default 14.

- **`compiler-host`** -- configures the vendored `iree-src` with the Rocket
  compiler target plugin (`iree-build/configure-compiler-host.sh`, Release,
  `IREE_BUILD_TESTS=OFF`), builds it, then builds `rocket-compiler`
  separately with cargo (it `dlopen`s `libIREECompiler.so` rather than linking
  it). Packaging rewrites each tool's RUNPATH to `$ORIGIN/../lib` with
  `patchelf`, so the tarball works unpacked anywhere, and then **smoke-tests
  the packaged binary the way a user gets it**: untarred in a scratch
  directory with `env -i`, compiling a model both with and without
  `--no-offload`, with the checkout's own copy of the transform spec moved
  aside so a broken packaged lookup cannot hide behind it. Uploads
  `iree-compile-x86_64` (`bin/rocket-compiler`, `bin/iree-compile`,
  `bin/iree-lld`, `lib/libIREECompiler.so`, `share/rocket/<spec>`) and
  `iree-host-tools` (the full host `tools/` dir, for the next job). Then
  builds the `rocket-compiler` .deb from the same IREE build
  (`.github/scripts/build-debs.sh compiler`: `ROCKET_IREE_BUILD_DIR`, the
  `pkg.iree-rocket.noruntime` profile, a version naming the commit and the
  IREE pin), installs it with apt, runs `debian/tests/smoke` against it and
  uploads `rocket-compiler-deb-amd64`. It also builds the same compiler as a
  pip wheel (`tools/build_wheel.py`, `pip/`), smoke-tests it, and uploads
  `rocket-compiler-wheel-x86_64`. Default timeout 330 min -- deliberately under GitHub's 6 h ceiling, so a build that
  runs long still reaches its ccache save step.
- **No `compiler-aarch64`.** A native arm64 compiler job
  (`iree-compile-aarch64`, `rocket-compiler-deb-arm64`) ran briefly in
  2026-11 and was dropped: its cold LLVM build on `ubuntu-24.04-arm` took
  2h40m+, the runner died near the end in two of three runs (likely memory
  starvation, not the 330 min timeout), and a dead runner never reaches the
  ccache save, so it never warmed up. `iree-build.yml` still takes
  `target: compiler-host` with `runner: ubuntu-24.04-arm` if one is needed.
- **`runtime-aarch64`** -- unpacks `iree-host-tools` back into
  `iree-build/build/`, installs the `gcc`/`g++-aarch64-linux-gnu` cross
  toolchain, configures with `iree-build/configure-runtime-aarch64.sh`
  (Release, `IREE_ENABLE_WERROR_FLAG=OFF`, tests **on** -- that is what builds
  the CTS) and builds `iree-run-module` / `iree-benchmark-module` with the
  Rocket HAL driver statically linked. Then `cargo test --workspace --release
  --target aarch64-unknown-linux-gnu --no-run` for the crates' own libtest
  binaries, which the CMake build never produces. Installs the
  `IreeRocketRuntime` component (rocket-runtime/: `libiree_rocket_runtime.{so,a}`,
  headers, pkg-config and CMake files), link-tests its `embed.cc` sample
  through both `.pc` files and builds the Rust bindings (`rocket-runtime/rust`,
  every target) against the unpacked package -- link only, the runner cannot
  run aarch64. Uploads
  `iree-runtime-aarch64`, `iree-rocket-runtime-aarch64`, `rocket-cts-aarch64`
  (the non-executable HAL CTS categories) and `rocket-rust-tests-aarch64`, the
  last two with a `RUN.md` saying how to run them on the board. Timeout
  120 min: no LLVM here.
- **`runtime-deb`** (`ubuntu-24.04-arm`) -- the runtime's Debian packages,
  natively: `.github/scripts/build-debs.sh runtime`, the
  `pkg.iree-rocket.nocompiler` profile. The checkout takes only the three IREE
  submodules the runtime reads (flatcc, benchmark, googletest), so no LLVM is
  cloned or built. debian/rules runs a VMVX function through
  `rocket-run-module`, static and shared; the job then installs the three
  packages with apt and runs `debian/tests/runtime-smoke` and
  `runtime-link`. There is no NPU on the runner, so NPU work is checked on
  the board, not here. Uploads `iree-rocket-runtime-debs-arm64`. Timeout
  60 min.

A nightly that fails with *"the hosted runner lost communication with the
server"* and no failed step lost its runner mid-build (the LLVM compile is the
usual place); it is not a repo break. Re-run it -- the retry restores the last
successful run's ccache, so it is warm.

Every artifact is a single `.tar.gz` -- `actions/upload-artifact` zips its
input and the zip round-trip drops the executable bit. Each carries a
`VERSION.txt` naming the repo SHA, the `iree-src` pin and the run URL.

### Release -- `release.yml`

Issue #218 scopes what a release ships: the `rocket-compiler` wheel (PyPI),
the runtime's `libiree-rocket-runtime<N>` and `-dev` `.deb`s (on the GitHub
release), and the `rocket-runtime-sys` / `rocket-runtime` crates
(crates.io). Not the `rocket-compiler` or `iree-rocket-tools` `.deb`s.

- `version` checks the tag (or the dry run's input) is every package's
  version: `rocket-compiler/Cargo.toml`, the crates' workspace,
  `debian/changelog` (`<version>-1`, not `UNRELEASED`) and the safe crate's
  `=<version>` pin on the sys crate. Seconds, so a mismatch fails before
  hours of build.
- `compiler-host` and `runtime-deb` are the nightly's jobs with
  `release-version` set: the wheel takes the version exactly instead of
  `<base>.dev<stamp>`, and `build-debs.sh` keeps the changelog's version
  instead of `<base>~git<stamp>` (and refuses one that does not match).
- `github-release` collects the wheel and the two runtime `.deb`s with
  `SHA256SUMS`, runs `twine check --strict`, and (tag only) creates a
  **draft** release from `release-notes/vX.Y.Z.md`. The notes are written
  ahead and reviewed by PR; `version` refuses a final tag whose notes file is
  missing or still has a `TODO(release)` marker (a dry run only warns).
- `crates` installs the release's runtime `.deb`s on an arm64 runner,
  regenerates the sys crate's checked-in bindings and diffs them, then runs
  `cargo publish --workspace --dry-run`, which verifies both crates against
  the installed package (pkg-config, system library directory).
- **Release candidates.** A `vX.Y.Z-rcN` tag builds from the same files
  (which keep saying `X.Y.Z`) with each format's own candidate spelling --
  wheel `X.Y.Zrc<N>`, `.debs` `X.Y.Z~rc<N>-1` -- and publishes a GitHub
  **pre-release** with them at once. PyPI and crates.io are skipped: neither
  lets a version be reused, and a GitHub release can be deleted. For both
  apt and pip a nightly sorts before rc1, rc1 before rc2, and every
  candidate before the release.
- `pypi` (trusted publishing) and `crates-publish` (`CARGO_REGISTRY_TOKEN`,
  since crates.io's trusted publishing cannot create a crate) run only for a
  final tag, each in its own environment (`pypi`, `crates-io`) so they wait for
  approval.

One-time setup outside the repository: a pending trusted publisher on PyPI
for `rocket-compiler` (workflow `release.yml`, environment `pypi`); the two
environments with required reviewers; the token in `crates-io`.

After a release, give `debian/changelog` a new `UNRELEASED` entry for the
next version, so the nightlies' `<base>~git...` sorts after the release.

### IREE build (reusable) -- `iree-build.yml`

One `build` job, parameterized by `target` (`compiler-host`,
`runtime-aarch64` or `runtime-deb`); an unknown value fails the job up front,
since every build step is gated on it and a typo would otherwise produce a
green job that built nothing. So does `runtime-aarch64` on an arm runner, and
`runtime-deb` on anything but one. `compiler-host` builds for whatever the
`runner` is. Inputs worth knowing about:

| Input | Default | Why |
|---|---|---|
| `runner` | `ubuntu-24.04` | Pinned, never `ubuntu-latest`: the image's glibc becomes the floor of every binary built on it, and `ubuntu-latest` moved to 26.04 (glibc 2.43) in November 2026, after which no artifact ran on either consumer. |
| `max-glibc` | `2.39` | Ceiling on the newest `GLIBC_x.y` symbol a shipped binary may require. `.github/scripts/check-glibc-ceiling.sh` fails the job above it, before upload, rather than letting it fail in a user's shell. At or under both consumers: the developer host (Ubuntu 24.04, 2.39) and the board (Debian 13, 2.41). |
| `timeout-minutes` | 330 | Under GitHub's hard 6 h ceiling so the ccache save still runs. |
| `retention-days` | 14 | Artifact retention. |

ccache does the heavy lifting: the key is per target and runner, then keyed on
the **`iree-src` submodule SHA** (not `github.sha`, which would throw away the whole LLVM build on every
unrelated Rust commit) plus the configure scripts, with
restore-keys that deliberately fall back across IREE bumps. Restore and save
are separate steps rather than `actions/cache`, so a build that fails or times
out still banks the objects it did compile. Each target/runner pair gets its
own cache (3 GB per `compiler-host` runner, 1 GB `runtime-aarch64`, 500 MB
`runtime-deb`; 4.5 GB for the three nightly jobs) to stay under the 10 GB
per-repo budget -- otherwise the jobs evict each other's LLVM objects every
run.
