#!/usr/bin/env python3
"""Build the rocket-compiler wheel (pip/) from a finished compiler build.

    tools/build_wheel.py --from iree-compile-x86_64.tar.gz
    tools/build_wheel.py --iree-build iree-build/build

`--from` takes the nightly `iree-compile-x86_64` artifact, as the .tar.gz or
unpacked. That is the build to publish: its job pins the glibc it links
against (iree-build.yml, `max-glibc`) and has already rewritten iree-lld's
RUNPATH. `--iree-build` takes a local compiler-host tree, for trying the
wheel out; its iree-lld gets a copy with the RUNPATH rewritten here (needs
patchelf), and the platform tag says whatever glibc this machine linked
against. A tree that links liblzma, as one configured with liblzma-dev
installed does, is refused: no manylinux wheel may take liblzma from the
system.

The extension module (`rocket-compiler-py`) is built here with cargo, from
this checkout, unless `--extension` names one already built. It is the
rocket-compiler library, so build it from the commit the compiler library
was built from, as the nightly job does.

Staged into pip/src/rocket_compiler/ for the build, and removed again once
it is done, failed or not (`unstage`):

    _compiler.abi3.so                the extension module
    _native/bin/iree-lld             the tarball layout, which the extension
    _native/lib/libIREECompiler.so   resolves (`rocket_compiler::
    _native/share/rocket/<spec>      set_package_dir`, PACKAGED_*)
    _version.py

plus pip/LICENSE and pip/LLVM-exception.txt. Left behind, the staged
extension would shadow the checkout's own cargo build: `tools/rocket`
imports `rocket_compiler._compiler` before it looks in target/.

Then checks, before building anything:

  * every ELF needs only libraries a manylinux wheel may take from the
    system, and the platform tag is `manylinux_2_<N>_<arch>`, where 2.N is
    the newest GLIBC symbol version any of them needs;
  * the `iree-base-compiler==X` pin in pip/pyproject.toml is the IREE the
    library was built from: tag vX in iree-src must be the commit the build
    names (the tarball's VERSION.txt, or iree-src HEAD for a local build).
    With no iree-src checkout to ask, it warns instead, or fails under
    `--require-pin-check`.

The version is rocket-compiler's Cargo version plus `.dev<build date>`
unless `--version` says otherwise.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PIP = REPO / "pip"
PACKAGE = PIP / "src" / "rocket_compiler"
SPEC_NAME = "rocket_conv2d_transform_spec.mlir"
SPEC_SRC = REPO / "rocket-compiler-plugin" / "target" / "Rocket" / SPEC_NAME

# What a manylinux wheel may leave to the system (PEP 599's list, the part
# these binaries could plausibly need), plus the library this wheel carries.
ALLOWED_NEEDED = re.compile(
    r"^(libc|libm|libdl|librt|libpthread|libstdc\+\+|libgcc_s|ld-linux-[\w-]+|"
    r"ld-linux)\.so(\.\d+)*$|^libIREECompiler\.so$"
)

# PyPI's default per-file limit. Larger needs a limit increase from PyPI.
PYPI_FILE_LIMIT = 100 * 1024 * 1024


def fail(message: str) -> None:
    raise SystemExit(f"build_wheel: error: {message}")


def warn(message: str) -> None:
    print(f"build_wheel: warning: {message}", file=sys.stderr)


def run(*cmd: str, **kwargs) -> str:
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs).stdout


class Inputs:
    """The files a build provides, and what it says about where it came from."""

    def __init__(self, lib: Path, lld: Path, spec: Path,
                 iree_sha: str | None, built: dt.date, relink_lld: bool):
        self.extension: Path | None = None
        self.lib = lib
        self.lld = lld
        self.spec = spec
        self.iree_sha = iree_sha
        self.built = built
        self.relink_lld = relink_lld


def from_tarball(path: Path, scratch: Path) -> Inputs:
    if path.is_file():
        with tarfile.open(path) as tar:
            tar.extractall(scratch, filter="data")
        roots = [p for p in scratch.iterdir() if p.is_dir()]
        if len(roots) != 1:
            fail(f"{path}: expected one top-level directory, found {len(roots)}")
        root = roots[0]
    else:
        root = path
    version_txt = root / "VERSION.txt"
    iree_sha, built = None, dt.datetime.now(dt.timezone.utc).date()
    if version_txt.is_file():
        text = version_txt.read_text()
        if m := re.search(r"^iree-src:\s+([0-9a-f]{40})", text, re.M):
            iree_sha = m.group(1)
        if m := re.search(r"^built:\s+(\d{4}-\d{2}-\d{2})", text, re.M):
            built = dt.date.fromisoformat(m.group(1))
    else:
        warn(f"{root} has no VERSION.txt: cannot tell which IREE it was built from")
    return Inputs(
        lib=root / "lib" / "libIREECompiler.so",
        lld=root / "bin" / "iree-lld",
        spec=root / "share" / "rocket" / SPEC_NAME,
        iree_sha=iree_sha,
        built=built,
        relink_lld=False,
    )


def from_build(build: Path, iree_src: Path | None) -> Inputs:
    sha = None
    if iree_src is not None:
        sha = run("git", "-C", str(iree_src), "rev-parse", "HEAD").strip()
    return Inputs(
        lib=build / "lib" / "libIREECompiler.so",
        lld=build / "tools" / "iree-lld",
        spec=SPEC_SRC,
        iree_sha=sha,
        built=dt.datetime.now(dt.timezone.utc).date(),
        relink_lld=True,
    )


def find_iree_src(explicit: Path | None) -> Path | None:
    """The iree-src checkout: the given one, this checkout's submodule, or --
    in a git worktree, whose submodules are usually not checked out -- the
    main checkout's."""
    if explicit is not None:
        if not (explicit / ".git").exists():
            fail(f"--iree-src {explicit} is not a git checkout")
        return explicit
    candidates = [REPO / "iree-build" / "iree-src"]
    common = run("git", "-C", str(REPO), "rev-parse", "--path-format=absolute",
                 "--git-common-dir").strip()
    candidates.append(Path(common).parent / "iree-build" / "iree-src")
    for candidate in candidates:
        if (candidate / ".git").exists():
            return candidate
    return None


def check_iree_pin(inputs: Inputs, iree_src: Path | None, required: bool) -> str:
    pyproject = (PIP / "pyproject.toml").read_text()
    m = re.search(r'"iree-base-compiler==([^"]+)"', pyproject)
    if not m:
        fail("pip/pyproject.toml has no iree-base-compiler==<version> pin")
    pin = m.group(1)
    unchecked = fail if required else warn
    if inputs.iree_sha is None:
        unchecked(f"iree-base-compiler=={pin} not checked: the build does not say which IREE it is")
        return pin
    if iree_src is None:
        unchecked(f"iree-base-compiler=={pin} not checked: no iree-src checkout (--iree-src) "
             f"to resolve tag v{pin}; the build is IREE {inputs.iree_sha[:12]}")
        return pin
    try:
        tagged = run("git", "-C", str(iree_src), "rev-parse", f"v{pin}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        fail(f"iree-src {iree_src} has no tag v{pin} (from the iree-base-compiler pin)")
    if tagged != inputs.iree_sha:
        fail(f"the library was built from IREE {inputs.iree_sha[:12]}, but "
             f"iree-base-compiler=={pin} is v{pin} = {tagged[:12]}: bump the pin in "
             "pip/pyproject.toml with the iree-src submodule")
    return pin


def elf_report(path: Path) -> tuple[str, list[str], str | None]:
    """(machine, NEEDED libraries, newest GLIBC_ version) of one ELF file."""
    header = run("readelf", "-h", str(path))
    machine = re.search(r"Machine:\s+(.+)", header).group(1).strip()
    dynamic = run("readelf", "-d", str(path))
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic)
    versions = run("readelf", "-V", "--wide", str(path))
    glibc = sorted(set(re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", versions)),
                   key=lambda v: tuple(int(x) for x in v.split(".")))
    return machine, needed, glibc[-1] if glibc else None


def platform_tag(elves: list[Path]) -> str:
    arches = {"Advanced Micro Devices X86-64": "x86_64", "AArch64": "aarch64"}
    machines, newest = set(), (2, 17)
    for elf in elves:
        machine, needed, glibc = elf_report(elf)
        machines.add(machine)
        foreign = [lib for lib in needed if not ALLOWED_NEEDED.match(lib)]
        if foreign:
            fail(f"{elf.name} needs {', '.join(foreign)}, which a manylinux wheel cannot "
                 "take from the system (a local build with LZMA on? use the nightly tarball)")
        if glibc:
            newest = max(newest, tuple(int(x) for x in glibc.split(".")[:2]))
    if len(machines) != 1 or next(iter(machines)) not in arches:
        fail(f"staged binaries are for {sorted(machines)}, not one known architecture")
    return f"manylinux_{newest[0]}_{newest[1]}_{arches[machines.pop()]}"


def cargo_version() -> str:
    text = (REPO / "rocket-compiler" / "Cargo.toml").read_text()
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def build_extension() -> Path:
    """`cargo build -p rocket-compiler-py --release`; returns the library."""
    metadata = run("cargo", "metadata", "--format-version", "1", "--no-deps",
                   "--manifest-path", str(REPO / "Cargo.toml"))
    target = Path(re.search(r'"target_directory":"([^"]+)"', metadata).group(1))
    print("build_wheel: building the extension module (cargo build -p rocket-compiler-py)")
    subprocess.run(["cargo", "build", "-p", "rocket-compiler-py", "--release", "--locked"],
                   check=True, cwd=REPO)
    return target / "release" / "lib_compiler.so"


def check_present(inputs: Inputs) -> None:
    for path in (inputs.extension, inputs.lib, inputs.lld, inputs.spec):
        if not path.is_file():
            fail(f"missing {path}")
    if inputs.relink_lld and not shutil.which("patchelf"):
        fail("--iree-build needs patchelf, to point the staged iree-lld at ../lib")


def stage(inputs: Inputs, version: str, strip: bool) -> None:
    native = PACKAGE / "_native"
    # _tools/ held the import scripts before they were the importer package.
    for directory in (native, PACKAGE / "_tools"):
        shutil.rmtree(directory, ignore_errors=True)
    (native / "bin").mkdir(parents=True)
    (native / "lib").mkdir()
    (native / "share" / "rocket").mkdir(parents=True)

    elves = [
        Path(shutil.copy2(inputs.extension, PACKAGE / "_compiler.abi3.so")),
        Path(shutil.copy2(inputs.lld, native / "bin" / "iree-lld")),
        Path(shutil.copy2(inputs.lib, native / "lib" / "libIREECompiler.so")),
    ]
    shutil.copy2(inputs.spec, native / "share" / "rocket" / SPEC_NAME)
    if inputs.relink_lld:
        # libIREECompiler.so runs <its dir>/../bin/iree-lld (IREE's
        # findToolFromDylibDir); a build tree's copy has an absolute RUNPATH.
        run("patchelf", "--set-rpath", "$ORIGIN/../lib", str(elves[1]))
    if strip:
        # Debug info only: the extension is built with debug = true (47 MB
        # -> 3 MB), and the library sheds a few MB toward PyPI's limit.
        for elf in elves:
            run("strip", "--strip-debug", str(elf))
    for elf in elves:
        elf.chmod(0o755)

    for name in ("LICENSE", "LLVM-exception.txt"):
        shutil.copy2(REPO / name, PIP / name)
    (PACKAGE / "_version.py").write_text(
        f'# Written by tools/build_wheel.py.\n__version__ = "{version}"\n')


def unstage() -> None:
    """Removes what `stage` put into the source tree."""
    shutil.rmtree(PACKAGE / "_native", ignore_errors=True)
    for path in (PACKAGE / "_compiler.abi3.so", PACKAGE / "_version.py",
                 PIP / "LICENSE", PIP / "LLVM-exception.txt"):
        path.unlink(missing_ok=True)


def build(platform: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    before = set(out.glob("*.whl"))
    env = dict(os.environ, ROCKET_WHEEL_PLATFORM=platform)
    if shutil.which("uv"):
        cmd = ["uv", "build", "--wheel", str(PIP), "--out-dir", str(out)]
    else:
        cmd = [sys.executable, "-m", "build", "--wheel", str(PIP), "--outdir", str(out)]
    subprocess.run(cmd, check=True, env=env)
    made = sorted(set(out.glob("*.whl")) - before, key=lambda p: p.stat().st_mtime)
    if not made:
        # Same version and tag as an existing file: the build replaced it.
        made = sorted(out.glob(f"*{platform}.whl"), key=lambda p: p.stat().st_mtime)
    return made[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from", dest="tarball", type=Path,
                        help="nightly iree-compile-<arch> artifact (.tar.gz or unpacked)")
    source.add_argument("--iree-build", type=Path, help="local compiler-host build tree")
    parser.add_argument("--extension", type=Path,
                        help="an already built rocket-compiler-py library (lib_compiler.so); "
                        "default: build it from this checkout with cargo")
    parser.add_argument("--iree-src", type=Path,
                        help="iree-src checkout for the pin check (default: the submodule)")
    parser.add_argument("--version", help="wheel version (default: <cargo>.dev<build date>)")
    parser.add_argument("--require-pin-check", action="store_true",
                        help="fail, rather than warn, when the pin cannot be checked (CI)")
    parser.add_argument("--no-strip", action="store_true", help="keep debug info")
    parser.add_argument("--out", type=Path, default=PIP / "dist")
    args = parser.parse_args()

    iree_src = find_iree_src(args.iree_src)
    with tempfile.TemporaryDirectory(prefix="rocket-wheel-") as scratch:
        if args.tarball is not None:
            inputs = from_tarball(args.tarball.resolve(), Path(scratch))
        else:
            inputs = from_build(args.iree_build.resolve(), iree_src)
        inputs.extension = args.extension.resolve() if args.extension else build_extension()
        check_present(inputs)
        # Stripping and the RUNPATH rewrite change neither NEEDED nor the
        # GLIBC versions, so the inputs answer for the staged copies.
        platform = platform_tag([inputs.extension, inputs.lld, inputs.lib])
        pin = check_iree_pin(inputs, iree_src, args.require_pin_check)
        version = args.version or f"{cargo_version()}.dev{inputs.built:%Y%m%d}"
        try:
            stage(inputs, version, strip=not args.no_strip)
            print(f"build_wheel: rocket-compiler {version}, {platform}, "
                  f"iree-base-compiler=={pin}")
            wheel = build(platform, args.out.resolve())
        finally:
            unstage()
    size = wheel.stat().st_size
    print(f"build_wheel: {wheel} ({size / 2**20:.1f} MiB)")
    if size > PYPI_FILE_LIMIT:
        warn("over PyPI's default 100 MiB per-file limit: needs a limit increase to upload")


if __name__ == "__main__":
    main()
