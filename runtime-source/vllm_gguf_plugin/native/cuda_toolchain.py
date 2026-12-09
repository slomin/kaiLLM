# SPDX-License-Identifier: Apache-2.0
"""Probe CUDA/host-header declarations without editing the installed toolkit."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

CONTRACT = "stock-first-rsqrt-declaration-probe-v1"
PROBE = """#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
__global__ void header_probe(float* y, const float* x) {
    y[0] = rsqrtf(x[0]);
}
"""
FLAGS = ("-O3", "-std=c++17", "-Xcompiler=-fPIC", "-gencode=arch=compute_86,code=sm_86")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda: stream.read(8 << 20), b""):
            h.update(value)
    return h.hexdigest()


def run(command):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C", "LANG": "C"},
    )


def compiler_identity(nvcc):
    version = run([str(nvcc), "--version"])
    if version.returncode:
        raise RuntimeError("Cannot query the selected CUDA compiler")
    drivers = []
    names = [os.getenv("NVCC_CCBIN", ""), "g++", "gcc"]
    for variable in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        options = shlex.split(os.getenv(variable, ""))
        for i, option in enumerate(options):
            if option in ("-ccbin", "--compiler-bindir") and i + 1 < len(options):
                names.append(options[i + 1])
            elif option.startswith(("-ccbin=", "--compiler-bindir=")):
                names.append(option.split("=", 1)[1])
    seen = set()
    for name in filter(None, names):
        path = Path(name)
        if path.is_dir():
            path = path / "g++"
        elif not path.is_file():
            located = shutil.which(name)
            if located is None:
                continue
            path = Path(located)
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        info = {"path": str(path), "sha256": digest(path)}
        implementation = run([str(path), "-print-prog-name=cc1plus"])
        cc1 = Path(implementation.stdout.strip())
        if implementation.returncode == 0 and cc1.is_file():
            info["cc1plus"] = {"path": str(cc1.resolve()), "sha256": digest(cc1)}
        drivers.append(info)
    return {
        "invocation": str(Path(nvcc).absolute()),
        "path": str(Path(nvcc).resolve()),
        "sha256": digest(nvcc),
        "version": version.stdout.strip(),
        "host_compilers": drivers,
        "flags_environment": {
            k: v
            for k, v in os.environ.items()
            if k.startswith("NVCC_") or k == "CUDAHOSTCXX"
        },
    }


def dependency_identity(nvcc, include, work):
    source = work / "dependency-probe.cu"
    source.write_text(PROBE)
    result = run([str(nvcc), *FLAGS, "-I", str(include), "-M", str(source)])
    if result.returncode:
        raise RuntimeError("CUDA header dependency probe failed:\n" + result.stderr)
    tokens = shlex.split(result.stdout.replace("\\\n", " "))
    files = sorted(
        {
            str(Path(token).resolve())
            for token in tokens[1:]
            if Path(token).is_file() and Path(token).resolve() != source.resolve()
        }
    )
    if not files:
        raise RuntimeError("CUDA dependency probe returned no readable headers")
    include_root = Path(include).resolve()
    identities = {}
    for path in files:
        try:
            label = "<cuda_include>/" + Path(path).relative_to(include_root).as_posix()
        except ValueError:
            label = path
        identities[label] = digest(path)
    aggregate = hashlib.sha256(
        json.dumps(identities, sort_keys=True).encode()
    ).hexdigest()
    return identities, aggregate, files


def patched_declarations(original):
    pattern = re.compile(
        r"\b(rsqrt\s*\(\s*double\s+x\s*\)|rsqrtf\s*\(\s*float\s+x\s*\))\s*;"
    )
    patched, count = pattern.subn(r"\1 noexcept(true);", original)
    if count == 0:
        raise RuntimeError(
            "The failed rsqrt declaration probe has no known declarations to patch"
        )
    return patched, count


def link_headers(source, destination, ancestors=()):
    """Real private directories; only files point into the read-only SDK."""
    source = Path(source).resolve()
    if source in ancestors:
        raise RuntimeError("CUDA include tree contains a directory-symlink cycle")
    destination.mkdir()
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            link_headers(item, target, (*ancestors, source))
        else:
            target.symlink_to(item.resolve())


def compile_probe(nvcc, include, cache, label):
    source = cache / "probe.cu"
    source.write_text(PROBE)
    output = cache / (label + ".o")
    command = [
        str(nvcc),
        *FLAGS,
        "-I",
        str(include),
        "-c",
        str(source),
        "-o",
        str(output),
    ]
    result = run(command)
    log = cache / (label + ".log")
    log.write_text(result.stdout + result.stderr)
    output.unlink(missing_ok=True)
    return result, {
        "command": command,
        "returncode": result.returncode,
        "log": str(log),
        "log_sha256": digest(log),
    }


def _stat_sig(path: Path) -> list[int | str] | None:
    try:
        resolved = path.resolve()
        st = resolved.stat()
        return [str(resolved), int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return None


def _fast_probe_key(nvcc: Path, include: Path) -> str | None:
    nvcc_sig = _stat_sig(nvcc)
    math_sig = _stat_sig(include / "crt/math_functions.h")
    sel_sig = _stat_sig(Path(__file__))
    if nvcc_sig is None or math_sig is None or sel_sig is None:
        return None
    host_sigs = []
    for name in (os.getenv("NVCC_CCBIN", ""), os.getenv("CUDAHOSTCXX", ""), "g++", "gcc"):
        if not name:
            continue
        p = Path(name)
        if p.is_dir():
            p = p / "g++"
        elif not p.is_file():
            located = shutil.which(name)
            if located is None:
                continue
            p = Path(located)
        sig = _stat_sig(p)
        if sig is not None:
            host_sigs.append(sig)
    payload = {
        "contract": CONTRACT,
        "invocation": str(nvcc),
        "nvcc": nvcc_sig,
        "include": str(include),
        "math_h": math_sig,
        "selector": sel_sig,
        "hosts": host_sigs,
        "flags": list(FLAGS),
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith("NVCC_") or k == "CUDAHOSTCXX"
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _write_fast_index(fast_file: Path, manifest: Path, files) -> None:
    """Point the fast key at a manifest, with the size and mtime of every header the full probe hashed (CUDA's and
    the host's: a glibc or libstdc++ header update replaces no binary in the key)."""
    try:
        dependencies = []
        for path in files:
            st = os.stat(path)
            dependencies.append([str(path), int(st.st_size), int(st.st_mtime_ns)])
        fast_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = fast_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"manifest": str(manifest), "dependencies": dependencies}) + "\n")
        tmp.replace(fast_file)
    except OSError:
        pass


def _read_fast_index(fast_file: Path, include: Path):
    """The saved choice when every recorded header is unchanged; None sends the caller to the full probe."""
    try:
        ref = json.loads(fast_file.read_text())
        dependencies = ref["dependencies"]
        if not dependencies:
            return None
        for path, size, mtime_ns in dependencies:
            st = os.stat(path)
            if int(st.st_size) != size or int(st.st_mtime_ns) != mtime_ns:
                return None
        manifest = Path(ref["manifest"])
        if not manifest.is_file():
            return None
        saved = json.loads(manifest.read_text())
        if saved["identity"]["strategy"] == "stock":
            return {**saved, "include_directory": str(include)}
        selected = Path(saved["include_directory"])
        # the same integrity check as the full path: the patched header tree is regenerable cache
        if (
            selected.is_dir()
            and (selected / "crt/math_functions.h").is_file()
            and digest(selected / "crt/math_functions.h")
            == saved["identity"]["patched_math_sha256"]
        ):
            return saved
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


@lru_cache(maxsize=8)
def select_cuda_headers(nvcc, cuda_home):
    """Snapshot a process's toolchain; disk choices include actual header hashes."""
    # Preserve the caller's nvcc invocation path: SDK symlinks/wrappers can
    # determine where nvcc finds its profile and device compiler tools.
    nvcc, cuda_home = Path(nvcc).absolute(), Path(cuda_home).resolve()
    include = cuda_home / "include"
    cache_root = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    root = cache_root / "vllm_gguf_plugin/cuda_header_probe"
    root.mkdir(parents=True, exist_ok=True)
    fast_key = _fast_probe_key(nvcc, include)
    fast_file = (root / "fast_index" / f"{fast_key}.json") if fast_key else None
    if fast_file is not None and fast_file.is_file():
        hit = _read_fast_index(fast_file, include)
        if hit is not None:
            return hit
    compiler = compiler_identity(nvcc)
    with tempfile.TemporaryDirectory(prefix="dependencies-", dir=root) as temporary:
        dependencies, headers_hash, dependency_files = dependency_identity(
            nvcc, include, Path(temporary)
        )
    portable_compiler = {
        k: v for k, v in compiler.items() if k not in ("invocation", "path")
    }
    inputs = {
        "contract": CONTRACT,
        "selector_source_sha256": digest(__file__),
        "compiler": portable_compiler,
        "headers_sha256": headers_hash,
        "probe_source_sha256": hashlib.sha256(PROBE.encode()).hexdigest(),
        "flags": FLAGS,
    }
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    cache = root / key
    cache.mkdir(exist_ok=True)
    with (cache / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = cache / "choice.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["identity"]["strategy"] == "stock":
                if fast_file is not None:
                    _write_fast_index(fast_file, manifest, dependency_files)
                return {**saved, "include_directory": str(include)}
            selected = Path(saved["include_directory"])
            if (
                selected.is_dir()
                and (selected / "crt/math_functions.h").is_file()
                and digest(selected / "crt/math_functions.h")
                == saved["identity"]["patched_math_sha256"]
            ):
                if fast_file is not None:
                    _write_fast_index(fast_file, manifest, dependency_files)
                return saved
            # Only our regenerable private tree is removed; symlinks are never
            # followed into the installed toolkit.
            if selected == cache / "include":
                if selected.is_symlink():
                    selected.unlink()
                elif selected.exists():
                    shutil.rmtree(selected)
            manifest.unlink()
        stock, stock_record = compile_probe(nvcc, include, cache, "stock")
        strategy, chosen, patched_hash = "stock", include, None
        proof = [stock_record]
        if stock.returncode:
            diagnostic = (stock.stdout + stock.stderr).lower()
            if "rsqrt" not in diagnostic or not (
                "exception" in diagnostic or "noexcept" in diagnostic
            ):
                raise RuntimeError(
                    "Stock CUDA declaration probe failed for another reason; "
                    f"see {cache / 'stock.log'}"
                )
            math_source = include / "crt/math_functions.h"
            patched, count = patched_declarations(math_source.read_text())
            chosen = cache / "include"
            if chosen.exists():
                if chosen.is_symlink():
                    chosen.unlink()
                else:
                    shutil.rmtree(chosen)
            link_headers(include, chosen)
            header = chosen / "crt/math_functions.h"
            if not header.parent.resolve().is_relative_to(chosen.resolve()):
                raise RuntimeError(
                    "Refusing to write outside the private CUDA-header overlay"
                )
            header.unlink()
            header.write_text(patched)
            patched_hash = digest(header)
            checked, patched_record = compile_probe(nvcc, chosen, cache, "noexcept")
            proof.append(patched_record)
            if checked.returncode:
                raise RuntimeError(
                    "Private CUDA declaration repair did not compile; "
                    f"see {cache / 'noexcept.log'}"
                )
            strategy = "rsqrt-noexcept"
        identity = {
            "contract": CONTRACT,
            "fingerprint": key,
            "strategy": strategy,
            "headers_sha256": headers_hash,
            "patched_math_sha256": patched_hash,
        }
        result = {
            "identity": identity,
            "include_directory": str(chosen),
            "metadata_file": str(manifest),
            "inputs": inputs,
            "dependencies": dependencies,
            "probes": proof,
        }
        if strategy != "stock":
            result["patched_declarations"] = count
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(manifest)
        if fast_file is not None:
            _write_fast_index(fast_file, manifest, dependency_files)
        return result
