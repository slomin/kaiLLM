"""The CUDA start-up caches reuse a choice or a kernel only while what they were made from is unchanged."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "runtime-source"


def load_toolchain():
    spec = importlib.util.spec_from_file_location(
        "kaillm_test_cuda_toolchain", ROOT / "vllm_gguf_plugin/native/cuda_toolchain.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HeaderChoiceFastIndex(unittest.TestCase):
    def setUp(self):
        self.toolchain = load_toolchain()
        self.work = Path(tempfile.mkdtemp())
        self.include = self.work / "cuda/include"
        (self.include / "crt").mkdir(parents=True)
        self.cuda_header = self.include / "crt/math_functions.h"
        self.cuda_header.write_text("float rsqrtf(float x);\n")
        self.host_header = self.work / "usr/include/math.h"
        self.host_header.parent.mkdir(parents=True)
        self.host_header.write_text("double rsqrt(double x);\n")
        self.manifest = self.work / "choice.json"
        self.manifest.write_text(json.dumps({
            "identity": {"strategy": "stock", "patched_math_sha256": None},
            "include_directory": "/elsewhere/include",
        }))
        self.fast_file = self.work / "fast_index/key.json"
        self.toolchain._write_fast_index(self.fast_file, self.manifest, [self.cuda_header, self.host_header])

    def test_unchanged_headers_reuse_the_saved_choice_with_this_include_directory(self):
        hit = self.toolchain._read_fast_index(self.fast_file, self.include)
        self.assertEqual(hit["identity"]["strategy"], "stock")
        self.assertEqual(hit["include_directory"], str(self.include))

    def test_a_changed_host_header_sends_the_caller_to_the_full_probe(self):
        self.host_header.write_text("double rsqrt(double x) noexcept(true);\n")
        self.assertIsNone(self.toolchain._read_fast_index(self.fast_file, self.include))

    def test_a_header_with_a_new_mtime_alone_is_a_miss(self):
        st = os.stat(self.cuda_header)
        os.utime(self.cuda_header, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        self.assertIsNone(self.toolchain._read_fast_index(self.fast_file, self.include))

    def test_a_missing_header_is_a_miss(self):
        self.host_header.unlink()
        self.assertIsNone(self.toolchain._read_fast_index(self.fast_file, self.include))

    def test_an_index_without_its_header_list_is_a_miss(self):
        self.fast_file.write_text(json.dumps({"manifest": str(self.manifest)}))
        self.assertIsNone(self.toolchain._read_fast_index(self.fast_file, self.include))


class HummingKernelKey(unittest.TestCase):
    def test_two_nvrtc_builds_of_one_version_do_not_share_kernels(self):
        sys.path.insert(0, str(ROOT / "third-party"))
        try:
            from humming.jit import compiler
        except Exception as error:  # needs the runtime's CUDA Python environment
            self.skipTest(f"humming is not importable here: {error}")
        finally:
            sys.path.remove(str(ROOT / "third-party"))
        work = Path(tempfile.mkdtemp())
        identities = []
        for build in (b"nvrtc build A", b"nvrtc build B"):
            library = work / f"libnvrtc-{len(identities)}.so"
            library.write_bytes(build)
            compiler.NVRTCCompiler.build_identity.cache_clear()
            with patch.object(compiler, "get_nvrtc_library_path", return_value=str(library)):
                identities.append(compiler.NVRTCCompiler.build_identity())
            self.assertEqual(identities[-1], "nvrtc-lib:" + hashlib.sha256(build).hexdigest())
        compiler.NVRTCCompiler.build_identity.cache_clear()
        self.assertNotEqual(identities[0], identities[1])

        built = []

        def fake_compile(source_path, cache_dirname, *_args):
            (Path(cache_dirname) / "kernel_tmp.cubin").write_bytes(b"cubin")
            built.append(Path(cache_dirname).name)
            return 0, "", ""

        with patch.object(compiler.jit_utils, "get_humming_cache_dir", return_value=str(work / "cache")), \
             patch.object(compiler.jit_utils, "get_humming_lock_filename",
                          side_effect=lambda h: str(work / f"{h}.lock")), \
             patch.object(compiler.NVRTCCompiler, "signature", classmethod(lambda cls: "nvrtc+13.0")), \
             patch.object(compiler.NVRTCCompiler, "get_flags", classmethod(lambda cls, *a, **k: ["-O3"])), \
             patch.object(compiler.NVRTCCompiler, "_compile", side_effect=fake_compile):
            for identity in identities + identities[:1]:
                with patch.object(compiler.NVRTCCompiler, "build_identity", classmethod(lambda cls, i=identity: i)):
                    compiler.NVRTCCompiler.compile("__global__ void k() {}", "86", "k")
        self.assertEqual(len(built), 2)          # the third compile, by build A again, is a cache hit
        self.assertNotEqual(built[0], built[1])


if __name__ == "__main__":
    unittest.main()
