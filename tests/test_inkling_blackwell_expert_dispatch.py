"""ExpertStage.to() with the Blackwell switch ON (inkling/blackwell.py, compute capability 12.0): which IQ expert stages
take the Blackwell SoA kernels (iq_moe_cuda) and which keep main's measured dispatch (released dondon files on an RTX
5090).  The RTX 5090 / dondon M fixtures are the ones of test_inkling_dondon_m_5090.py."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch
import vllm_gguf_plugin
from vllm_gguf_plugin.inkling import blackwell, iq_gate, iq_moe_cuda
from vllm_gguf_plugin.inkling.moe import ExpertStage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_inkling_dondon_m_5090 import serving_config, target  # noqa: E402

IQ3_XXS, IQ1_S = 18, 19
ROW_BYTES = {IQ3_XXS: 9 * 98, IQ1_S: 9 * 50}           # 2,304 columns


def weights(kind):
    data = Mock(shape=(128, 2304, ROW_BYTES[kind]), is_cuda=True, dtype=torch.uint8, device=torch.device("cuda", 0))
    data.reshape.return_value = data
    data.to.return_value = data
    data.is_contiguous.return_value = True
    return data


class BlackwellExpertDispatch(unittest.TestCase):
    def load(self, kind, gate_on):
        """One released dondon M gate stage moved to the GPU; returns (stage, data, SoA planes, repack mock)."""
        data = weights(kind)
        stage = ExpertStage(kind, data, 2304, 2304, None)
        ops = Mock()
        ops._cuda_kernel_available.return_value = False   # sm_120: the product runs without the GGML CUDA extension
        planes = Mock(device=torch.device("meta"))
        with target() as (_, config), serving_config(config), patch.object(vllm_gguf_plugin, "ops", ops, create=True), \
                patch.object(blackwell, "enabled", return_value=gate_on), \
                patch.object(iq_moe_cuda, "repack", return_value=planes) as repack:
            stage.to(data.device)
        return stage, data, planes, repack

    def assert_blackwell(self, stage, planes, kind):
        self.assertIs(stage.iq_packed, planes)
        self.assertEqual(tuple(stage.data.shape), (128, 2304, 0))   # no GGUF bytes kept, the expert count stays
        self.assertEqual(stage.E, 128)
        x, ids = Mock(is_cuda=True), Mock()
        with patch.object(iq_moe_cuda, "run_iq_moe", return_value="blackwell") as run:
            self.assertEqual(stage.run(x, ids, shared=True), "blackwell")
        run.assert_called_once_with(x, planes, ids, kind, 128, 2304, 2304, True)

    def test_gate_on_unmeasured_stage_takes_the_blackwell_kernels(self):
        # dondon M's IQ1_S gates have no measured route in main: the Blackwell kernels in every variant
        stage, data, planes, repack = self.load(IQ1_S, True)
        repack.assert_called_once_with(data, IQ1_S, 2304, 2304)
        self.assert_blackwell(stage, planes, IQ1_S)

    def test_gate_on_measured_dondon_m_stage(self):
        # dondon M's IQ3_XXS gates have main's measured iq_gate tiles on the RTX 5090.  Pinned: the Blackwell kernels
        # replace them (no restore commit).  Restoring main's dispatch changes this test.
        stage, data, planes, repack = self.load(IQ3_XXS, True)
        repack.assert_called_once_with(data, IQ3_XXS, 2304, 2304)
        self.assertIsNone(stage.iq_gate_tiles)
        self.assert_blackwell(stage, planes, IQ3_XXS)

    def test_gate_off_keeps_main_dispatch(self):
        stage, data, planes, repack = self.load(IQ3_XXS, False)
        repack.assert_not_called()
        self.assertIsNone(stage.iq_packed)
        self.assertEqual(stage.iq_gate_tiles, {1: (1, 16, 64, 4), 2048: (8, 32, 16, 4)})
        x = torch.empty((1, 2304), device="meta", dtype=torch.bfloat16)
        ids = torch.empty((1, 8), device="meta", dtype=torch.int64)
        with patch.object(iq_gate, "run_projection", return_value="main") as gate:
            self.assertEqual(stage.run(x, ids, shared=True), "main")
        gate.assert_called_once_with(x, data, ids, IQ3_XXS, (1, 16, 64, 4), verifier_rows=False)


if __name__ == "__main__":
    unittest.main()
