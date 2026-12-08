import json
import subprocess
import sys
import unittest
from pathlib import Path

import qwen4_doctor


class TestQwen4Doctor(unittest.TestCase):
    def test_rtx5090_32k_fits_q4_all_on_gpu(self) -> None:
        report = qwen4_doctor.assess_qwen4(qwen4_doctor.SIMULATE_PRESETS["rtx5090"], 32768)
        self.assertEqual(report["recommended_quant"], "Q4_K_M")
        q4 = next(a for a in report["assessments"] if a["quant"] == "Q4_K_M")
        self.assertAlmostEqual(q4["core_weights_gb"], 21.0, places=1)
        self.assertIn("Core All on GPU", q4["placement"])
        self.assertTrue(q4["fits"])

    def test_rtx4090_24k_fits_q4_with_host_ngram(self) -> None:
        report = qwen4_doctor.assess_qwen4(qwen4_doctor.SIMULATE_PRESETS["rtx4090"], 32768)
        self.assertEqual(report["recommended_quant"], "Q4_K_M")
        q4 = next(a for a in report["assessments"] if a["quant"] == "Q4_K_M")
        self.assertTrue(q4["fits"])
        self.assertLessEqual(q4["core_gpu_need_gb"], 23.3)

    def test_2x3090_unlocks_q8(self) -> None:
        report = qwen4_doctor.assess_qwen4(qwen4_doctor.SIMULATE_PRESETS["2x3090"], 32768)
        self.assertEqual(report["recommended_quant"], "Q8_0")
        self.assertIn("--tensor-split 1,1", report["commands"]["llama_server"])

    def test_m5_ultra_and_m5_max(self) -> None:
        ultra = qwen4_doctor.assess_qwen4(qwen4_doctor.SIMULATE_PRESETS["m5-ultra"], 131072)
        self.assertEqual(ultra["recommended_quant"], "Q8_0")
        fp16 = next(a for a in ultra["assessments"] if a["quant"] == "FP16")
        self.assertTrue(fp16["fits"])
        self.assertFalse(ultra["commands"]["mlx"].startswith("#"))

        m5max = qwen4_doctor.assess_qwen4(qwen4_doctor.SIMULATE_PRESETS["m5-max"], 32768)
        self.assertEqual(m5max["recommended_quant"], "Q8_0")

    def test_cli_json_output(self) -> None:
        script = Path(qwen4_doctor.__file__).resolve()
        out = subprocess.check_output(
            [sys.executable, str(script), "--simulate", "rtx5090", "--context", "8192", "--json"],
            text=True,
        )
        parsed = json.loads(out)
        self.assertEqual(parsed["model"], "Qwen/Qwen4-35B-A3B")
        self.assertAlmostEqual(parsed["kv_cache_gb"], 0.17, places=2)


if __name__ == "__main__":
    unittest.main()
