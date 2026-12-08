#!/usr/bin/env python3
"""
Qwen4-35B-A3B Hardware Doctor — dependency-free VRAM, host-RAM & KV-cache sizing CLI.

Probes local CPU/RAM/NVIDIA/Apple Silicon hardware OR simulates reference rigs
(rtx5090, rtx4090, rtx3090, 2x3090, m5-ultra, m5-max, m4-max), computes Qwen4-35B-A3B
memory budgets across Q3_K_M / Q4_K_M / Q8_0 / FP16, and outputs copy-paste
llama-server, vLLM, and MLX launch commands.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

# Core Qwen/Qwen4-35B-A3B constants (aligned with localaihardware.dev & HF model card)
CORE_PARAMS_B = 35.0
ACTIVE_PARAMS_B = 3.0
NGRAM_PARAMS_B = 20.0
MTP_PARAMS_B = 2.0
KV_GB_PER_1K = 0.021
RUNTIME_BUFFER_GB = 1.5
GPU_RESERVE_GB = 0.7

QUANT_SPECS = {
    "Q3_K_M": {"bpw": 3.4, "notes": "Smallest 24GB-friendly footprint with extra context room"},
    "Q4_K_M": {"bpw": 4.8, "notes": "Recommended balance (matches localaihardware.dev 4.8 bpw Q4 plan)"},
    "Q8_0": {"bpw": 8.5, "notes": "Near-lossless quality; requires 48GB+ VRAM or Unified Mac"},
    "FP16": {"bpw": 16.0, "notes": "Full precision; requires multi-GPU workstation or 128GB+ Mac"},
}

SIMULATE_PRESETS: dict[str, dict[str, Any]] = {
    "rtx5090": {
        "name": "NVIDIA GeForce RTX 5090 Workstation",
        "unified": False,
        "gpus": [{"name": "NVIDIA GeForce RTX 5090", "vram_gb": 32.0}],
        "bandwidth_gbs": 1792,
        "system_ram_gb": 64.0,
        "os": "Linux / Windows",
    },
    "rtx4090": {
        "name": "NVIDIA GeForce RTX 4090 Desktop",
        "unified": False,
        "gpus": [{"name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0}],
        "bandwidth_gbs": 1008,
        "system_ram_gb": 64.0,
        "os": "Linux / Windows",
    },
    "rtx3090": {
        "name": "NVIDIA GeForce RTX 3090 Value Rig",
        "unified": False,
        "gpus": [{"name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0}],
        "bandwidth_gbs": 936,
        "system_ram_gb": 64.0,
        "os": "Linux / Windows",
    },
    "2x3090": {
        "name": "2x NVIDIA GeForce RTX 3090 (48 GB Sharded)",
        "unified": False,
        "gpus": [
            {"name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0},
            {"name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0},
        ],
        "bandwidth_gbs": 936,
        "system_ram_gb": 128.0,
        "os": "Linux",
    },
    "m5-ultra": {
        "name": "Apple Mac Studio M5 Ultra (512 GB Unified)",
        "unified": True,
        "gpus": [{"name": "Apple M5 Ultra GPU", "vram_gb": 512.0}],
        "bandwidth_gbs": 1200,
        "system_ram_gb": 512.0,
        "os": "macOS (Apple skipped M4 Ultra)",
    },
    "m5-max": {
        "name": "Apple Mac Studio / MBP M5 Max (128 GB Unified)",
        "unified": True,
        "gpus": [{"name": "Apple M5 Max 40-Core GPU", "vram_gb": 128.0}],
        "bandwidth_gbs": 614,
        "system_ram_gb": 128.0,
        "os": "macOS",
    },
    "m4-max": {
        "name": "Apple Mac Studio / MBP M4 Max (128 GB Unified)",
        "unified": True,
        "gpus": [{"name": "Apple M4 Max 40-Core GPU", "vram_gb": 128.0}],
        "bandwidth_gbs": 546,
        "system_ram_gb": 128.0,
        "os": "macOS",
    },
}


@dataclass
class QuantAssessment:
    quant: str
    bpw: float
    core_weights_gb: float
    kv_cache_gb: float
    runtime_buffer_gb: float
    core_gpu_need_gb: float
    ngram_host_gb: float
    placement: str
    fits: bool
    recommended: bool


def detect_system_ram_gb() -> float:
    sys_name = platform.system()
    if sys_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / (1024**3), 1)
    elif sys_name == "Linux" and os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            pass
    return 16.0


def detect_nvidia_gpus() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024.0, 1)})
        return gpus
    except Exception:
        return []


def probe_local_hardware() -> dict[str, Any]:
    sys_ram = detect_system_ram_gb()
    sys_name = platform.system()
    arch = platform.machine()
    unified = sys_name == "Darwin" and arch in ("arm64", "aarch64")
    gpus: list[dict[str, Any]] = []
    if unified:
        chip = "Apple Silicon Unified"
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5).strip()
        except Exception:
            pass
        gpus = [{"name": chip, "vram_gb": sys_ram}]
    else:
        gpus = detect_nvidia_gpus()

    return {
        "name": f"Local Host ({sys_name} {arch})",
        "unified": unified,
        "gpus": gpus,
        "bandwidth_gbs": None,
        "system_ram_gb": sys_ram,
        "os": f"{sys_name} {platform.release()}",
    }


def assess_qwen4(hw: dict[str, Any], context_tokens: int) -> dict[str, Any]:
    ctx_k = context_tokens / 1000.0
    kv_gb = round(ctx_k * KV_GB_PER_1K, 2)
    total_vram_gb = sum(g["vram_gb"] for g in hw["gpus"])
    unified = bool(hw["unified"])
    sys_ram_gb = float(hw["system_ram_gb"])
    os_reserve_gb = round(sys_ram_gb * 0.1 + 3.0, 1)
    usable_unified_gb = max(0.0, round(sys_ram_gb - os_reserve_gb, 1))
    usable_vram_gb = usable_unified_gb if unified else max(0.0, round(total_vram_gb - GPU_RESERVE_GB * max(1, len(hw["gpus"])), 1))

    assessments: list[QuantAssessment] = []
    for quant, spec in QUANT_SPECS.items():
        bpw = spec["bpw"]
        core_weights_gb = round(CORE_PARAMS_B * bpw / 8.0, 1)
        core_gpu_need_gb = round(core_weights_gb + kv_gb + RUNTIME_BUFFER_GB, 1)
        ngram_host_gb = round(NGRAM_PARAMS_B * bpw / 8.0, 1)

        if unified:
            total_unified_need = round(core_gpu_need_gb + ngram_host_gb, 1)
            fits_full = total_unified_need <= usable_unified_gb
            fits_core_offload = core_gpu_need_gb <= usable_unified_gb
            if fits_full:
                placement = "Full Unified Memory (Core + 20B n-gram)"
                fits = True
            elif fits_core_offload:
                placement = "Unified Core + SSD mmap n-gram"
                fits = True
            else:
                placement = "Exceeds safe macOS unified pool"
                fits = False
        elif total_vram_gb > 0:
            host_free = max(0.0, sys_ram_gb - os_reserve_gb)
            if core_gpu_need_gb <= usable_vram_gb and ngram_host_gb <= host_free:
                placement = "Core All on GPU + 20B n-gram in Host RAM"
                fits = True
            elif (core_gpu_need_gb + ngram_host_gb) <= usable_vram_gb:
                placement = "Everything All on GPU"
                fits = True
            elif (core_gpu_need_gb - usable_vram_gb) <= host_free * 0.8:
                placement = "Partial GPU + System RAM Spillover (slower decode)"
                fits = True
            else:
                placement = "Insufficient VRAM/RAM"
                fits = False
        else:
            total_cpu_need = round(core_gpu_need_gb + ngram_host_gb, 1)
            host_free = max(0.0, sys_ram_gb - os_reserve_gb)
            fits = total_cpu_need <= host_free
            placement = "CPU + System RAM Only" if fits else "Insufficient System RAM"

        assessments.append(
            QuantAssessment(
                quant=quant,
                bpw=bpw,
                core_weights_gb=core_weights_gb,
                kv_cache_gb=kv_gb,
                runtime_buffer_gb=RUNTIME_BUFFER_GB,
                core_gpu_need_gb=core_gpu_need_gb,
                ngram_host_gb=ngram_host_gb,
                placement=placement,
                fits=fits,
                recommended=False,
            )
        )

    # Pick highest-quality quant that avoids CPU spillover
    best_idx = None
    for preferred in ("Q8_0", "FP16", "Q4_K_M", "Q3_K_M"):
        for idx, item in enumerate(assessments):
            if item.quant == preferred and item.fits and "Spillover" not in item.placement and "CPU" not in item.placement:
                # Prefer Q4_K_M as sweet spot unless plenty of VRAM (>= 45 GB usable)
                if preferred in ("Q8_0", "FP16") and usable_vram_gb < 45.0:
                    continue
                best_idx = idx
                break
        if best_idx is not None:
            break
    if best_idx is None:
        for idx, item in enumerate(assessments):
            if item.fits:
                best_idx = idx
                break
    if best_idx is not None:
        assessments[best_idx].recommended = True

    rec_quant = assessments[best_idx].quant if best_idx is not None else "Q4_K_M"
    commands = build_launch_commands(hw, context_tokens, rec_quant)

    return {
        "model": "Qwen/Qwen4-35B-A3B",
        "architecture": "35B core MoE (3B active) + 20B host-offloadable n-gram + 2B MTP",
        "context_tokens": context_tokens,
        "kv_cache_gb": kv_gb,
        "hardware": hw,
        "usable_vram_gb": usable_vram_gb,
        "assessments": [asdict(a) for a in assessments],
        "recommended_quant": rec_quant,
        "commands": commands,
    }


def build_launch_commands(hw: dict[str, Any], ctx: int, quant: str) -> dict[str, str]:
    gpu_count = len(hw["gpus"])
    unified = bool(hw["unified"])
    total_vram = sum(g["vram_gb"] for g in hw["gpus"])

    ngl = "99" if (unified or total_vram >= 20.0) else "24"
    llama_cmd = (
        f"llama-server -hf Qwen/Qwen4-35B-A3B:{quant} "
        f"-c {ctx} -ngl {ngl} --cache-type-k q8_0 --cache-type-v q8_0 "
        f"--flash-attn on --host 127.0.0.1 --port 8080"
    )
    if not unified and gpu_count > 1:
        split = ",".join("1" for _ in range(gpu_count))
        llama_cmd += f" --tensor-split {split}"

    vllm_tp = max(1, gpu_count) if not unified else 1
    vllm_cmd = (
        f"vllm serve Qwen/Qwen4-35B-A3B "
        f"--tensor-parallel-size {vllm_tp} --max-model-len {ctx} "
        f"--enable-prefix-caching --host 127.0.0.1 --port 8000"
    )
    mlx_cmd = (
        f"mlx_lm.server --model mlx-community/Qwen4-35B-A3B-4bit "
        f"--host 127.0.0.1 --port 8080 --max-tokens 4096"
    )
    return {
        "llama_server": llama_cmd,
        "vllm": vllm_cmd if not unified and total_vram >= 24 else "# vLLM requires NVIDIA/AMD GPU >= 24 GB VRAM",
        "mlx": mlx_cmd if unified else "# MLX server is for Apple Silicon macOS",
    }


def print_human_report(report: dict[str, Any]) -> None:
    hw = report["hardware"]
    gpu_desc = ", ".join(f"{g['name']} ({g['vram_gb']} GB)" for g in hw["gpus"]) or "None detected (CPU mode)"
    print(f"=== Qwen4-35B-A3B Hardware Doctor ===")
    print(f"Target Rig : {hw['name']}")
    print(f"GPUs       : {gpu_desc}")
    print(f"System RAM : {hw['system_ram_gb']} GB | Context: {report['context_tokens']:,} tokens (KV cache ~{report['kv_cache_gb']} GB)")
    print(f"Usable Pool: {report['usable_vram_gb']} GB GPU/Unified headroom")
    print("")
    print(f"{'Quant':<8} {'Core GB':>8} {'Total GPU*':>10} {'n-gram Host':>12} {'Fits?':<6} Placement")
    print("-" * 88)
    for row in report["assessments"]:
        mark = "YES*" if row["recommended"] else ("YES" if row["fits"] else "NO")
        print(
            f"{row['quant']:<8} {row['core_weights_gb']:>7.1f}G {row['core_gpu_need_gb']:>9.1f}G "
            f"{row['ngram_host_gb']:>11.1f}G {mark:<6} {row['placement']}"
        )
    print("* Total GPU = 35B Core Weights + KV Cache + 1.5 GB Runtime Buffer (20B n-gram offloaded to Host RAM)")
    print("")
    print(f"Recommended Quant: {report['recommended_quant']}")
    print("\n[llama-server]\n" + report["commands"]["llama_server"])
    print("\n[vLLM]\n" + report["commands"]["vllm"])
    if not report["commands"]["mlx"].startswith("#"):
        print("\n[MLX Apple Silicon]\n" + report["commands"]["mlx"])
    print("\nInteractive hardware calculator: https://localaihardware.dev/models/qwen4-35b-a3b")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B Hardware & VRAM Sizing Doctor")
    parser.add_argument("--context", type=int, default=32768, help="Target context window in tokens (default: 32768)")
    parser.add_argument("--simulate", choices=sorted(SIMULATE_PRESETS.keys()), help="Simulate a reference hardware rig")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)

    hw = SIMULATE_PRESETS[args.simulate] if args.simulate else probe_local_hardware()
    report = assess_qwen4(hw, max(1024, args.context))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
