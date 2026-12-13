# qwen4-local-kit

Free, dependency-free Python CLI (`qwen4_doctor.py`) to size **`Qwen/Qwen4-35B-A3B`** across NVIDIA GPUs, Multi-GPU rigs, and Apple Silicon Macs — and output copy-paste **`llama-server`**, **`vLLM`**, and **`MLX`** launch flags.

- Interactive GPU/Mac/Cluster Hardware Calculator: **[localaihardware.dev/models/qwen4-35b-a3b](https://localaihardware.dev/models/qwen4-35b-a3b)**
- Verified Side-by-Side Benchmarks (`GPQA 86.9%`, `DeepSWE 61.8%`, `AA Index 25`): **[localaihardware.dev/?mode=benchmarks](https://localaihardware.dev/?mode=benchmarks)**

---

## Why Qwen4-35B-A3B Sizing Trips People Up

Official `Qwen/Qwen4-35B-A3B` packs **`56.8B` total safetensors**:
- **`35B` core MoE** (`3B` active per token; 256 experts: 8 routed + 1 shared)
- **`20B` host-offloadable n-gram embedding table**
- **`2B` MTP layer**
- **Hybrid Gated DeltaNet + Qwen Sparse Attention** (`~0.021 GB` KV cache per `1K` tokens)

Because the `20B` n-gram table stays in system RAM/SSD while the `35B` core stays on GPU, **`Q4_K_M` (`~4.8 bpw`) needs `21.0 GB` core weights (`~23.2 GB` total VRAM at `32K` context with `1.5 GB` runtime overhead)** — fitting on a single `24 GB RTX 3090/4090` or `32 GB RTX 5090`.

---

## Quick Start (Zero Pip Installs Required)

```bash
git clone https://github.com/woojinlim530/qwen4-local-kit.git
cd qwen4-local-kit

# Probe your own machine (Windows / Linux / macOS Apple Silicon)
python qwen4_doctor.py

# Or simulate a target build before buying hardware
python qwen4_doctor.py --simulate rtx5090 --context 32768
python qwen4_doctor.py --simulate m5-ultra --context 131072
python qwen4_doctor.py --simulate 2x3090 --context 32768 --json
```

Supported `--simulate` presets: `rtx5090`, `rtx4090`, `rtx3090`, `2x3090`, `m5-ultra`, `m5-max`, `m4-max`.

---

## Qwen4-35B-A3B Hardware Fit Reference (`32K` Context)

| Hardware Rig | VRAM / Unified | Bandwidth | Best Fit (`Core + KV`) | Placement |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3090 / RTX 4090** | `24 GB` VRAM + `64 GB` RAM | `936–1,008 GB/s` | `Q4_K_M` (`23.2 GB`) | Core on GPU + `20B` n-gram in Host RAM |
| **RTX 5090** | `32 GB` VRAM + `64 GB` RAM | `1,792 GB/s` | `Q4_K_M` (`23.2 GB`) / `128K+` | Full core GPU residency + large context headroom |
| **2x RTX 3090 (Sharded)** | `48 GB` VRAM + `128 GB` RAM | `936 GB/s` per card | `Q8_0` (`39.4 GB`) | Sharded core GPU + host RAM n-gram |
| **Mac Studio M5 Max** | `128 GB` Unified | `614 GB/s` | `Q8_0` / `FP16` | Core + `20B` n-gram inside Unified Memory |
| **Mac Studio M5 Ultra** | `256–512 GB` Unified | `1,200 GB/s` | `FP16` (`128K+` ctx) | Everything in Unified Memory (Apple skipped M4 Ultra) |

---

## Copy-Paste Launch Commands

### Single `24 GB–32 GB` GPU (`llama-server`)
```bash
llama-server \
  -hf Qwen/Qwen4-35B-A3B:Q4_K_M \
  -c 32768 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --host 127.0.0.1 --port 8080
```

### Multi-GPU `48 GB` Sharded (`llama-server`)
```bash
llama-server \
  -hf Qwen/Qwen4-35B-A3B:Q8_0 \
  -c 32768 -ngl 99 \
  --tensor-split 1,1 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on \
  --host 127.0.0.1 --port 8080
```

---

## Need the Complete Production Deployment Pack?

`qwen4_doctor.py` in this repository is 100% free and MIT-licensed.
If you want drop-in **Docker Compose GPU configs (`llama-server` + healthchecks)**, **hardened Linux `systemd` units**, **Nginx TLS + `X-API-Key` SSE streaming gateway**, and **ready-to-use `Continue` / `Cline` local IDE coding-agent configs**, grab the **$5 Production Pack (`$4` with code `PH20`)**:

-> **[Qwen4 & Local LLM Production Self-Hosting Kit 2026](https://sellerprohq.gumroad.com/l/local-llm-selfhost-kit/PH20)**

---

## Live Hardware VRAM & Benchmark Calculators (`localaihardware.dev`)

Check exact VRAM budgets, Q4/Q8/FP16 memory fits, and inline `GPQA` / `DeepSWE` / `MMLU-Pro` quality benchmarks across 532 verified models:
- **[Interactive Local LLM Hardware Calculator](https://localaihardware.dev/)**
- **[Full Model & GPU Benchmark Board](https://localaihardware.dev/?mode=benchmarks)**
- **[Qwen4-35B-A3B VRAM & 1M Context Guide](https://localaihardware.dev/models/qwen4-35b-a3b)**
- **[Amazon Ergo 1.1T MXFP4 Sizing Guide](https://localaihardware.dev/models/amazon-ergo)**
- **[RTX 5090 (32GB)](https://localaihardware.dev/gpu/rtx-5090)** · **[RTX 4090 (24GB)](https://localaihardware.dev/gpu/rtx-4090)** · **[RTX 3090 (24GB)](https://localaihardware.dev/gpu/rtx-3090)** · **[All Hardware Guides](https://localaihardware.dev/learn)**
