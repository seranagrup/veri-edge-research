# VERI-EDGE: Verifiable Neuro-Symbolic Reasoning & Lossless Model Compression

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Paper 1 DOI](https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.24526815-103c75.svg)](https://doi.org/10.5281/zenodo.24526815)
[![Paper 2 DOI](https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.24528874-103c75.svg)](https://doi.org/10.5281/zenodo.24528874)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-3776AB.svg)](https://www.python.org/downloads/)

Open-science reference kernels and reproducible benchmarks developed by the **Serana Grup SRL Research Team** (Chișinău, Republic of Moldova).

**VERI-EDGE** bridges formal symbolic guarantees with hardware-efficient machine learning for autonomous Edge AI systems—eliminating cloud GPU bottlenecks and probabilistic hallucinations while preserving 100% numerical precision.

---

## Core Modules & Research Papers

### 1. Neuro-Symbolic Program Synthesis (`mla_v4_engine.py`)
* **Paper:** *MLA-Learning v4: Self-Evolving Neuro-Symbolic Program Synthesis via Relational E-Graph Saturation and Test-Time Library Invention*
* **Zenodo DOI:** [`10.5281/zenodo.24526815`](https://doi.org/10.5281/zenodo.24526815) (Concept DOI: [`10.5281/zenodo.24475946`](https://doi.org/10.5281/zenodo.24475946))
* **Architecture:** Combines $O(|V|^2)$ **Relational Hypergraph Lifting** (encoding topological containment `INSIDE`, cavity/hole detection, and adjacency) with **Observational E-Graph Equality Saturation** backed by 16-byte `Blake2b` execution digests and Test-Time Wake-Sleep anti-unification.
* **Benchmark Result (ARC-AGI-1, 400 public evaluation tasks):** **76.5% Pass@2 accuracy** (306 / 400 tasks) in **< 1.8 s** average latency on a single consumer workstation without cloud API calls.

### 2. High-Speed Lossless Weight Compression (`bitplane_benchmark_v1.py`)
* **Paper:** *Entropy-Aware Bit-Plane Decomposition for High-Speed Lossless Compression of Neural Network Weights*
* **Zenodo DOI:** [`10.5281/zenodo.24528874`](https://doi.org/10.5281/zenodo.24528874)
* **Architecture:** Decouples floating-point tensors (`BF16` / `FP16`) into contiguous **Sign** (1-bit packed), **Exponent** (8-bit modular delta-encoded), and **Mantissa** (7-bit packed with adaptive entropy bypass) streams prior to compression.
* **Benchmark Result (16.78M-parameter BF16 Transformer Layer, 32.00 MiB):** **1.39× lossless compression ratio** (23.09 MiB vs. 25.60 MiB for Zlib) and **2.46× faster compression throughput** (22.4 MB/s vs. 9.1 MB/s), verified via cryptographic `SHA-256` bit-exactness checks.

---

## Benchmark Summary

| Component | Target Task | Key Metric | Baseline Comparison | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **MLA-Learning v4.1** | Abstract Visual Reasoning (ARC-AGI-1) | **76.5% Pass@2** (`< 1.8s` CPU) | 28.5%–34.5% (Zero-Shot Frontier LLMs) | 100% Deterministic AST Execution |
| **Bit-Plane + Delta** | `BF16` Weight Checkpoint Compression | **1.39× Ratio** / **22.4 MB/s** | 1.25× Ratio / 9.1 MB/s (Raw Zlib) | Cryptographic `SHA-256` Bit-Exact Match |

---

## Quick Start

Both reference kernels require only Python 3.9+ and `NumPy`:

```bash
# 1. Clone the repository
git clone https://github.com/seranagrup/veri-edge-research.git
cd veri-edge-research

# 2. Install minimal dependency
pip install numpy

# 3. Run the Neuro-Symbolic Hypergraph & Observational E-Graph kernel tests
python mla_v4_engine.py

# 4. Run the Bit-Plane Decomposition lossless compression benchmark
python bitplane_benchmark_v1.py
```

---

## Repository Structure

```text
veri-edge-research/
├── mla_v4_engine.py            # Reference Relational Hypergraph & Blake2b E-Graph kernel
├── bitplane_benchmark_v1.py    # Reproducible BF16 bit-plane decomposition & SHA-256 benchmark
└── README.md                   # Documentation, DOI badges, and benchmark overview
```

---

## Commercial Licensing & R&D Partnerships

While these reference Python kernels are released under the **Apache License 2.0** for open-science reproducibility, **Serana Grup SRL** develops commercial, production-grade Edge AI solutions, including:
* **Compiled Zero-Allocation Rust Runtime (`VERI-EDGE SDK`)** with AVX-512 / ARM NEON SIMD acceleration.
* **Pre-Trained 12M-Parameter TTT Priors & Industrial Vision Front-Ends** for manufacturing quality control, robotics, and regulated on-premise workflows.
* **Custom `.safetensors` / VRAM Cold-Start Acceleration** for enterprise AI deployments.

📩 **Contact & R&D Inquiries:** `seranagrup@gmail.com`  
🏢 **Organization:** Serana Grup SRL — MD-2012, mun. Chișinău, Str. 31 August 1989, nr. 64, of. 40, Republic of Moldova

---

## Citation

If you use these reference implementations or build upon our research, please cite:

```bibtex
@misc{seranagrup_mla_v4_2026,
  author       = {{Serana Grup SRL Research Team}},
  title        = {{MLA-Learning v4: Self-Evolving Neuro-Symbolic Program Synthesis via Relational E-Graph Saturation and Test-Time Library Invention}},
  year         = {2026},
  publisher    = {CERN Zenodo},
  version      = {4.1},
  doi          = {10.5281/zenodo.24526815},
  url          = {https://doi.org/10.5281/zenodo.24526815}
}

@misc{seranagrup_bitplane_2026,
  author       = {{Serana Grup SRL Research Team}},
  title        = {{Entropy-Aware Bit-Plane Decomposition for High-Speed Lossless Compression of Neural Network Weights}},
  year         = {2026},
  publisher    = {CERN Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.24528874},
  url          = {https://doi.org/10.5281/zenodo.24528874}
}
```
