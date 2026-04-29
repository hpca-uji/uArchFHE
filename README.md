# uArchFHE

**uArchFHE** is an open-source Fully Homomorphic Encryption (FHE) library written in Rust, designed to exploit modern CPU architectures through low-level, architecture-aware optimizations.

It targets high performance across heterogeneous SIMD platforms, including:
- **x86-64** (AVX2 / AVX-512)
- **ARM** (NEON / SVE2)
- **RISC-V** (RVV)

## Overview

uArchFHE bridges the gap between high-level FHE abstractions and hardware-efficient implementations by combining:

- Architecture-specific intrinsics (`std::arch`)
- Handwritten SIMD kernels
- Inline assembly
- Cache-aware tiling
- Branchless modular arithmetic

The library currently implements the **CKKS scheme**, supporting core homomorphic operations with a strong focus on performance and numerical stability.

## Features

- CKKS-based approximate homomorphic encryption
- Optimized modular arithmetic (Barrett, RNS, etc.)
- Cache-aware L1 tiling for memory efficiency
- Branchless execution for constant-time behavior
- Multi-architecture SIMD backends:
    - AVX2 / AVX-512
    - ARM NEON / SVE2
    - RISC-V RVV
- Unified backend-agnostic execution model

## Architecture

uArchFHE follows a **modular and layered design**:

    .
    ├── crates
    │   ├── common # Math primitives, modular arithmetic, utilities
    │   ├── fhe # CKKS scheme, ciphertexts, keys, operations
    │   └── ntt # Optimized NTT kernels (SIMD + math)
    ├── examples
    │   └── basic-ckks-operations
    ├── .env
    ├── .gitignore
    ├── Cargo.lock
    ├── Cargo.toml
    ├── README.md
    ├── rust-toolchain.toml
    └── test_cpu.sh

## Installation

### Requirements
- Rust (see `rust-toolchain.toml`)
- Nightly toolchain recommended (for SIMD/intrinsics)
- CPU with SIMD support (AVX2, NEON, RVV, etc.)

### Build
```bash
cargo build --release
```

### Run examples
To run basic CKKS operations:
```shell
cargo run --release -p basic-ckks-operations
```

## Acknowledgements
This work was supported by the research project C121/23 CIBER-CAFE funded by INCIBE, and by the project PID2023-146569NB-C22 supported by MICIU/ AEI/10.13039/501100011033 and ERDF/UE. Sandra Catalán was supported by the grant RYC2021-033973-I, funded by MCIN/AEI/10.13039/50110-0011033 and the European Union “NextGenerationEU”/PRTR and the project CIGE/2023/ 87 from Generalitat Valenciana. Manuel F. Dolz was supported
by grant CNS2025-165098 funded by MICIU/AEI/10.13039/501100011033 and by the Plan Gen–T grant CIDEXG/2022/13 from Generalitat Valenciana.

<p align="center">
  <img src="logo/Banner_logos_funding.jpg" alt="INCIBE">
</p>
