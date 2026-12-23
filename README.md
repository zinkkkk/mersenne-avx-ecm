# mersenne-ecm

An experimental Elliptic Curve Method (ECM) factoring tool written in Rust, specialized for Mersenne numbers $M_p = 2^p - 1$.

It pairs a **portable SIMD batched Edwards Stage 1** with a **FLINT-accelerated Direct-Ratio EDS-BGS Stage 2** designed for pushing deep $B_2$ bounds cleanly within a bounded memory budget.

---

## Mathematical & Architectural Overview

### Curves ($\mathbb{Z}/2\mathbb{Z} \times \mathbb{Z}/8\mathbb{Z}$ Torsion)
- Uses untwisted Edwards curves $x^2 + y^2 = 1 + d x^2 y^2$ with guaranteed $\mathbb{Z}/2\mathbb{Z} \times \mathbb{Z}/8\mathbb{Z}$ rational torsion (`E_{16,Mers}`), forcing group orders divisible by $16$ (and giving extra 2-adic smoothness on Mersenne numbers).
- Curve parameters are drawn deterministically from an infinite rank-1 generator curve $E_{\text{gen}}$ (seeded sequentially or via SplitMix64 with `--rng-seed`).
- Optionally, `--e1` runs the special super-2-adic lead curve $E_1$ ($d = 49/81$, leveraging $\sqrt[4]{2} \bmod M_p$) either by itself or as Curve #1 ahead of the `E_{16,Mers}` family.

### Stage 1: Portable SIMD Batched Edwards `w`-NAF
- Executes multiple independent ECM curves simultaneously in lockstep inside each worker thread's SIMD registers using [`fearless_simd`](https://crates.io/crates/fearless_simd):
  - **AVX-512:** 8 curves per worker (`f64x8`)
  - **AVX2 + FMA:** 4 curves per worker (`f64x4`)
  - **AArch64 NEON / SSE / WASM128:** 2 curves per worker (`f64x2`)
- Modular arithmetic modulo $M_p = 2^p - 1$ uses a real Irrational-Base Discrete Weighted Transform (IBDWT) with smooth `{1, 3, 5} × 2^a` lengths and spectral-shared Edwards doubling/mixed-addition formulas over a run-length-encoded signed `w`-NAF schedule (`w = 4..=10`, auto-sized to L3 cache).
- The Stage-1 exponent $E(B_1) = \prod_{q \le B_1} q^{\lfloor \log_q B_1 \rfloor}$ is built using a SIMD-presieved Wheel-30 segmented prime sieve and FLINT-accelerated balanced product trees.

### Stage 2: Direct-Ratio EDS-BGS (FLINT 3 CRT)
- Rather than stepping through curve group operations in Stage 2, the Stage-1 output point is handed off to a **Direct-Ratio Elliptic Divisibility Sequence (EDS)** baby-step / giant-step evaluation.
- Prime-power wheels $D$ decompose the baby-step evaluation into middle-product polynomial convolutions (`Tool 3` + overlap-save giant-step streaming in `Step 5`).
- Convolutions run via FLINT 3's 50-bit `sd_fft` (`fft_small`) combined with Explicit Mersenne CRT reconstruction, automatically switching between cached and wave-streamed modes to respect `--memory-mib`.

---

## Requirements & Building

- **Rust** (edition 2024, recent stable toolchain)
- **GMP** (system `libgmp` / `libmpfr`)
- **FLINT 3** (recent FLINT 3.2+ / `3.7-dev` with `fft_small` `sd_fft_trunc_tr`, `flint_mpn_crt_t`, and `flint_mpz_invert`)

```bash
cargo build --release
```

`build.rs` searches `FLINT_LIB_DIR` first, then `/usr/local/lib` and `/opt/homebrew/lib`, and falls back to `pkg-config`. If your FLINT 3 library lives in a custom directory:

```bash
FLINT_LIB_DIR=/path/to/flint/lib cargo build --release
```

Run the built-in self-test to verify your build (sieve, known factor discovery on $M_{67}$, and end-to-end Stage 1 + Stage 2 on $M_{1279}$):

```bash
./target/release/mersenne-ecm --selftest
```

---

## Usage Examples

### Basic Stage 1 + Stage 2 Run
Run 32 curves on $M_{1619}$ with $B_1 = 10^6$ and $B_2 = 10^{11}$:

```bash
./target/release/mersenne-ecm -p 1619 --b1 1e6 --b2 1e11 --curves 32 --rng-seed 12345
```

### Stage-1-Only Batch with Checkpointing
Run Stage 1 across all physical cores and save atomic SHA-256-verified checkpoints (`.s1`):

```bash
./target/release/mersenne-ecm -p 1619 --b1 5e6 --stage1-only --curves 32 --rng-seed 12345 --save m1619.s1
```

### Extending Stage 1 or Running Deep Stage 2 from a Checkpoint
Resume saved curves to extend $B_1$, or jump straight into a deep $B_2$ search with a durable Stage-2 progress sidecar (`.s2progress`) and a RAM cap:

```bash
# Extend Stage 1 from B1=5e6 to B1=1e7
./target/release/mersenne-ecm --resume m1619.s1 --b1 1e7 --stage1-only --save m1619.s1

# Run deep Stage 2 with 8 GiB RAM budget and resumable Stage-2 progress
./target/release/mersenne-ecm --resume m1619.s1 --b2 1e14 --memory-mib 8192 --stage2-progress
```

### Dividing Out Known Factors
Pass known factors directly with `--known` (comma-separated or repeated), or point `--known-file` to a sorted `<p>\t<factor>` file — such as the `0000-0999M` **Factors** export from [mersenne.ca/export](https://www.mersenne.ca/export/):

```bash
./target/release/mersenne-ecm -p 1619 --known 1234567 --b1 1e6 --b2 1e11
./target/release/mersenne-ecm -p 1619 --known-file factors.txt --b1 1e6 --b2 1e11
```

### Running the Super-2-Adic Lead Curve (`E_1`)
```bash
./target/release/mersenne-ecm -p 1619 --e1 --b1 1e6 --b2 1e11 --curves 1
```

---

## Common CLI Options

| Flag | Description |
| :--- | :--- |
| `-p <P>` | Mersenne exponent $p$ for $M_p = 2^p - 1$ |
| `--b1 <N>` | Stage-1 bound $B_1$ (supports scientific notation like `1e6`; `-B1` also accepted) |
| `--b2 <N>` | Stage-2 bound $B_2$ (`0` = Stage 1 only; `-B2` also accepted) |
| `--b2-min <N>` | Exclusive lower bound for Stage 2 (searches primes in $(\max(B_1, B_{2,\min}), B_2]$) |
| `--curves <N>` | Number of curves to run (default `1`) |
| `--rng-seed <N>` | Deterministic SplitMix64 seed (`0` = sequential `1, 2, ...`) |
| `--e1` | Use $E_1$ ($d = 49/81$) alone (`--curves 1`) or as Curve #1 ahead of `E_{16,Mers}` |
| `--workers <N>` | Concurrent Stage-1 SIMD batch workers (`0` = physical cores) |
| `--stage2-workers <N>` | Concurrent Stage-2 curves (default `1`) |
| `--stage2-threads <N>` | Threads per Stage-2 EDS-BGS worker (`0` = physical cores / `stage2-workers`) |
| `--memory-mib <N>` | Stage-2 RAM budget in MiB (default `4096`, `0` = unlimited) |
| `--save <PATH>` | Atomically save Stage-1 checkpoints (`.s1`) |
| `--resume <PATH>` | Resume from checkpoint file(s), directories, or comma-separated paths |
| `--stage2-progress [PATH]` | Enable resumable Stage-2 progress sidecar |
| `--known <F>` / `--known-file <PATH>` | Divide out verified known factor(s) before running ECM (accepts [mersenne.ca/export](https://www.mersenne.ca/export/) factor files) |
| `--factor-file <PATH>` / `--no-factor-file` | Control where discovered factors are written (defaults to `./factor_M<p>_c<id>_<digits>d.txt`) |
| `--json` / `-v` / `--quiet` | Output formatting controls |

Run `./target/release/mersenne-ecm --help` for the complete list of options.

---

## Project Layout

- `src/stage1/simd_edwards.rs` — Portable `fearless_simd` batched Edwards `w`-NAF + IBDWT engine
- `src/stage1/cache.rs` — Stage-1 exponent plan & RLE signed `w`-NAF encoder
- `src/stage2/eds_bgs/` — Direct-Ratio EDS-BGS Stage 2 (`tool1`, `tool3`, `poly_conv`, `partitioned`, `wheel_eds`, `flint_ffi`, `mod_arith`, `progress`, `pipeline`)
- `src/curve_e16.rs` — `E_{16,Mers}` and `E_1` curve construction
- `src/sieve.rs` — SIMD Wheel-30 segmented prime sieve & FLINT-accelerated product trees
- `src/scheduler.rs` — Multi-worker Stage-1 / Stage-2 pipeline, slicing, and checkpoint orchestration
- `src/checkpoint.rs` — Atomic SHA-256-verified `.s1` checkpoint serialization

---

## Development Note

This codebase was written with AI assistance (**Gemini Neon**), developed and tested experimentally for Mersenne ECM research. While it includes unit tests and a built-in `--selftest` suite, treat it as experimental software and verify any discovered factors independently.

## License

The source code in this repository is licensed under the [MIT License](LICENSE).

At build/runtime it links dynamically against **FLINT 3**, **GMP**, and the [`rug`](https://crates.io/crates/rug) crate (all LGPL-3.0+), along with standard MIT/Apache-2.0 Rust crates listed in `Cargo.toml`.
