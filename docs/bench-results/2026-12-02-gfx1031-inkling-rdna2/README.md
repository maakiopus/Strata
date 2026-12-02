# RX 6700 XT (gfx1031, 12 GB): Inkling-2-Mini on the RDNA2 rocBLAS prompt route (2026-12-02)

A gfx1031 run of the RDNA2 Inkling prompt route (PR #7335), on the 12 GB card it has to share with a desktop.
The route reads prompts **3.1x faster than the same binary's generic kernels** (**4.1x** with `--chunk 1024`) and
**3.6x to 3.8x faster than the 0.1.67 package**. Decode is not the win: against 0.1.67 it is +10% / +5% at
4K / 16K, but against the same binary's generic arm it is level to -10%. Prompt speed is the reliable gain.

The PR description still lists gfx1031 under "Not run"; this community run postdates it.

## Rig

- AMD Radeon RX 6700 XT 12 GB (gfx1031, 40 CUs / 20 WGPs), Ryzen 5 5600G, 38 GiB DDR4, CachyOS kernel 7.3.6.
- ROCm 7.17 (HIP 7.17.26434), system rocBLAS 5.8 (`/opt/rocm/lib/librocblas.so.5`), whose
  `rocblas/library` carries the gfx1031 Tensile files. `ROCBLAS_TENSILE_LIBPATH=/opt/rocm/lib/rocblas/library`.
- Model: `Inkling-2-Mini-SQ-10.strata` (9.75 GiB). Server: `--max-context 32768 --kv fp8 --kv-offload on
  --vram-experts-gb 8.5 --draft off`, one slot. Idle VRAM after load: 1.6 GiB free of 12.0 GiB.
- Caveat: this is the 12 GB path, not the 16 GB one in `docs/AMD_HIP.md`; decode is expert-bound.
- Baseline: the 0.1.67 `linux-x86_64-hip-rx6000` package. Controlled baseline: the same 0.1.71 build with
  `STRATA_INK_ROCBLAS=0 STRATA_INK_ATTN_TILED=0` ("generic").
- PR build: `83f5ccae` (`pr/ink-rdna2-prompt`), standalone `strata-inkling` 0.1.71:

```sh
cmake -S engine/src/inkling2 -B build-inkling-gfx1031 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_HIP_ARCHS=gfx1031 -DSTRATA_ROCM_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build build-inkling-gfx1031 --target strata-inkling -j4
```

Without rocBLAS, only the prompt GEMMs fall back to the generic kernels (tiled attention still applies). This
run used the system rocBLAS. The 0.1.67 package predates the route, so a source build was needed as well.

## Prompt and decode, server path

A secret code at the start of a long prompt and a question at the end; temperature 0, 24 tokens answered.
Every run answered `7QZ-441` correctly.

| Prompt tokens | 0.1.67 | same binary, generic | PR, `--chunk 512` | PR, `--chunk 1024` + `STRATA_INK_KEEP_CHUNK=1` |
| ---: | ---: | ---: | ---: | ---: |
| 4,031 | 98.9 / 34.4 tok/s | 116.2 / 39.0 | **355.1 / 38.0** | **475.4 / 34.3** |
| 16,421 | 86.2 / 29.8 tok/s | 107.2 / 34.5 | **327.6 / 31.2** | **438.9 / 30.9** |
| 30,491 | not run | not run | not run | **311.1 / 13.8** |

The generic arm is the same binary with both route switches off at `--chunk 512`, so it isolates the route:
**3.06x** prefill at 4K and 16K. The 0.1.67 package is the user-facing baseline and includes the 0.1.68-0.1.71
changes, hence its larger 3.6x-3.8x gap. `--chunk 1024` adds **34%** in the paired first runs (4.09x over
generic).

The 31K decode is the 12 GB ceiling showing: prompt speed holds up (311 tok/s), decode falls to 13.8 tok/s.
The cause was not isolated (expert streaming, K/V placement or both).

`--chunk 1024` without `STRATA_INK_KEEP_CHUNK=1` is capped back to 512 because only 1.6 GiB is free after load
(the cap is 2.5 GiB). With the switch, VRAM peaked at 10.75 GiB of 12.0 GiB. It buys prompt speed and gives back
a little decode at 4K; at 16K decode is level.

The sliding-window ring was checked on gfx1031 with the same switches: `--ring-check 64` on 2,048 token ids
returned `RESULT: ok`, KL median 0.00033 (max 0.0112), 97.5% top-1 overall and 100% on the 24 rows at position
>= 1,024.

## Engine `--bench`, synthetic prompt, 64 generated

| Prompt | 0.1.67 prefill / decode | PR prefill / decode |
| ---: | ---: | ---: |
| 2,048 | 98.3 / 31.7 | **474.1 / 36.0** |
| 8,192 | 90.9 / 23.3 | **388.7 / 33.4** |
| 16,384 | 62.6 / 6.3 | **369.0 / 31.2** |
| 23,288 | 62.1 / 5.1 | **353.2 / 29.4** |

The 0.1.67 bench decode at 16K/23K collapses in the bench path; the server measured 29.8 tok/s at 16.4K on the
same binary. Use the server rows above for decode.

## Which part does what (2K bench)

| Arm | Prefill | Decode |
| --- | ---: | ---: |
| generic (`STRATA_INK_ROCBLAS=0 STRATA_INK_ATTN_TILED=0`) | 130.0 | 36.0 |
| tiled attention only (`STRATA_INK_ROCBLAS=0`) | 147.1 | 35.9 |
| rocBLAS only (`STRATA_INK_ATTN_TILED=0`) | 313.5 | 34.0 |
| both (default) | **474.1** | **36.0** |

`STRATA_INK_PIN_CORE=1` was slightly slower on this card at 8.5 GiB of VRAM experts (2K: 464.4 / 34.8;
23.3K: 353.0 / 28.6), unlike the 16 GB result in the PR. Raising `--vram-experts-gb` to 9.0 or 9.3 changed
nothing measurable; the engine's post-load free VRAM stayed at 1.6 GiB.

## Limits

- One run per cell, and a repeat at 4K/16K moved prompt speed by up to 10% (475 -> 523 tok/s at 4K) and decode
  by up to 15% (34.3 -> 38.7). The prompt ratios above are the first runs; decode differences under ~15% are
  not a result.
- Tested to 30.5K prompt on gfx1031. 64K, 128K and 256K were not run; the 12 GB card has ~4.2 GiB of FP8 KV at
  256K, so that path needs KV offload and is not the target of this route.
- Correctness is needle retrieval plus `--ring-check`, not a KLD run. The PR's own gfx1030 KLD (SQ-15) is 0.0042
  against 0.0046 generic; this run is SQ-10 and does not repeat it.
- The PR author built with ROCm 7.2.4; this build used ROCm 7.17 and compiled without errors for gfx1031.
