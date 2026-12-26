# Correlation-Guided Interleaver Design for Multi-Bit ICS-LoRa

Simulation and analysis code for the paper

> H. A. Sakr and M. Fouda, "Correlation-Guided Interleaver Design for Multi-Bit Interleaved Chirp Spreading LoRa: Bounds, Low-Correlation Constructions, and Direct-to-Satellite Evaluation," submitted to *IEEE Transactions on Vehicular Technology*.

The repository contains the interleaver codebooks (PGL-32, SSK-PGL-16, SO-4, SO-8, LC-32), the scripts that produce every table and figure of the paper and of its Supplementary Material, and the intermediate results in `work/`, so that each step can be run on its own.

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `matplotlib` and `networkx`; `torch` is needed for the GPU Monte Carlo scripts and for some CPU checks (`pip install -r requirements.txt`). Run every command from the repository root, for example `python3 code/pgl.py`. All paths are relative.

## 1. Monte Carlo simulation (GPU)

Each `icss_r1_gpu*.py` file is a single self-contained script for one GPU (tested on an NVIDIA T4). Results are checkpointed after every point, so an interrupted run can be resumed. The results used in the paper are stored as `work/gpu_results_part*.json`.

| File | Content | Used for |
|---|---|---|
| `icss_r1_gpu.py` | AWGN SER at 10⁻³, residual CFO, Doppler rate, CFO estimation | Tables IV and V, Fig. 6(a) |
| `icss_r1_gpu_part2.py`, `icss_r1_gpu_part3.py` | receive filter, timing offset, phase noise, CFO estimation at SF11 and SF12 | Table V |
| `icss_r1_gpu_part4.py` | SER tables over (E_s/N_0, CFO, Doppler rate); packet validation for the frame without explicit header | Section VI, Table S-VII |
| `icss_r1_gpu_part5.py` | BER, IQ imbalance, Rayleigh fading | Tables IV and V |
| `icss_r1_gpu_part6.py` | standard-frame Doppler-rate runs, standard-frame packet validation, low-SNR extension of the SER tables | Table V, Fig. 6(b), Section VI-A, Table S-VI |

## 2. Codebooks and analytical results (CPU)

| Step | Script | Output |
|---|---|---|
| PGL(2,q) classes, Singer-cycle labeling, bound checks | `code/pgl.py`, `code/run_bound.py` | `work/pgl_B*.npy`, `work/bound_check.json` |
| All-bin correlation of the 42 classes | `code/allbin_b8.py` | `work/rho42_allbin_b8.json` |
| Cross-direction couplings | `code/run_cross.py` | `work/X42_SF*.npy` |
| SF7 leakage of every class and translate | `code/rank_spec.py` | `work/leak_SF7.npy`, `work/spec_pgl.json` |
| PGL-32 and SSK-PGL-16 codebooks | `code/make_codebooks.py` | `work/PGL32.npy`, `work/SSKPGL16.npy`, `work/sskpgl16_idx.npy` |
| SO-4 and SO-8 | `code/mu3.py`, `code/small_sets.py` | `work/OPT4.npy`, `work/OPT8.npy` (SO-4 and SO-8 in the paper; files with `OPT-4`/`OPT-8` in their names refer to the same sets) |
| Sets with μ = 3 and μ = 4 | `code/mu3ls.py` | 45 and 198 interleavers |
| Random 32-sets | `code/randsets.py` | `work/randsets_SF7_all.json` |
| Table III | `code/t22a.py` | `work/table3_sets.json`, `work/t22a.json` |
| Table IV (approximation (8) and bounds) | `code/gen_table4.py` | `work/table4_new.json` |
| Fig. 4(a) | `code/f5a_data.py`, `code/f5a_uni.py` | `work/f5a_*.json` |
| SER tables from approximation (8) | `code/sertab.py` | `work/sertab_SF*_*.npy` |
| Spectrum (Section V-C, Table S-X) | `code/spectrum.py`, `code/spec_table.py` | `work/spec_table.json` |
| Co-channel capture (Section V-D) | `code/collide.py`, `code/collide_hdr.py` | `work/collide.json`, `work/collide_hdr.json` |

The core routines are in `code/engine_awgn.py` (approximation (8) and the union bound), `code/schemes.py` (scheme definitions) and `code/coupling.py`.

## 3. Direct-to-satellite pass evaluation (CPU)

```
python3 code/phase3.py  work/gpu_results_part4.json work/gpu_results_part6.json   # Table VI and sensitivity
python3 code/phase3b.py work/gpu_results_part4.json work/gpu_results_part6.json   # coded operation, decision table
python3 code/phase3c.py work/gpu_results_part4.json work/gpu_results_part6.json   # Table VII
python3 code/validate_pkt.py                                                      # Tables S-VI and S-VII
```

`code/system.py` contains the pass model: geometry, link budget, shadowed-Rician states, SER tables, the standard LoRa frame and time on air, the packet error models (11) and (12), and both duty-cycle schedules. `code/system_v1_noheader.py` is the model for the frame without explicit header used in Table S-VII.

## 4. Figures and supplementary tables

All figures are written to `figs/` at 600 dpi.

```
python3 code/figs_r1.py; python3 code/figs_r1_rest.py; python3 code/figs_r1_f45.py
python3 code/figs_r1_f6b.py; python3 code/figs_r1_f8.py; python3 code/figs_f03.py; python3 code/figs_f0102.py
python3 code/gen_supp_tables.py
```

## License

MIT License (see `LICENSE`).
