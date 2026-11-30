# TSS-for-HR-HT: Threshold Space Search for strongly stable matchings with ties

Code, instances and raw results for

> U. T. Nguyen and S. X. Tran, *Fair Seats at Minimum Cost: Threshold Space Search and Capacity Transfer for Strongly Stable Matchings with Ties*. Manuscript submitted for publication, 2026.

The setting is the Hospitals/Residents problem with ties on the hospital side (HR-HT). When no strongly stable matching exists, quotas must be raised; we minimise the maximum increase (MinMax) or a weighted increase (MinSum-Cost), and we study capacity transfer under a fixed total capacity.

Threshold Space Search (TSS) keeps a vector of proposal thresholds instead of a quota vector and evaluates it by the threshold algorithm TA. Every threshold vector yields a strongly stable augmentation, so no stability check is needed, and raising a threshold can be evaluated incrementally. Threshold local search (TLS), tabu search, simulated annealing, ILS and the matheuristic LNS-ILP are TSS methods.

All instances are **synthetic**. They are generated from the seeds given below and calibrated only to aggregate public statistics (the 2026 national percentile tables in `data/moet2026/`) and to Circular 06/2026/TT-BGDĐT (`data/regulations/`). The repository contains no personal or institutional data.

## Algorithms of the article

| Article | Code |
|---|---|
| Algorithm 1, threshold algorithm TA | `code/tss/fs.py`: `TA.solve`, `TA.run` |
| Algorithm 2, Threshold Space Search (generic scheme) | `code/tss/meta.py`: `Searcher` |
| Table 2, TSS methods | `code/tss/meta.py`: `greedy`, `tls_t`, `tabu`, `sa`, `ils` |
| Algorithm 3, EvalRaise (incremental evaluation) | `code/tss/fs.py`: `eval_raise` |
| Algorithm 4, TLS and TLS-T | `code/tss/fs.py`: `tls`; `code/tss/meta.py`: `tls_t` |
| Algorithm 5, LNS-ILP | `code/tss/ext2.py`: `lns_ilp` |
| Integer programs (1)–(3), cut-off form | `code/tss/fs.py`: `ilp`; `code/tss/ext2.py`: `Model` |
| Capacity transfer (4)–(8) | `code/tss/fs.py`: `transfer_ilp` |
| Fewest unfair rejections with a seat budget | `code/tss/ext.py`: `min_unfair_ilp` |
| Quota-space searches (Sect. 5.3) | `code/tss/ext.py`: `qsearch` |
| Admission rules (STB, Vietnamese rule, Hungarian rule) | `code/tss/e6e8.py` |
| Instance generator (Sect. 5.1) | `code/tss/fs.py`: `gen_admission` |
| Instances calibrated to the 2026 rules (Sect. 5.6) | `code/tss/nat26.py` |
| Strong-stability checker (Sect. 5.2) | `code/tss/fs.py`: `strongly_stable` |

## Contents

| Folder | Content |
|---|---|
| `code/tss/` | Python code of all methods and the experiment drivers (`run_*.py`). Tests: `test_algorithms.py` (Algorithms 1–4 as stated in the article, reproduction of the stored S1–S2 results), `test_basic.py`, `verify.py` (structural results). |
| `code/tools/` | Theory checks, statistical tests, plotting. |
| `results/` | Raw per-instance CSV files and the commands (`run_one.sh`, `jobs.txt`, `*.py`) of every experiment, one folder per run. |
| `data/` | Public calibration data (2026 percentile tables, regulation). |

## Where each result comes from

| Article | Results folder(s) |
|---|---|
| Table 6 (scenario ladder), Tables 8–9 (quality S1–S4) | `rerun_2026-11-04/ladder_*`, `quality_*`, `tabu_fix/`; S4: `ext_2026-11-09/E1E3_quality_S4_*`; ILP in cut-off form: `cutoff_2026-11-14/cutq_*`; statistics: `unify_2026-11-10/`, `unify_cutoff/` |
| Table 7 (threshold vs quota space) | `ext_2026-11-09/e10_*`, `E10_tests.csv` |
| LNS-ILP (Sect. 5.4), Fig. S1 (anytime) | `lnscut_2026-11-14/`, `ext2_2026-11-09/anytime_*`, `e12_*` |
| Tables S3–S4 (scale, incremental evaluation) | `rerun_2026-11-04/scale_*`, `incr/`; `timing_idle_2026-11-13/` |
| Table S5 (ILP formulations) | `ext2_2026-11-09/b8_*`, `cutoff_2026-11-14/cutq_*`, `chain_2026-11-11/` |
| Fig. 2, Table S1 (granularity, sensitivity) | `rerun_2026-11-04/gran/`, `unify_2026-11-10/table2_and_sens.py` |
| Fig. 3 (boundary-tie model) | `ext_2026-11-09/e13/` |
| Table 10 (2026 rules) | `rerun_2026-11-04/nat26_*`, `review_2026-11-13/merged/` |
| Table 11, Table S2 (Transfer) | `rerun_2026-11-04/transfer_*`, `review_2026-11-13/E7_delta_*`, `transfer_S1_redo/`, `cutoff_2026-11-14/transfer_cut_*` |
| Table 12 (fixed or budgeted capacity) | `rerun_2026-11-04/e8_*`, `ext_2026-11-09/E14_all.csv`, `e14_*`, `e11_*`; `ext2_2026-11-09/f3e6_*`; `review_2026-11-13/e14lite_*` |
| Table S6 (cost models) | `review_2026-11-13/costsens_*` |
| Table S7, Online Resource Sect. S2 (subject combinations) | `ext2_2026-11-09/e16_*` |
| Online Resource Sect. S3 (applicant welfare) | `ext2_2026-11-09/e15_*` |
| Online Resource Sect. S5 (incentives) | `review_2026-11-13/manip_*` |
| Multi-start TLS (Sect. 5.4) | `ext2_2026-11-09/b6_*` |
| Structural checks (Sect. 5.2) | `rerun_2026-11-04/verify/`, `code/tools/ta_theory_check.py`, `code/tss/test_basic.py`, `code/tss/test_algorithms.py` |

Seeds: S1–S6 ladder 7000+; granularity 40000+; sensitivity 50000+; tuning 1000–1009; 2026-rule markets 8000+.

## Environment and usage

Python ≥ 3.11 (results produced with Python 3.13), packages in `code/tss/requirements.txt` (HiGHS via `highspy` 1.15.1).

```
python3 -m venv .venv && .venv/bin/pip install -r code/tss/requirements.txt
cd code/tss
../../.venv/bin/python test_algorithms.py ../../results   # Algorithms 1-4; reproduces the stored S1-S2 results
../../.venv/bin/python test_basic.py                      # running example, brute force, incremental = scratch
../../.venv/bin/python nat26.py rule2026 5 300            # 2026-rule instances, 5 seeds, ILP limit 300 s
```

Each `results/<run>/run_one.sh` and `jobs.txt` give the exact commands of that run. Running times depend on the machine and on parallel load (see the Computational environment paragraph of the article).

## Citation

If you use this code, please cite the article above.

## Licence

Code: MIT licence (see `LICENSE`). Data and results: CC BY 4.0. The regulation in `data/regulations/` is a public document of the Ministry of Education and Training of Vietnam.
