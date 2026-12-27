# BW-MINLA-PRISM

Clean-room zero-dependency native C++20/OpenMP solver for the **Minimum Linear Arrangement Problem (`MinLA`)**, evaluated and independently certified across **ALL 22/22 official Jordi Petit (2003, *ACM JEA*) benchmarks** (`44,366` vertices, `204,049` undirected edges).

## Headline Verified Results

- **Unanimous 3/3 Equal-Time 1T Ablation (`88` runs, `N = 22`, `seed = 42`):**
  - vs `RCM_CuthillMcKee`: `22W-0T-0L`, `+49.13%` improvement, one-sided Wilcoxon `p = 2.384e-07`
  - vs `Spectral_Fiedler`: `22W-0T-0L`, `+33.11%` improvement, one-sided Wilcoxon `p = 2.384e-07`
  - vs `SA_Random_Abl`: `17W-2T-3L`, `+17.85%` improvement, one-sided Wilcoxon `p = 8.392e-05`
- **Deep 8T Verified Push (`79.75s` wall time, `22/22` persisted bijection certificates independently verified):**
  - `14W-1T-7L` (`+3.64%` mean gain, `+0.65%` median gain vs Petit 2003 sorted-CSR `sa`, positive mean gain across all 5 graph families).
  - Blindly matches the exact proven Harper global optimum on `hc10` (`523,776`) and achieves `+41.96%` on `bintree10` (`3,722`), `+14.39%` on `randomG4` (`144,789`), `+9.83%` on `whitaker3` (`1,176,180`), and `+2.59%` on `mesh33x33` (`31,828`).
  - `44,366` vertices and `204,049` edges verified by zero-shared-code `verify_minla.py` at `0` bijection collisions and `0` wirelength drift (`15/15` hostile negative controls rejected; `5/5` pytest PASS).
- **22/22 Forensic CSR Audit:** Proves exact integer parity on all 22 official UPC `.gra` graphs (`18/22` sorted-CSR exact + `4/22` unsorted-CSR `takewhile(v < u)` exact on `3elt, crack, gd95c, whitaker3`).

## Quick Reproduction

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_minla_prism.cpp -o bw_minla_prism
./bw_minla_prism --self-test
python fetch_minla_petit22.py
python run_minla_suite.py
python generate_minla_report_and_plots.py
python -m pytest -v test_minla_op16.py
```

## Artifacts

- Preprint PDF (`CC-BY-4.0`): `BW_MINLA_PRISM_PREPRINT.pdf`
- Technical Report: `BW_MINLA_PRISM_PAPER.md`
- 4-Panel Verification Dashboard: `results/minla_prism_dashboard.png`
- Persisted Bijection Certificates (`22/22`): `results/certs/*.minla.json`

BespokeWorks AI Ltd (`https://bespokeworks.ai`) | Preprint `#232` (OR-Frontier Pillar `#36`)
