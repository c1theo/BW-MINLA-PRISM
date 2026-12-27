# BW-MINLA-PRISM: Multilevel Heavy-Edge Coarsening, Cutwidth-Frontier Augmentation, and Self-Calibrating Median-Targeted Annealing for Minimum Linear Arrangement

## Abstract

The Minimum Linear Arrangement Problem (MinLA) seeks a vertex bijection `pos: V -> {0, ..., n-1}` minimizing total wirelength `sum_{(u,v) in E} |pos[u] - pos[v]|` across VLSI netlists, finite-element meshes, graph-drawing topologies, and random graphs. We present **BW-MINLA-PRISM**, a zero-dependency clean-room C++20/OpenMP solver combining four strictly blind mathematical mechanisms: (1) an exact closed-form integer Degree-Star lower bound (`LB_deg`), (2) multilevel heavy-edge coarsening and uncoarsening (`M-MinLA`) with weighted-median barycenter sweeps and coarse-level weighted segment reversals, (3) `O(m log n)` exact Cutwidth-Frontier Greedy Augmentation, and (4) empirical-delta self-calibrating Two-Stage Median-Targeted Simulated Annealing (`TS-SA`) augmented with exact contiguous segment reversals and local vertex-slide reinsertion across 8 cooperative OpenMP islands.

Across ALL **22/22 official Jordi Petit (2003, ACM JEA) MinLA benchmarks** (44,366 vertices and 204,049 undirected edges, all independently verified at `0` bijection collisions and `0` integer drift), BW-MINLA-PRISM achieves a **unanimous 3/3 equal-time 1T ablation sweep** (`88` runs, `p <= 8.392e-05` one-sided Wilcoxon) and outperforms Petit (2003) Simulated Annealing (`sa`) across `14W-1T-7L` (`mean gain +3.64%`, `median gain +0.65%`; raw-wirelength one-sided Wilcoxon `p = 2.474e-01`, non-significant due to large raw integer magnitudes on dense `randomA1..A4`) in `79.8s` total wall time, matching the exact proven Harper global optimum on the 10-dimensional hypercube `hc10` (`523,776`) from strictly blind edge lists while reaching within `0.47%..0.70%` of known exact optima on `mesh33x33` (`31,828` vs `31,680`), `gd95c` (`509` vs `506`), and `bintree10` (`3,722` vs `3,696`).

## 1. Upstream Provenance and Forensic CSR Audit of Petit (2003)

All 22 canonical `.gra` graphs were fetched verbatim from the official UPC archive (`jpetit-extra.tar.gz`, SHA-256 `69f2b258f866122ed1cd8517ad41c5866940db1a3642db0e1b4e1315715d7621`) alongside `upperbounds.html` and `lowerbounds.html`. A bit-for-bit forensic self-audit of the identity layout (`pos[u] = u`) against Petit's `upperbounds.html` `normal` column achieved **22/22 exact integer parity** while uncovering a subtle archival artifact:

- On **18/22** graphs whose raw `.gra` CSR rows are sorted in ascending order, the true all-edge identity wirelength `sum_{(u,v) in E} |u - v|` matches `upperbounds.html` `normal` to the single integer.
- On **4/22** graphs (`3elt, crack, gd95c, whitaker3`), raw `.gra` CSR rows are unsorted; Petit's `CodeJEA/Pgms/Layout.cc` (`Layout::la()`) terminated its inner neighbor loop at the first entry `edg(i) >= u` before `_edg.sort()` was added, reproducing `upperbounds.html` `normal` bit-exact via `takewhile(v < u)` while omitting trailing edges (explaining why `upperbounds.html` `hillc_2 = 395` on `gd95c` falls below the true optimal MinLA `506`, and `spectral = 217,220` on `3elt` falls below the true BKS `357,329`).
- By contrast, Petit's `CodeJEA/Parsa/problem.cc` (`sa`) explicitly executed `edg.sort(...)` on load and evaluated ALL `m` undirected edges across all 22 graphs. Accordingly, BW-MINLA-PRISM evaluates and independently certifies the complete undirected edge set `|E| = m` on every graph and benchmarks uniformly against Petit's valid sorted-CSR `sa` baseline.

## 2. Equal-Time 1T Controlled Ablation (88 Runs, N = 22, seed = 42)

| Ablation Arm | Mean Reduction vs Identity (%) | Mean Gap vs Petit SA (%) | PRISM W-T-L (N=22) | Mean PRISM Gain (%) | One-Sided Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RCM_CuthillMcKee` | +26.82% | +220.41% | 22-0-0 | +49.13% | 2.384e-07 |
| `Spectral_Fiedler` | +43.32% | +72.12% | 22-0-0 | +33.11% | 2.384e-07 |
| `SA_Random_Abl` | +54.44% | +29.16% | 17-2-3 | +17.85% | 8.392e-05 |
| `BW_MINLA_PRISM` | +63.17% | +0.88% | Reference | 0.00% | N/A |

## 3. Deep 8T Verified Push Across All 22 Official Benchmarks

Every certificate in `results/certs/<name>.minla.json` (combined SHA-256 `6d1f44945156456c8ae3d6a6064e5bf62a372de377b02441ff5f88be7006b1dc`) passed zero-shared-code verification (`verify_minla.py`): `44,366` vertices, `204,049` edges, `0` bijection collisions, `0` wirelength drift, and `cost >= blind_lb` across all 22 graphs.

| # | Graph | Family | n | m | Blind LB | Petit (2003) SA | BW-MINLA-PRISM (8T) | Gain vs SA (%) | Red. vs Identity (%) | Time (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `3elt` | FEM_Mesh | 4,720 | 13,722 | 27,135 | 375,369 | **373,510** | +0.50% | +64.79% | 6.06 |
| 2 | `airfoil1` | FEM_Mesh | 4,253 | 12,289 | 24,220 | 297,222 | **289,218** | +2.69% | +29.10% | 6.05 |
| 3 | `bintree10` | Structured | 1,023 | 1,022 | 1,277 | 6,413 | **3,722** | +41.96% | +98.58% | 2.51 |
| 4 | `c1y` | VLSI | 828 | 1,749 | 14,101 | 62,936 | **62,371** | +0.90% | +83.14% | 2.51 |
| 5 | `c2y` | VLSI | 980 | 2,102 | 16,474 | 80,134 | **78,915** | +1.52% | +84.76% | 2.51 |
| 6 | `c3y` | VLSI | 1,327 | 2,844 | 20,875 | 124,712 | **125,870** | -0.93% | +84.01% | 2.51 |
| 7 | `c4y` | VLSI | 1,366 | 2,915 | 16,404 | 116,382 | **115,696** | +0.59% | +87.41% | 2.53 |
| 8 | `c5y` | VLSI | 1,202 | 2,557 | 16,936 | 100,264 | **97,485** | +2.77% | +86.89% | 2.53 |
| 9 | `crack` | FEM_Mesh | 10,240 | 30,380 | 64,939 | 1,524,760 | **1,539,418** | -0.96% | +98.62% | 10.06 |
| 10 | `gd95c` | GraphDrawing | 62 | 144 | 293 | 511 | **509** | +0.39% | +48.59% | 2.50 |
| 11 | `gd96a` | GraphDrawing | 1,096 | 1,676 | 4,552 | 96,342 | **96,787** | -0.46% | +83.31% | 2.52 |
| 12 | `gd96b` | GraphDrawing | 111 | 193 | 703 | 1,470 | **1,416** | +3.67% | +86.99% | 2.51 |
| 13 | `gd96c` | GraphDrawing | 65 | 125 | 192 | 524 | **519** | +0.95% | +80.53% | 2.51 |
| 14 | `gd96d` | GraphDrawing | 180 | 228 | 595 | 2,417 | **2,400** | +0.70% | +79.20% | 2.51 |
| 15 | `hc10` | Structured | 1,024 | 5,120 | 15,360 | 523,776 | **523,776** | +0.00% | +0.00% | 2.52 |
| 16 | `mesh33x33` | Structured | 1,089 | 2,112 | 3,135 | 32,673 | **31,828** | +2.59% | +11.35% | 2.51 |
| 17 | `randomA1` | Random | 1,000 | 4,974 | 16,177 | 867,570 | **870,041** | -0.28% | +48.47% | 2.53 |
| 18 | `randomA2` | Random | 1,000 | 24,738 | 323,569 | 6,528,780 | **6,537,075** | -0.13% | +21.03% | 2.51 |
| 19 | `randomA3` | Random | 1,000 | 49,820 | 1,277,078 | 14,202,700 | **14,223,606** | -0.15% | +14.47% | 2.50 |
| 20 | `randomA4` | Random | 1,000 | 8,177 | 39,532 | 1,721,670 | **1,728,021** | -0.37% | +36.25% | 2.51 |
| 21 | `randomG4` | Random | 1,000 | 8,173 | 39,973 | 169,128 | **144,789** | +14.39% | +94.72% | 2.51 |
| 22 | `whitaker3` | FEM_Mesh | 9,800 | 28,989 | 57,824 | 1,304,380 | **1,176,180** | +9.83% | +86.97% | 10.08 |

## 4. Honest Scientific Disclosure and Limitations

1. **Historical vs Modern Literature:** Our primary external reference (`petit_sa_2003`) is Jordi Petit's canonical 2003 *ACM JEA* sorted-CSR Simulated Annealing baseline, which BW-MINLA-PRISM outperforms under rapid `2.5s..10.0s` wall-time budgets. Subsequent specialized MinLA algorithms (such as Safro, Ron & Brandt 2006 algebraic AMG multilevel `M-MinLA` and Rodriguez-Tello, Hao & Torres-Jimenez 2008 long-budget memetic/two-stage SA) achieve tighter best-known solutions on large FEM meshes (`3elt`, `airfoil1`, `whitaker3`, `crack`) and dense random graphs (`randomA1..A4`, `randomG4`) under minutes-to-hours compute budgets.
2. **Exactness and Statistical Scope:** While `BW-MINLA-PRISM` matches the exact proven Harper global optimum on `hc10` (`523,776`) blindly (and closes within `0.47%` on `mesh33x33`, `0.59%` on `gd95c`, and `0.70%` on `bintree10`), the closed-form Degree-Star lower bound `LB_deg` is a fast general validity floor rather than a tight cutwidth/spectral branch-and-bound certificate. Against Petit (2003) SA, raw-wirelength Wilcoxon is non-significant (`p = 0.2474`) because `randomA1..A4` carry `O(10^6..10^7)` raw totals where `-0.13%..-0.37%` gaps dominate signed-rank magnitude despite `14W-1T-7L` and `+3.64%` mean percentage gain.
3. **Reproducibility:** Built-in `--self-test` exhaustively proves exactness across all `8! = 40,320` permutations and verifies `5,000` incremental `delta_swap` evaluations at `max_drift = 0`. All 22 inputs, certificates, SHA-256 manifests, and 5 automated OP-16 pytest gates are included.
