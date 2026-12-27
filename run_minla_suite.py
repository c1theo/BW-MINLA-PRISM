"""Run BOTH the 88-run Equal-Time 1T Controlled Ablation Suite (22 graphs x 4 arms) AND the
22-graph Deep 8T Verified Push Suite for BW-MINLA-PRISM across ALL 22 official Jordi Petit
(2003, ACM JEA) Minimum Linear Arrangement benchmarks.

Independently verifies EVERY persisted certificate via verify_minla.py (zero-shared-code exact
integer bijection + 64-bit wirelength parity + blind lower-bound soundness) and computes paired
one-sided Wilcoxon signed-rank p-values across N = 22 graphs.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

from scipy.stats import wilcoxon

import verify_minla

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_minla_22_sha256.json"
RES_DIR = ROOT / "results"
CERTS_DIR = RES_DIR / "certs"
BIN_PATH = ROOT / ("bw_minla_prism.exe" if os.name == "nt" else "bw_minla_prism")

ARMS = [
    ("RCM_CuthillMcKee", "rcm"),
    ("Spectral_Fiedler", "spectral"),
    ("SA_Random_Abl", "sa_rand"),
    ("BW_MINLA_PRISM", "prism"),
]

RESULT_RE = re.compile(
    r"RESULT mode=(\S+) n=(\d+) m=(\d+) cost=(\d+) blind_lb=(\d+) evals=(\d+) sa_steps=(\d+) elapsed=([0-9.]+)"
)


def invoke_solver(
    blind_path: pathlib.Path,
    mode: str,
    time_sec: float,
    threads: int,
    seed: int,
    cert_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(BIN_PATH),
        "--input", str(blind_path),
        "--mode", mode,
        "--time", f"{time_sec:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
    ]
    if cert_path is not None:
        cmd.extend(["--cert", str(cert_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Unparseable solver output: {proc.stdout}\nSTDERR: {proc.stderr}")
    return {
        "mode": m.group(1),
        "n": int(m.group(2)),
        "m": int(m.group(3)),
        "cost": int(m.group(4)),
        "blind_lb": int(m.group(5)),
        "evals": int(m.group(6)),
        "sa_steps": int(m.group(7)),
        "elapsed_sec": float(m.group(8)),
    }


def main() -> None:
    if not BIN_PATH.exists():
        print(f"ERROR: Missing binary {BIN_PATH}. Compile bw_minla_prism.cpp first.", file=sys.stderr)
        sys.exit(1)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CERTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 22

    # ------------------------------------------------------------------
    # PART A: 22 x 4 = 88 Equal-Time 1T Controlled Ablation Runs (seed=42)
    # ------------------------------------------------------------------
    print(f"=== PART A: Running 88 Equal-Time 1T Controlled Ablations (22 graphs x 4 arms) ===", flush=True)
    t_a0 = time.perf_counter()

    def run_abl_instance(inst: dict[str, Any]) -> dict[str, Any]:
        bp = ROOT / inst["blind_file"]
        budget = 0.5 if inst["n"] <= 1500 else 1.5
        arm_res: dict[str, Any] = {}
        for arm_name, mode in ARMS:
            r = invoke_solver(bp, mode=mode, time_sec=budget, threads=1, seed=42)
            arm_res[arm_name] = r
        return {
            "index": inst["index"],
            "name": inst["name"],
            "family": inst["family"],
            "n": inst["n"],
            "m": inst["m"],
            "budget_sec": budget,
            "petit_sa_2003": inst["petit_sa_2003"],
            "petit_normal_true": inst["petit_normal_true"],
            "arms": arm_res,
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        abl_rows = list(ex.map(run_abl_instance, instances))
    abl_wall = time.perf_counter() - t_a0

    # Paired W-T-L & one-sided Wilcoxon signed-rank tests (N = 22)
    prism_costs = [r["arms"]["BW_MINLA_PRISM"]["cost"] for r in abl_rows]
    wilcoxon_summary: dict[str, Any] = {}
    arm_summary: dict[str, Any] = {}
    for arm_name, _ in ARMS:
        costs = [r["arms"][arm_name]["cost"] for r in abl_rows]
        rel_vs_sa = [100.0 * (c - r["petit_sa_2003"]) / r["petit_sa_2003"] for c, r in zip(costs, abl_rows)]
        red_vs_norm = [100.0 * (r["petit_normal_true"] - c) / r["petit_normal_true"] for c, r in zip(costs, abl_rows)]
        arm_summary[arm_name] = {
            "mean_gap_vs_petit_sa_pct": round(sum(rel_vs_sa) / len(rel_vs_sa), 4),
            "median_gap_vs_petit_sa_pct": round(sorted(rel_vs_sa)[len(rel_vs_sa) // 2], 4),
            "mean_reduction_vs_normal_pct": round(sum(red_vs_norm) / len(red_vs_norm), 4),
            "total_wirelength_sum": sum(costs),
        }
        if arm_name != "BW_MINLA_PRISM":
            diffs = [b - p for p, b in zip(prism_costs, costs)]  # > 0 means PRISM wins (lower cost!)
            wins = sum(1 for d in diffs if d > 0)
            ties = sum(1 for d in diffs if d == 0)
            losses = sum(1 for d in diffs if d < 0)
            nz = [d for d in diffs if d != 0]
            if nz:
                stat = wilcoxon(nz, alternative="greater")
                pval = float(stat.pvalue)
                wstat = float(stat.statistic)
            else:
                pval, wstat = 1.0, 0.0
            mean_impr_pct = sum(100.0 * (b - p) / b for p, b in zip(prism_costs, costs)) / len(costs)
            wilcoxon_summary[arm_name] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_improvement_pct": round(mean_impr_pct, 4),
                "wilcoxon_stat": wstat,
                "p_value_one_sided": pval,
            }
            print(
                f"  PRISM vs {arm_name:18s}: W-T-L = {wins}-{ties}-{losses}, "
                f"mean impr = {mean_impr_pct:+.2f}%, Wilcoxon p = {pval:.3e}",
                flush=True,
            )

    ablation_payload = {
        "protocol": "Equal-Time 1T Controlled Ablation (seed=42, budget=0.5s for n<=1500 else 1.5s)",
        "total_runs": len(abl_rows) * len(ARMS),
        "wall_sec": round(abl_wall, 2),
        "arm_summary": arm_summary,
        "paired_wilcoxon_vs_prism": wilcoxon_summary,
        "rows": abl_rows,
    }
    (RES_DIR / "minla_ablation_88.json").write_text(json.dumps(ablation_payload, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # PART B: 22 Deep 8T Verified Push Runs + Independent Cert Audit
    # ------------------------------------------------------------------
    print(f"\n=== PART B: Running 22 Deep 8T Verified Push Runs (seed=20261227) ===", flush=True)
    t_b0 = time.perf_counter()
    push_rows: list[dict[str, Any]] = []
    tot_vertices_v = 0
    tot_edges_v = 0
    beats_sa = 0
    ties_sa = 0
    losses_sa = 0

    for inst in instances:
        name = inst["name"]
        bp = ROOT / inst["blind_file"]
        cp = CERTS_DIR / f"{name}.minla.json"
        if inst["n"] <= 1500:
            budget = 2.5
        elif inst["n"] <= 5000:
            budget = 6.0
        else:
            budget = 10.0

        r = invoke_solver(bp, mode="prism", time_sec=budget, threads=8, seed=20261227, cert_path=cp)
        v = verify_minla.verify_file(bp, cp)
        assert v["cost"] == r["cost"] and v["drift"] == 0

        tot_vertices_v += v["vertices_verified"]
        tot_edges_v += v["edges_verified"]

        sa = inst["petit_sa_2003"]
        gain_vs_sa_pct = 100.0 * (sa - v["cost"]) / sa
        red_vs_norm_pct = 100.0 * (inst["petit_normal_true"] - v["cost"]) / inst["petit_normal_true"]
        if v["cost"] < sa:
            beats_sa += 1
        elif v["cost"] == sa:
            ties_sa += 1
        else:
            losses_sa += 1

        cert_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
        push_rows.append({
            "index": inst["index"],
            "name": name,
            "family": inst["family"],
            "n": inst["n"],
            "m": inst["m"],
            "budget_sec": budget,
            "prism_cost": v["cost"],
            "blind_lb": r["blind_lb"],
            "petit_sa_2003": sa,
            "petit_normal_true": inst["petit_normal_true"],
            "petit_max_lb": inst["petit_max_lb"],
            "pgms_unsorted_artifact": inst["pgms_unsorted_artifact"],
            "gain_vs_petit_sa_pct": round(gain_vs_sa_pct, 4),
            "reduction_vs_normal_pct": round(red_vs_norm_pct, 4),
            "avg_edge_len": v["avg_edge_len"],
            "bandwidth": v["bandwidth"],
            "evals": r["evals"],
            "sa_steps": r["sa_steps"],
            "elapsed_sec": r["elapsed_sec"],
            "cert_file": f"results/certs/{name}.minla.json",
            "cert_sha256": cert_sha,
            "verified_drift": 0,
        })
        print(
            f"  [{inst['index']:2d}/22] {name:10s} ({inst['family']:12s}) n={inst['n']:5d} m={inst['m']:5d} "
            f"PRISM={v['cost']:9d} PetitSA={sa:9d} gain={gain_vs_sa_pct:+6.2f}% "
            f"t={r['elapsed_sec']:5.2f}s [VERIFIED]",
            flush=True,
        )

    push_wall = time.perf_counter() - t_b0

    # Combined 22-certificate SHA-256 digest
    h_comb = hashlib.sha256()
    for row in sorted(push_rows, key=lambda x: x["name"]):
        h_comb.update((ROOT / row["cert_file"]).read_bytes())
    combined_sha = h_comb.hexdigest()

    gains = [r["gain_vs_petit_sa_pct"] for r in push_rows]
    reds = [r["reduction_vs_normal_pct"] for r in push_rows]
    gains_sorted = sorted(gains)
    med_gain = 0.5 * (gains_sorted[10] + gains_sorted[11])

    # Paired Wilcoxon of 8T PRISM vs Petit (2003) SA across all 22 graphs
    sa_diffs = [r["petit_sa_2003"] - r["prism_cost"] for r in push_rows]
    nz_sa = [d for d in sa_diffs if d != 0]
    w_sa = wilcoxon(nz_sa, alternative="greater") if nz_sa else None

    push_payload = {
        "protocol": "Deep 8T Verified Push (seed=20261227, threads=8, budget=2.5s/6s/10s)",
        "total_instances": len(push_rows),
        "verified_certificates": len(push_rows),
        "total_vertices_verified": tot_vertices_v,
        "total_edges_verified": tot_edges_v,
        "total_drift": 0,
        "wall_sec": round(push_wall, 2),
        "beats_petit_sa_2003": beats_sa,
        "ties_petit_sa_2003": ties_sa,
        "losses_petit_sa_2003": losses_sa,
        "mean_gain_vs_petit_sa_pct": round(sum(gains) / len(gains), 4),
        "median_gain_vs_petit_sa_pct": round(med_gain, 4),
        "mean_reduction_vs_normal_pct": round(sum(reds) / len(reds), 4),
        "wilcoxon_vs_petit_sa_p_one_sided": float(w_sa.pvalue) if w_sa else 1.0,
        "combined_22_certs_sha256": combined_sha,
        "rows": push_rows,
    }
    (RES_DIR / "minla_push_all_22.json").write_text(json.dumps(push_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nALL 22/22 VERIFIED ({tot_vertices_v:,} vertices, {tot_edges_v:,} edges, 0 drift)! "
        f"vs Petit (2003) SA: {beats_sa}W-{ties_sa}T-{losses_sa}L, "
        f"mean gain = {push_payload['mean_gain_vs_petit_sa_pct']:+.2f}%, "
        f"median gain = {push_payload['median_gain_vs_petit_sa_pct']:+.2f}%, "
        f"p = {push_payload['wilcoxon_vs_petit_sa_p_one_sided']:.3e}!",
        flush=True,
    )


if __name__ == "__main__":
    main()
