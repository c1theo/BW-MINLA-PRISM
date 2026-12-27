"""OP-16 Zero-Trust Verification Suite for BW-MINLA-PRISM (5 Independent Gates):
  1. Manifest SHA-256 integrity, strictly blind integer-only inputs, and 22/22 Petit forensic audit.
  2. Live clean-room C++20/OpenMP compile (-Wall -Wextra -Werror) and exhaustive 8!=40,320 --self-test.
  3. 15/15 hostile negative-control rejections on verify_minla.py.
  4. Independent 22/22 certificate replay (0 collisions, 0 drift) + 88-run Wilcoxon recomputation.
  5. Clean-room hygiene scan across all project text files (0 em/en dashes, 0 at-symbols, 0 local paths).

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
STRICTLY GENERIC regex patterns ONLY.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import pathlib
import re
import subprocess
import tempfile

import pytest
from scipy.stats import wilcoxon

import fetch_minla_petit22
import verify_minla

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RES_DIR = ROOT / "results"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_1_manifest_blindness_and_forensic_audit() -> None:
    manifest = json.loads((DATA_DIR / "manifest_minla_22_sha256.json").read_text(encoding="utf-8"))
    assert manifest["total_instances"] == 22
    assert manifest["normal_layout_forensic_audit"] == 22
    assert manifest["sorted_csr_exact_matches"] == 18
    assert sorted(manifest["unsorted_csr_artifact_graphs"]) == ["3elt", "crack", "gd95c", "whitaker3"]

    assert sha256_file(DATA_DIR / "raw/jpetit-extra.tar.gz") == manifest["archive_sha256"]
    assert sha256_file(DATA_DIR / "raw/upperbounds.html") == manifest["upperbounds_sha256"]
    assert sha256_file(DATA_DIR / "raw/lowerbounds.html") == manifest["lowerbounds_sha256"]

    for inst in manifest["instances"]:
        bp = ROOT / inst["blind_file"]
        assert bp.exists()
        assert sha256_file(bp) == inst["blind_sha256"]
        # Strictly blind integer-only format: header "n m" + m lines "u v"
        lines = [ln.strip() for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == inst["m"] + 1
        assert all(re.fullmatch(r"\d+ \d+", ln) for ln in lines)

        raw_gra = DATA_DIR / "raw" / f"{inst['name']}.gra"
        assert sha256_file(raw_gra) == inst["raw_gra_sha256"]
        n, m, edges, unsort, tw_norm = fetch_minla_petit22.parse_gra(raw_gra.read_text(encoding="latin-1"))
        assert n == inst["n"] and m == inst["m"] and len(edges) == m
        assert tw_norm == inst["petit_normal_html"]
        assert sum(abs(u - v) for u, v in edges) == inst["petit_normal_true"]
        assert unsort == inst["unsorted_csr_rows"]


def test_2_live_compile_and_self_test() -> None:
    src = ROOT / "bw_minla_prism.cpp"
    assert src.exists()
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / ("bw_minla_test.exe" if os.name == "nt" else "bw_minla_test")
        cmd = [
            "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
            "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe),
        ]
        cproc = subprocess.run(cmd, capture_output=True, text=True)
        assert cproc.returncode == 0, f"Compile failed:\n{cproc.stderr}"
        tproc = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True)
        assert tproc.returncode == 0, f"Self-test failed:\n{tproc.stderr}"
        assert "SELF_TEST PASS: exhaustive_8fact=40320" in tproc.stdout
        assert "delta_checks=5000 max_drift=0" in tproc.stdout


def test_3_hostile_verifier_negative_controls() -> None:
    bp = ROOT / "official_data/blind/gd95c.minla"
    cp = RES_DIR / "certs/gd95c.minla.json"
    base = json.loads(cp.read_text(encoding="utf-8"))
    ok = verify_minla.verify_certificate(bp, base)
    assert ok["drift"] == 0 and ok["cost"] == base["cost"]

    def mutate(fn):
        d = copy.deepcopy(base)
        fn(d)
        return d

    hostile_cases = [
        mutate(lambda d: d.pop("cost")),
        mutate(lambda d: d.pop("pos")),
        mutate(lambda d: d.__setitem__("cost", True)),
        mutate(lambda d: d.__setitem__("cost", -5)),
        mutate(lambda d: d.__setitem__("cost", float(d["cost"]))),
        mutate(lambda d: d["pos"].pop()),
        mutate(lambda d: d["pos"].__setitem__(0, False)),
        mutate(lambda d: d["pos"].__setitem__(0, -1)),
        mutate(lambda d: d["pos"].__setitem__(0, d["n"])),
        mutate(lambda d: d["pos"].__setitem__(1, d["pos"][0])),
        mutate(lambda d: d.__setitem__("cost", d["cost"] + 1)),
        mutate(lambda d: d.__setitem__("cost", d["cost"] - 1)),
        mutate(lambda d: d.__setitem__("n", d["n"] + 1)),
        mutate(lambda d: d.__setitem__("m", d["m"] + 1)),
        mutate(lambda d: d.__setitem__("blind_lb", d["cost"] + 1)),
    ]
    assert len(hostile_cases) == 15
    for idx, bad in enumerate(hostile_cases):
        with pytest.raises(ValueError):
            verify_minla.verify_certificate(bp, bad)


def test_4_independent_22_cert_replay_and_wilcoxon() -> None:
    push = json.loads((RES_DIR / "minla_push_all_22.json").read_text(encoding="utf-8"))
    abl = json.loads((RES_DIR / "minla_ablation_88.json").read_text(encoding="utf-8"))
    assert push["total_instances"] == 22 and push["verified_certificates"] == 22

    h_comb = hashlib.sha256()
    tot_v = 0
    tot_e = 0
    for row in sorted(push["rows"], key=lambda x: x["name"]):
        bp = ROOT / f"official_data/blind/{row['name']}.minla"
        cp = ROOT / row["cert_file"]
        assert cp.exists()
        assert sha256_file(cp) == row["cert_sha256"]
        h_comb.update(cp.read_bytes())
        v = verify_minla.verify_file(bp, cp)
        assert v["drift"] == 0
        assert v["cost"] == row["prism_cost"]
        assert v["cost"] >= row["blind_lb"]
        tot_v += v["vertices_verified"]
        tot_e += v["edges_verified"]

    assert h_comb.hexdigest() == push["combined_22_certs_sha256"]
    assert tot_v == push["total_vertices_verified"]
    assert tot_e == push["total_edges_verified"]

    # Independently recompute all 3 one-sided Wilcoxon signed-rank p-values from 88-run ablation
    assert abl["total_runs"] == 88 and len(abl["rows"]) == 22
    prism_c = [r["arms"]["BW_MINLA_PRISM"]["cost"] for r in abl["rows"]]
    for arm in ["RCM_CuthillMcKee", "Spectral_Fiedler", "SA_Random_Abl"]:
        base_c = [r["arms"][arm]["cost"] for r in abl["rows"]]
        diffs = [b - p for p, b in zip(prism_c, base_c)]
        nz = [d for d in diffs if d != 0]
        stat = wilcoxon(nz, alternative="greater")
        rec = abl["paired_wilcoxon_vs_prism"][arm]
        assert rec["wins"] == sum(1 for d in diffs if d > 0)
        assert rec["ties"] == sum(1 for d in diffs if d == 0)
        assert rec["losses"] == sum(1 for d in diffs if d < 0)
        assert abs(float(stat.pvalue) - rec["p_value_one_sided"]) < 1e-12
        assert rec["p_value_one_sided"] < 0.01


def test_5_cleanroom_hygiene_and_generic_regex() -> None:
    path_pat = re.compile(r"([A-Za-z]:\\Users\\[A-Za-z0-9_-]+|/Users/[A-Za-z0-9_-]+/|/home/[A-Za-z0-9_-]+/)")
    checked = 0
    for ext in ("*.py", "*.cpp", "*.md", "*.json"):
        for fp in ROOT.rglob(ext):
            if "raw" in fp.parts or ".pytest_cache" in fp.parts or "__pycache__" in fp.parts:
                continue
            txt = fp.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {fp}"
            assert "\u2013" not in txt, f"En dash found in {fp}"
            assert chr(64) not in txt, f"At-symbol found in {fp}"
            assert not path_pat.search(txt), f"Hardcoded local path found in {fp}"
            checked += 1
    assert checked >= 10
