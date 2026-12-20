"""Regression tests for v0.2.2 additive Stage-1 diagnostics, IDR window scanning, and clonotype deduplication."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen import __version__ as PKG_VERSION
from abagscreen.features import (
    compute_cdr_physchem,
    compute_charge_complementarity,
    deduplicate_clonotypes,
    extract_cdr3_seq,
)
from abagscreen.predict_v3 import (
    build_idr_windows,
    resolve_stage1_rank_col,
    select_background_antigens,
    validate_antibody_dataframe,
)
from abagscreen.run_chai1 import CHAI1_RUNNER_VERSION


def _find_usable_bash() -> str | None:
    cands = []
    git_bin = shutil.which("git")
    if git_bin:
        cands.append(str(Path(git_bin).resolve().parent.parent / "bin" / "bash.exe"))
    w = shutil.which("bash")
    if w:
        cands.append(w)
    for cand in cands:
        try:
            chk = subprocess.run([cand, "--version"], capture_output=True, text=True)
            if chk.returncode == 0:
                return cand
        except OSError:
            continue
    return None


VH_BASE = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
# Single-aa somatic variant of VH_BASE (1 mutation inside CDR-H3 -> >90% H3 identity)
VH_SIBLING = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFGMDIWGQGTTVTVSS"
# Same germline framework as VH_BASE, completely different CDR-H3 -> MUST NOT merge!
VH_DIFF_H3 = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDLSPQNTALDFWGQGTTVTVSS"
# Long aromatic H3 (22 aa, high W/Y/F) -> triggers LONG_AROM_H3 flag
VH_LONG_AROM = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKYYWYFGYWYFGYWYFGYWYFMDVWGQGTTVTVSS"
# Acidic H3 (4x Asp) -> strong charge complementarity against Arg-rich IDR
VH_ACIDIC = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDDGDDGSDMDVWGQGTTVTVSS"
VL_BASE = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"


class TestV022Stage1AndClonotypes(unittest.TestCase):
    def test_version_alignment(self):
        self.assertEqual(PKG_VERSION, "0.2.4")
        self.assertEqual(CHAI1_RUNNER_VERSION, PKG_VERSION)

    def test_cdr_physchem_and_charge_complementarity(self):
        p_ok = compute_cdr_physchem(VH_BASE, VL_BASE)
        self.assertEqual(p_ok["polyreactivity_flags"], "OK")
        self.assertGreaterEqual(p_ok["cdrh3_len"], 10)

        p_arom = compute_cdr_physchem(VH_LONG_AROM, VL_BASE)
        self.assertIn("LONG_AROM_H3", p_arom["polyreactivity_flags"])
        self.assertGreaterEqual(p_arom["cdrh3_len"], 20)
        self.assertGreaterEqual(p_arom["cdrh3_arom_frac"], 0.25)

        p_acid = compute_cdr_physchem(VH_ACIDIC, VL_BASE)
        self.assertLess(p_acid["cdrh3_net_charge"], -2.0)
        # Positive complementarity against Arg/Gly-rich disordered region
        rgg_idr = "GRGRGRGRGRGGGRPGAPGGSGSGPRHRDGVRRPQKRPSCIGCKGTHGGT"
        q_comp = compute_charge_complementarity(p_acid["cdrh3_net_charge"], rgg_idr)
        self.assertGreater(q_comp, 0.5)

    def test_clonotype_deduplication_preserves_distinct_h3_and_picks_top_abundance(self):
        raw = pd.DataFrame([
            {"name": "clone_low", "vh": VH_BASE, "vl": VL_BASE, "clone_count": 3},
            {"name": "clone_high", "vh": VH_SIBLING, "vl": VL_BASE, "clone_count": 25},
            {"name": "same_germ_diff_h3", "vh": VH_DIFF_H3, "vl": VL_BASE, "clone_count": 10},
            {"name": "long_arom", "vh": VH_LONG_AROM, "vl": VL_BASE, "clone_count": 5},
        ])
        vdf = validate_antibody_dataframe(raw, source="unit_test")
        # Confirm sibling H3 length matches base H3 length
        self.assertEqual(len(extract_cdr3_seq(VH_BASE, True)), len(extract_cdr3_seq(VH_SIBLING, True)))

        reps, cmap = deduplicate_clonotypes(vdf, cdrh3_identity=0.80, vh_identity=0.80)
        self.assertEqual(len(reps), 3, "Only true H3 somatic siblings should merge")
        self.assertEqual(len(cmap), 4, "Full clonotype map must retain all input rows")
        self.assertNotIn("vh", cmap.columns)
        self.assertNotIn("vl", cmap.columns)
        # Highest abundance clone (`clone_high`) must represent the merged cluster
        self.assertIn("clone_high", set(reps["name"]))
        self.assertNotIn("clone_low", set(reps["name"]))
        self.assertIn("same_germ_diff_h3", set(reps["name"]))
        sz = dict(zip(reps["name"], reps["clonotype_size"]))
        self.assertEqual(sz["clone_high"], 2)
        self.assertEqual(sz["same_germ_diff_h3"], 1)
        self.assertEqual(sz["long_arom"], 1)

        with self.assertRaises(ValueError):
            deduplicate_clonotypes(vdf, cdrh3_identity=1.5)
        with self.assertRaises(ValueError):
            deduplicate_clonotypes(vdf, count_col="nonexistent_col")

    def test_select_background_antigens_excludes_queried_family_and_sequence(self):
        ref_d = json.loads((ROOT / "data/processed/reference_viral_antigens.json").read_text(encoding="utf-8"))
        gfp = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"

        # CHIKV query -> background must contain GFP + strictly non-CHIKV EBV targets
        bg_chik = select_background_antigens(["CHIKV_E3_E2_E1"], {"CHIKV_E3_E2_E1": ref_d["CHIKV_E3_E2_E1"]}, ref_d, gfp_seq=gfp)
        self.assertIn("BG_GFP_1EMA", bg_chik)
        self.assertGreaterEqual(len(bg_chik), 5)
        self.assertTrue(all(not k.startswith("CHIKV") for k in bg_chik))

        # EBNA1 1-120 query -> must exclude ALL EBNA1 constructs (DBD, noGAr, 380_641)
        bg_ebna = select_background_antigens(["EBV_EBNA1_1_120"], {"EBV_EBNA1_1_120": ref_d["EBV_EBNA1_1_120"]}, ref_d, gfp_seq=gfp)
        self.assertIn("BG_GFP_1EMA", bg_ebna)
        self.assertIn("CHIKV_E3_E2_E1", bg_ebna)
        self.assertTrue(all("EBNA1" not in k for k in bg_ebna))

        # Custom antigen pasting EBV_gp42 sequence -> automatically excluded by sequence overlap
        bg_custom = select_background_antigens(["custom_ag"], {"custom_ag": ref_d["EBV_gp42"]}, ref_d, gfp_seq=gfp)
        self.assertNotIn("EBV_gp42", bg_custom)
        self.assertNotIn("EBV_gH_gL_gp42", bg_custom)

    def test_build_idr_windows_and_rank_col_resolution(self):
        seq120 = "A" * 120
        wins = build_idr_windows(seq120, win_size=60, stride=20)
        self.assertEqual([w[0] for w in wins], ["c0_1_60", "c0_21_80", "c0_41_100", "c0_61_120"])
        self.assertTrue(all(len(w[1]) == 60 for w in wins))

        wins_short = build_idr_windows("M" * 42, win_size=60, stride=20)
        self.assertEqual(wins_short, [("c0_1_42", "M" * 42)])

        wins_multi = build_idr_windows("A" * 50 + "|" + "G" * 80, win_size=60, stride=20)
        self.assertEqual([w[0] for w in wins_multi], ["c0_1_50", "c1_1_60", "c1_21_80"])

        with self.assertRaises(ValueError):
            build_idr_windows(seq120, win_size=5, stride=20)

        cols = ["name", "hybrid_T1", "bg_rel_margin_T1", "idr_win_dual_bg_margin_T1"]
        self.assertEqual(resolve_stage1_rank_col("hybrid", "T1", cols), "hybrid_T1")
        self.assertEqual(resolve_stage1_rank_col("bg_rel_margin", "T1", cols), "bg_rel_margin_T1")
        self.assertEqual(resolve_stage1_rank_col("idr_win_dual_bg_margin", "T1", cols), "idr_win_dual_bg_margin_T1")
        with self.assertRaises(ValueError):
            resolve_stage1_rank_col("rel_margin", "T1", cols)

    def test_cli_skip_stage1_with_dedup_clonotypes_emits_only_reps_and_map(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.csv"
            bdir = root / "boltz_yamls"
            pd.DataFrame([
                {"name": "ab_a1", "vh": VH_BASE, "vl": VL_BASE, "clone_count": 2},
                {"name": "ab_a2", "vh": VH_SIBLING, "vl": VL_BASE, "clone_count": 15},
                {"name": "ab_b1", "vh": VH_DIFF_H3, "vl": VL_BASE, "clone_count": 4},
                {"name": "ab_c1", "vh": VH_LONG_AROM, "vl": VL_BASE, "clone_count": 1},
            ]).to_csv(inp, index=False)
            res = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--targets", "EBV_gB",
                    "--skip_stage1", "--dedup_clonotypes", "--clonotype_h3_id", "0.80",
                    "--emit_boltz_dir", str(bdir),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            yamls = sorted(p.name for p in bdir.glob("*.yaml"))
            self.assertEqual(len(yamls), 3)
            self.assertIn("EBV_gB__ab_a2.yaml", yamls)
            self.assertNotIn("EBV_gB__ab_a1.yaml", yamls)

            clono_csv = root / "clonotypes.csv"
            self.assertTrue(clono_csv.exists(), "Expected clonotypes.csv next to stage2_manifest.csv")
            cm = pd.read_csv(clono_csv, dtype=str)
            self.assertEqual(len(cm), 4)
            self.assertNotIn("vh", cm.columns)

            mf = pd.read_csv(root / "stage2_manifest.csv", dtype=str)
            self.assertEqual(len(mf), 3)
            self.assertIn("clonotype_cluster_id", mf.columns)
            self.assertIn("clonotype_size", mf.columns)
            sz_map = dict(zip(mf["ab_key"], mf["clonotype_size"]))
            self.assertEqual(sz_map["ab_a2"], "2")

    def test_run_pipeline_sh_forwards_v022_flags_and_preserves_defaults(self):
        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            r_def = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB",
                    "--out_dir", f"{td}/r_def", "--single_sequence_msa", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            self.assertNotIn("--dedup_clonotypes", r_def.stdout)
            self.assertNotIn("--idr_window_scan", r_def.stdout)

            r_v022 = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_EBNA1_1_120",
                    "--out_dir", f"{td}/r_v022",
                    "--dedup_clonotypes", "--clonotype_h3_id", "0.85",
                    "--idr_window_scan", "--idr_win_size", "60", "--idr_win_stride", "20",
                    "--rank_by", "idr_win_dual_bg_margin", "--single_sequence_msa", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_v022.returncode, 0, r_v022.stderr)
            self.assertIn("--dedup_clonotypes", r_v022.stdout)
            self.assertIn("--idr_window_scan", r_v022.stdout)
            self.assertIn("--rank_by idr_win_dual_bg_margin", r_v022.stdout)


if __name__ == "__main__":
    unittest.main()
