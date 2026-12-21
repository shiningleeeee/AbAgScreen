"""TDD tests for additive, zero-GPU Stage-2 approximate non-CDR antibody pLDDT (NAC) diagnostics.

Verifies:
  1. `compute_ab_nac_plddt` scale auto-detection ([0,1] vs [0,100]), strict per-chain CDR/FR
     checks (a truncated unannotated VL or VH chain is never silently folded into framework),
     and rejection of zero/unpopulated/invalid B-factors.
  2. Boltz-2 `parse_boltz_outputs` multi-sample median extraction from `.cif` B-factors and
     optional `plddt_*.npz` sidecars, plus opt-in `b2_rank_iptm_nac` and `b2_rank_iptm_pae_nac`
     without altering default `--sort_by auto` (`ab_ag_iptm_best`).
  3. Chai-1 `_cif_ab_nac_plddt` framework-only extraction and offline CIF backfill (`backfill_chai1_row_nac`,
     `backfill_chai1_csv_nac`, `--backfill_nac_only`) across standard and OOM-split `s0/`/`s1/` layouts.
  4. `fuse_dual_model_scores` corrupt-text / out-of-range NAC sanitization, opt-in
     `dual_panel_rank_nac_50_50`, and legacy CSV compatibility.
  5. `scripts/run_pipeline.sh` clean separation of Boltz-2 parse vs dual-model fusion sort args.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen.features import annotate_cdr_approx, compute_ab_nac_plddt
from abagscreen.predict_v3 import fuse_dual_model_scores, parse_boltz_outputs
from abagscreen.run_chai1 import (
    _cif_ab_nac_plddt,
    backfill_chai1_csv_nac,
    backfill_chai1_row_nac,
)

VH_CANON = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKG"
    "RFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
)
VL_CANON = (
    "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSG"
    "SGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
)
VL_SHORT_TRUNC = "DIQMTQSPSSLSASVGDRVTITCRASQSIS"  # 30 aa (<75 -> unannotated by annotate_cdr_approx)
AG_SHORT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL"

AA1_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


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


def _write_ab_ag_cif(
    cif_path: Path,
    vh_seq: str,
    vl_seq: str,
    ag_seq: str,
    fw_b: float,
    cdr_b: float,
    ag_b: float = 55.0,
) -> tuple[float, float]:
    """Write a minimal polymer mmCIF with known framework vs CDR B-factors; return expected (nac, ab_all) on [0,1]."""
    st = gemmi.Structure()
    m = gemmi.Model("1")
    h_cdr = annotate_cdr_approx(vh_seq, True).sum(axis=1) > 0
    l_cdr = annotate_cdr_approx(vl_seq, False).sum(axis=1) > 0
    all_ab_b: list[float] = []
    fw_ab_b: list[float] = []

    def _add_chain(cid: str, seq: str, cdr_flags: np.ndarray | None, x_off: float) -> None:
        ch = gemmi.Chain(cid)
        for idx, aa in enumerate(seq):
            r = gemmi.Residue()
            r.name = AA1_TO_3.get(aa, "ALA")
            r.seqid = gemmi.SeqId(str(idx + 1))
            r.entity_type = gemmi.EntityType.Polymer
            a = gemmi.Atom()
            a.name = "CA"
            a.element = gemmi.Element("C")
            a.pos = gemmi.Position(x_off + 0.1 * idx, 0.0, 0.0)
            if cdr_flags is None:
                bval = ag_b
            else:
                bval = cdr_b if bool(cdr_flags[idx]) else fw_b
                all_ab_b.append(bval)
                if not bool(cdr_flags[idx]):
                    fw_ab_b.append(bval)
            a.b_iso = float(bval)
            r.add_atom(a)
            ch.add_residue(r)
        m.add_chain(ch)

    _add_chain("A", vh_seq, h_cdr, 0.0)
    _add_chain("B", vl_seq, l_cdr, 50.0)
    _add_chain("C", ag_seq, None, 2.0)  # close to chain A so contacts exist
    st.add_model(m)
    st.setup_entities()
    st.assign_subchains()
    st.make_mmcif_document().write_file(str(cif_path))
    scale = 100.0 if max(fw_b, cdr_b) > 1.0 + 1e-6 else 1.0
    both_have_cdr = bool(h_cdr.any()) and bool((~h_cdr).any()) and bool(l_cdr.any()) and bool((~l_cdr).any())
    exp_nac = float(np.mean(fw_ab_b) / scale) if (both_have_cdr and fw_ab_b) else float("nan")
    exp_all = float(np.mean(all_ab_b) / scale) if all_ab_b else float("nan")
    return exp_nac, exp_all


class TestStage2NacDiagnostics(unittest.TestCase):
    def test_compute_ab_nac_plddt_scales_per_chain_and_guards(self):
        mask = np.array([False, False, True, True, False], dtype=bool)
        # 0..100 scale
        nac100, all100 = compute_ab_nac_plddt([95.0, 95.0, 40.0, 50.0, 95.0], mask)
        self.assertAlmostEqual(nac100, 0.95, places=6)
        self.assertAlmostEqual(all100, (95.0 * 3 + 90.0) / 500.0, places=6)
        # 0..1 scale gives identical result
        nac1, all1 = compute_ab_nac_plddt([0.95, 0.95, 0.40, 0.50, 0.95], mask)
        self.assertAlmostEqual(nac1, nac100, places=6)
        self.assertAlmostEqual(all1, all100, places=6)
        # Reject zero placeholder B-factors, negatives, NaNs, >100 crystallographic B-factors, mismatches
        for bad in (
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 90.0, 90.0, 90.0, 90.0],
            [90.0, float("nan"), 90.0, 90.0, 90.0],
            [120.0, 90.0, 90.0, 90.0, 90.0],
            [90.0, 90.0],
        ):
            n_v, a_v = compute_ab_nac_plddt(bad, mask)
            self.assertTrue(math.isnan(n_v) and math.isnan(a_v), f"Expected nan for {bad}")
        # Unannotated all-False CDR mask -> ab_nac is nan, ab_plddt still finite
        n_short, a_short = compute_ab_nac_plddt([90.0, 80.0], [False, False])
        self.assertTrue(math.isnan(n_short))
        self.assertAlmostEqual(a_short, 0.85, places=6)

        # P0 #2 regression: VH has CDRs, but VL is unannotated (all-False). Per-chain check MUST reject NAC!
        vh_m = [False, True, False]
        vl_m = [False, False]  # single truncated unannotated chain
        n_part, a_part = compute_ab_nac_plddt([90.0, 60.0, 90.0, 80.0, 80.0], vh_m + vl_m, chain_lengths=(3, 2))
        self.assertTrue(math.isnan(n_part))
        self.assertAlmostEqual(a_part, 0.80, places=6)
        # When BOTH chains have CDR + FR, per-chain check succeeds
        vl_ok = [False, True]
        n_ok, a_ok = compute_ab_nac_plddt([90.0, 60.0, 90.0, 80.0, 50.0], vh_m + vl_ok, chain_lengths=(3, 2))
        self.assertAlmostEqual(n_ok, (90.0 + 90.0 + 80.0) / 300.0, places=6)
        self.assertAlmostEqual(a_ok, (90.0 + 60.0 + 90.0 + 80.0 + 50.0) / 500.0, places=6)

    def test_boltz2_parse_nac_median_sidecar_short_vl_and_optin_ranks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            n_tot = len(VH_CANON) + len(VL_CANON) + len(AG_SHORT)

            specs = [
                ("ab_high_iptm", VL_CANON, [0.82, 0.80, 0.78], 2.5, [(82.0, 50.0), (84.0, 45.0), (91.0, 40.0)], None),
                ("ab_high_nac", VL_CANON, [0.67, 0.65, 0.63], 5.5, [(96.0, 60.0), (97.0, 55.0), (98.0, 50.0)], None),
                ("ab_npz_sidecar", VL_CANON, [0.72, 0.70, 0.68], 4.0, [(70.0, 50.0), (70.0, 50.0), (70.0, 50.0)], [0.91, 0.93, 0.95]),
                # Truncated VL (<75 aa) with intact VH -> ab_nac_plddt_median MUST be NaN, ab_plddt_median finite!
                ("ab_short_vl", VL_SHORT_TRUNC, [0.55, 0.54, 0.53], 6.0, [(92.0, 50.0), (92.0, 50.0), (92.0, 50.0)], None),
            ]
            h_cdr = annotate_cdr_approx(VH_CANON, True).sum(axis=1) > 0
            l_cdr = annotate_cdr_approx(VL_CANON, False).sum(axis=1) > 0
            ab_cdr = np.concatenate([h_cdr, l_cdr])

            for ab, vl_seq, iptms, pae_v, b_list, npz_fw_vals in specs:
                jdir = pred_root / f"P1__{ab}"
                jdir.mkdir(parents=True)
                cur_tot = len(VH_CANON) + len(vl_seq) + len(AG_SHORT)
                for midx, (ip_v, (fw_b, cdr_b)) in enumerate(zip(iptms, b_list)):
                    _write_ab_ag_cif(jdir / f"P1__{ab}_model_{midx}.cif", VH_CANON, vl_seq, AG_SHORT, fw_b, cdr_b)
                    conf = {
                        "iptm": ip_v,
                        "pair_chains_iptm": {
                            "0": {"0": 0.92, "1": 0.88, "2": ip_v},
                            "1": {"0": 0.88, "1": 0.91, "2": ip_v * 0.85},
                            "2": {"0": ip_v, "1": ip_v * 0.85, "2": 0.90},
                        },
                        "complex_ipde": 1.2,
                        "complex_iplddt": 0.85,
                    }
                    (jdir / f"confidence_P1__{ab}_model_{midx}.json").write_text(json.dumps(conf), encoding="utf-8")
                    pae_mat = np.full((cur_tot, cur_tot), pae_v, dtype=np.float32)
                    np.fill_diagonal(pae_mat, 0.5)
                    np.savez(jdir / f"pae_P1__{ab}_model_{midx}.npz", pae=pae_mat)
                    if npz_fw_vals is not None:
                        p_arr = np.full(n_tot, 0.50, dtype=np.float32)
                        p_arr[: len(ab_cdr)] = np.where(ab_cdr, 0.40, npz_fw_vals[midx])
                        np.savez(jdir / f"plddt_P1__{ab}_model_{midx}.npz", plddt=p_arr)

            # Default sort MUST remain ab_ag_iptm_best (non-breaking!)
            df_auto = parse_boltz_outputs(root / "boltz_out", root / "auto.csv")
            self.assertEqual(df_auto["ab_key"].tolist(), ["ab_high_iptm", "ab_npz_sidecar", "ab_high_nac", "ab_short_vl"])

            by_ab = df_auto.set_index("ab_key")
            self.assertAlmostEqual(by_ab.loc["ab_high_iptm", "ab_nac_plddt_median"], 0.84, places=4)
            self.assertAlmostEqual(by_ab.loc["ab_high_nac", "ab_nac_plddt_median"], 0.97, places=4)
            self.assertAlmostEqual(by_ab.loc["ab_npz_sidecar", "ab_nac_plddt_median"], 0.93, places=4)
            self.assertLess(by_ab.loc["ab_high_nac", "ab_plddt_median"], by_ab.loc["ab_high_nac", "ab_nac_plddt_median"])
            # Short VL rejected for NAC (NaN), whole-Ab pLDDT still finite
            self.assertTrue(pd.isna(by_ab.loc["ab_short_vl", "ab_nac_plddt_median"]))
            self.assertTrue(pd.notna(by_ab.loc["ab_short_vl", "ab_plddt_median"]))
            self.assertTrue(pd.isna(by_ab.loc["ab_short_vl", "b2_rank_iptm_pae_nac"]))

            # Within-panel ranks computed strictly over the 3 valid NAC rows
            self.assertAlmostEqual(by_ab.loc["ab_high_iptm", "b2_rank_iptm_nac"], 0.5, places=5)
            self.assertAlmostEqual(by_ab.loc["ab_high_iptm", "b2_rank_iptm_pae_nac"], 11.0 / 18.0, places=5)
            self.assertAlmostEqual(by_ab.loc["ab_npz_sidecar", "b2_rank_iptm_pae_nac"], 0.5, places=5)
            self.assertAlmostEqual(by_ab.loc["ab_high_nac", "b2_rank_iptm_pae_nac"], 7.0 / 18.0, places=5)

            # Opt-in --sort_by b2_rank_iptm_pae_nac and ab_nac_plddt_median work cleanly
            df_nac = parse_boltz_outputs(root / "boltz_out", root / "nac.csv", sort_by="ab_nac_plddt_median")
            self.assertEqual(df_nac["ab_key"].tolist()[:3], ["ab_high_nac", "ab_npz_sidecar", "ab_high_iptm"])
            df_tri = parse_boltz_outputs(root / "boltz_out", root / "tri.csv", sort_by="b2_rank_iptm_pae_nac")
            self.assertEqual(df_tri["ab_key"].tolist()[:3], ["ab_high_iptm", "ab_npz_sidecar", "ab_high_nac"])

    def test_chai1_cif_ab_nac_plddt_and_offline_backfill(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cif_ok = root / "pred_ok.cif"
            exp_nac, exp_all = _write_ab_ag_cif(cif_ok, VH_CANON, VL_CANON, AG_SHORT, fw_b=94.2, cdr_b=61.0, ag_b=20.0)
            got_nac, got_all = _cif_ab_nac_plddt(cif_ok)
            self.assertAlmostEqual(got_nac, exp_nac, places=5)
            self.assertAlmostEqual(got_all, exp_all, places=5)

            # Single truncated VL chain MUST return ab_nac = nan (P0 #2)
            cif_short_vl = root / "pred_short_vl.cif"
            _write_ab_ag_cif(cif_short_vl, VH_CANON, VL_SHORT_TRUNC, AG_SHORT, fw_b=94.2, cdr_b=61.0)
            sv_nac, sv_all = _cif_ab_nac_plddt(cif_short_vl)
            self.assertTrue(math.isnan(sv_nac))
            self.assertFalse(math.isnan(sv_all))

            # Zero placeholder B-factors and missing CIF -> (nan, nan)
            cif_zero = root / "pred_zero.cif"
            _write_ab_ag_cif(cif_zero, VH_CANON, VL_CANON, AG_SHORT, fw_b=0.0, cdr_b=0.0, ag_b=0.0)
            z_nac, z_all = _cif_ab_nac_plddt(cif_zero)
            self.assertTrue(math.isnan(z_nac) and math.isnan(z_all))
            m_nac, m_all = _cif_ab_nac_plddt(root / "missing.cif")
            self.assertTrue(math.isnan(m_nac) and math.isnan(m_all))

            # P1 #4: Offline backfill of legacy cached chai1_scores.csv (standard + OOM-split s0/s1 layouts)
            preds_dir = root / "chai1_preds"
            j1 = preds_dir / "P1__ab1"
            j1.mkdir(parents=True)
            _write_ab_ag_cif(j1 / "pred.model_idx_0.cif", VH_CANON, VL_CANON, AG_SHORT, fw_b=90.0, cdr_b=50.0)
            _write_ab_ag_cif(j1 / "pred.model_idx_1.cif", VH_CANON, VL_CANON, AG_SHORT, fw_b=94.0, cdr_b=50.0)
            _write_ab_ag_cif(j1 / "pred.model_idx_2.cif", VH_CANON, VL_CANON, AG_SHORT, fw_b=99.0, cdr_b=50.0)

            j2_s0 = preds_dir / "P1__ab2" / "s0"
            j2_s1 = preds_dir / "P1__ab2" / "s1"
            j2_s0.mkdir(parents=True)
            j2_s1.mkdir(parents=True)
            _write_ab_ag_cif(j2_s0 / "pred.model_idx_0.cif", VH_CANON, VL_CANON, AG_SHORT, fw_b=80.0, cdr_b=50.0)
            _write_ab_ag_cif(j2_s1 / "pred.model_idx_0.cif", VH_CANON, VL_CANON, AG_SHORT, fw_b=86.0, cdr_b=50.0)

            csv_p = root / "chai1_scores.csv"
            pd.DataFrame([
                {"job_id": "P1__ab1", "panel": "P1", "ab_key": "ab1", "c1_iptm_best": 0.61},
                {"job_id": "P1__ab2", "panel": "P1", "ab_key": "ab2", "c1_iptm_best": 0.35},
                {"job_id": "P1__nocif", "panel": "P1", "ab_key": "nocif", "c1_iptm_best": 0.20},
            ]).to_csv(csv_p, index=False)

            # Test CLI --backfill_nac_only (must work purely offline without torch/chai_lab)
            r = subprocess.run(
                [sys.executable, "src/run_chai1.py", "--out_dir", str(preds_dir), "--out_csv", str(csv_p), "--backfill_nac_only"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            bf_df = pd.read_csv(csv_p).set_index("job_id")
            self.assertAlmostEqual(bf_df.loc["P1__ab1", "c1_ab_nac_plddt_median"], 0.94, places=4)
            self.assertAlmostEqual(bf_df.loc["P1__ab2", "c1_ab_nac_plddt_median"], 0.83, places=4)
            self.assertTrue(pd.isna(bf_df.loc["P1__nocif", "c1_ab_nac_plddt_median"]))

            # Idempotent on second call (0 rows updated)
            _, n_upd2 = backfill_chai1_csv_nac(csv_p, preds_dir)
            self.assertEqual(n_upd2, 0)
            row_already = {"job_id": "P1__ab1", "c1_ab_nac_plddt_median": 0.94, "c1_ab_plddt_median": 0.85}
            self.assertFalse(backfill_chai1_row_nac(row_already, j1))

    def test_fuse_dual_model_scores_sanitizes_bad_nac_and_preserves_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b2_csv = root / "b2.csv"
            c1_csv = root / "c1.csv"
            # P0 #1 regression: corrupt text "bad", out-of-range 1.5, negative -0.1, inf MUST NOT crash default fusion!
            pd.DataFrame([
                {"panel": "P1", "ab_key": "a1", "ab_ag_iptm_best": 0.80, "ab_ag_iptm_mean": 0.70, "min_sym_pae_best": 2.0, "ab_nac_plddt_median": "0.88"},
                {"panel": "P1", "ab_key": "a2", "ab_ag_iptm_best": 0.50, "ab_ag_iptm_mean": 0.45, "min_sym_pae_best": 6.0, "ab_nac_plddt_median": "0.96"},
                {"panel": "P1", "ab_key": "a_bad_txt", "ab_ag_iptm_best": 0.40, "ab_ag_iptm_mean": 0.35, "min_sym_pae_best": 8.0, "ab_nac_plddt_median": "bad"},
                {"panel": "P1", "ab_key": "a_bad_rng", "ab_ag_iptm_best": 0.30, "ab_ag_iptm_mean": 0.25, "min_sym_pae_best": 10.0, "ab_nac_plddt_median": "1.5"},
            ]).to_csv(b2_csv, index=False)
            pd.DataFrame([
                {"panel": "P1", "ab_key": "a1", "c1_iptm_best": 0.60, "c1_iptm_mean": 0.50, "c1_min_pae_best": 3.0, "c1_ab_nac_plddt_median": "0.85"},
                {"panel": "P1", "ab_key": "a2", "c1_iptm_best": 0.30, "c1_iptm_mean": 0.25, "c1_min_pae_best": 9.0, "c1_ab_nac_plddt_median": "0.95"},
                {"panel": "P1", "ab_key": "a_bad_txt", "c1_iptm_best": 0.25, "c1_iptm_mean": 0.20, "c1_min_pae_best": 11.0, "c1_ab_nac_plddt_median": "0.90"},
                {"panel": "P1", "ab_key": "a_bad_rng", "c1_iptm_best": 0.20, "c1_iptm_mean": 0.15, "c1_min_pae_best": 12.0, "c1_ab_nac_plddt_median": "-0.1"},
            ]).to_csv(c1_csv, index=False)

            fused = fuse_dual_model_scores(b2_csv, c1_csv, root / "fused.csv")
            # Default sort MUST still be dual_panel_rank_50_50 -> a1 first, no crash on corrupt rows!
            self.assertEqual(fused["ab_key"].tolist(), ["a1", "a2", "a_bad_txt", "a_bad_rng"])
            self.assertIn("dual_panel_rank_nac_50_50", fused.columns)
            by_k = fused.set_index("ab_key")
            self.assertGreater(by_k.loc["a2", "dual_panel_rank_nac_50_50"], by_k.loc["a1", "dual_panel_rank_nac_50_50"])
            self.assertTrue(pd.isna(by_k.loc["a_bad_txt", "ab_nac_plddt_median"]))
            self.assertTrue(pd.isna(by_k.loc["a_bad_txt", "dual_panel_rank_nac_50_50"]))
            self.assertTrue(pd.isna(by_k.loc["a_bad_rng", "ab_nac_plddt_median"]))
            self.assertTrue(pd.isna(by_k.loc["a_bad_rng", "c1_ab_nac_plddt_median"]))
            self.assertTrue(pd.isna(by_k.loc["a_bad_rng", "dual_panel_rank_nac_50_50"]))

            # Legacy CSVs without NAC columns continue working with zero breakage
            b2_leg = root / "b2_leg.csv"
            c1_leg = root / "c1_leg.csv"
            pd.DataFrame([{"panel": "P1", "ab_key": "a1", "ab_ag_iptm_best": 0.80}]).to_csv(b2_leg, index=False)
            pd.DataFrame([{"panel": "P1", "ab_key": "a1", "c1_iptm_best": 0.60}]).to_csv(c1_leg, index=False)
            fused_leg = fuse_dual_model_scores(b2_leg, c1_leg, root / "fused_leg.csv")
            self.assertEqual(len(fused_leg), 1)
            self.assertNotIn("dual_panel_rank_nac_50_50", fused_leg.columns)

    def test_run_pipeline_sh_separates_boltz_and_dual_sort_args(self):
        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        env = dict(os.environ)
        env["CHAI1_PY"] = sys.executable
        with tempfile.TemporaryDirectory() as td:
            # 1) --with_chai1 --sort_by dual_panel_rank_nac_50_50:
            #    MUST NOT pass --sort_by dual_panel_rank_nac_50_50 to Boltz-2 parse, MUST pass it to fusion!
            r1 = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv", "--targets", "EBV_gB",
                    "--out_dir", f"{td}/d1", "--single_sequence_msa",
                    "--with_chai1", "--sort_by", "dual_panel_rank_nac_50_50", "--dry_run",
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            parse_lines = [ln for ln in r1.stdout.splitlines() if "--parse_boltz_dir" in ln]
            fuse_lines = [ln for ln in r1.stdout.splitlines() if "--fuse_boltz_csv" in ln]
            self.assertEqual(len(parse_lines), 1)
            self.assertEqual(len(fuse_lines), 1)
            self.assertNotIn("--sort_by dual_panel_rank_nac_50_50", parse_lines[0])
            self.assertIn("--sort_by dual_panel_rank_nac_50_50", fuse_lines[0])

            # 2) Explicit two-stage sort: --sort_by b2_rank_iptm_pae_nac --fuse_sort_by dual_panel_rank_nac_50_50
            r2 = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv", "--targets", "EBV_gB",
                    "--out_dir", f"{td}/d2", "--single_sequence_msa",
                    "--with_chai1", "--sort_by", "b2_rank_iptm_pae_nac",
                    "--fuse_sort_by", "dual_panel_rank_nac_50_50", "--dry_run",
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            p2 = [ln for ln in r2.stdout.splitlines() if "--parse_boltz_dir" in ln][0]
            f2 = [ln for ln in r2.stdout.splitlines() if "--fuse_boltz_csv" in ln][0]
            self.assertIn("--sort_by b2_rank_iptm_pae_nac", p2)
            self.assertIn("--sort_by dual_panel_rank_nac_50_50", f2)

            # 3) Dual-only --sort_by WITHOUT --with_chai1 MUST fail fast in preflight!
            r3 = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv", "--targets", "EBV_gB",
                    "--out_dir", f"{td}/d3", "--single_sequence_msa",
                    "--sort_by", "dual_panel_rank_nac_50_50", "--dry_run",
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("requires --with_chai1", r3.stderr)


if __name__ == "__main__":
    unittest.main()
