"""Regression tests for v0.2.3 Pareto-validated upgrades:
  - AdaptiveDualProtoProbe / SafeLSEProto / SoftStandardScaler + pickle roundtrip via predict_v3
  - Opt-in conservative VL FR4 1-bp frameshift repair (--repair_fr4)
  - Stage-2 additive b2_rank_mean_pae and dual_raw_mean_50_50 consensus columns
"""
from __future__ import annotations

import json
import pickle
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

from abagscreen.features import apply_optional_fr4_repair, repair_vl_fr4_frameshift
from abagscreen.fewshot_probes import (
    CDR_SLICE_V3,
    EXPECTED_V3_DIM,
    AdaptiveDualProtoProbe,
    SafeLSEProto,
    SoftStandardScaler,
)
from abagscreen.predict_v3 import (
    fuse_dual_model_scores,
    load_custom_probe_pkl,
    parse_boltz_outputs,
    score_custom_probe,
)


VL_IGK_INTACT = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
VL_IGK_FRAMESHIFT = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVRSK"
VL_IGL_INTACT = "QSVLTQPPSASGTPGQRVTISCSGSSSNIGSNTVNWYQQLPGTAPKLLIYSNNQRPSGVPDRFSGSKSGTSASLAISGLQSEDEADYYCAAWDDSLNGPVFGGGTKLTVL"
VL_IGL_FRAMESHIFT = "QSVLTQPPSASGTPGQRVTISCSGSSSNIGSNTVNWYQQLPGTAPKLLIYSNNQRPSGVPDRFSGSKSGTSASLAISGLQSEDEADYYCAAWDDSLNGPVFGGGTKLQPK"
VL_BROKEN = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLT"
VH_VALID = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"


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


class TestV023ParetoUpgrades(unittest.TestCase):
    def test_soft_standard_scaler_prevents_near_constant_explosion(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0.0, 1.0, size=(30, 50)).astype(np.float32)
        X[:, 0] = 1.0 + rng.normal(0.0, 1e-4, size=30)  # near-constant noise dim
        Xs = SoftStandardScaler(tau=0.25).fit_transform(X)
        # Under StandardScaler col 0 would have std=1.0; under SoftStandardScaler it stays tiny
        self.assertLess(float(Xs[:, 0].std()), 0.01)
        self.assertGreater(float(Xs[:, 1].std()), 0.7)

    def test_safe_lse_proto_handles_single_positive_and_multi_epitope(self):
        rng = np.random.default_rng(7)
        # Edge case: n_pos == 1 (e.g., LOO on 2v2 panel) must stay finite and in (0, 1)
        X_tiny = rng.normal(0.0, 1.0, size=(3, 64)).astype(np.float32)
        y_tiny = np.array([1, 0, 0])
        for nw in (0.0, 0.7):
            p = SafeLSEProto(temp=0.10, neg_weight=nw).fit(X_tiny, y_tiny)
            probs = p.predict_proba(X_tiny)[:, 1]
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))

        # Disjoint two-cluster multi-epitope separation (positives sit at +e0 and -e0, negatives near 0)
        d = 64
        c1 = np.zeros(d, np.float32)
        c1[0] = 5.0
        c2 = np.zeros(d, np.float32)
        c2[1] = 5.0
        X_pos = np.vstack([c1 + rng.normal(0, 0.2, (8, d)), c2 + rng.normal(0, 0.2, (8, d))]).astype(np.float32)
        X_neg = rng.normal(0, 0.5, (16, d)).astype(np.float32)
        X_tr = np.vstack([X_pos, X_neg])
        y_tr = np.array([1] * 16 + [0] * 16)
        proto = SafeLSEProto(temp=0.10, neg_weight=0.7).fit(X_tr, y_tr)
        p_pos = proto.predict_proba(np.vstack([c1[None], c2[None]]))[:, 1]
        p_neg = proto.predict_proba(np.zeros((2, d), np.float32))[:, 1]
        self.assertGreater(float(p_pos.min()), float(p_neg.max()))

    def test_adaptive_dual_proto_probe_fit_scaling_and_pkl_roundtrip(self):
        self.assertEqual(len(CDR_SLICE_V3), 4608)
        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(40, EXPECTED_V3_DIM)).astype(np.float32)
        y = np.array([1] * 16 + [0] * 24)
        # Inject CDR-localized signal on positives
        X[:16, CDR_SLICE_V3[:128]] += 0.8

        probe = AdaptiveDualProtoProbe(k0=20.0, C=0.005, tau=0.25).fit(X, y)
        self.assertAlmostEqual(probe.w_disc_, 16.0 / 36.0, places=6)
        self.assertAlmostEqual(sum(probe.weights_), 1.0, places=6)

        probs = probe.predict_proba(X)[:, 1]
        self.assertEqual(probs.shape, (40,))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertGreater(float(probs[:16].mean()), float(probs[16:].mean()) + 0.3)

        # Roundtrip via predict_v3 load_custom_probe_pkl + score_custom_probe (must use input_norm="none")
        with tempfile.TemporaryDirectory() as td:
            pkl_path = Path(td) / "EBV_gH_gL_gp42_adaptive_dual_proto.pkl"
            bundle = {
                "format_version": 2,
                "model_type": "adaptive_dual_proto",
                "input_norm": "none",
                "feature_spec": "paired_igbert_esm2_v3",
                "d_ab": EXPECTED_V3_DIM,
                "target": "EBV_gH_gL_gp42",
                "model": probe,
            }
            with open(pkl_path, "wb") as fh:
                pickle.dump(bundle, fh)
            loaded = load_custom_probe_pkl(pkl_path)
            scored = score_custom_probe(loaded, X)
            np.testing.assert_allclose(scored, probs, rtol=1e-6, atol=1e-6)

        # Dimension mismatch must raise
        with self.assertRaises(ValueError):
            probe.predict_proba(np.zeros((2, 100), np.float32))

    def test_repair_vl_fr4_frameshift_noop_on_intact_and_repairs_jc_only(self):
        # Intact sequences are strictly untouched
        s_k, st_k = repair_vl_fr4_frameshift(VL_IGK_INTACT, locus="IGK")
        self.assertEqual(st_k, "OK")
        self.assertEqual(s_k, VL_IGK_INTACT)

        s_l, st_l = repair_vl_fr4_frameshift(VL_IGL_INTACT, locus="IGL")
        self.assertEqual(st_l, "OK")
        self.assertEqual(s_l, VL_IGL_INTACT)

        # 1-bp J-C frameshifts repaired to canonical germline termini
        r_k, st_rk = repair_vl_fr4_frameshift(VL_IGK_FRAMESHIFT, locus="IGK", j_call="IGKJ1*01")
        self.assertEqual(st_rk, "REPAIRED_JC")
        self.assertTrue(r_k.endswith("EIK"))
        self.assertEqual(r_k, VL_IGK_INTACT)

        r_k3, st_rk3 = repair_vl_fr4_frameshift(VL_IGK_FRAMESHIFT, locus="IGK", j_call="IGKJ3*01")
        self.assertEqual(st_rk3, "REPAIRED_JC")
        self.assertTrue(r_k3.endswith("DIK"))

        r_l, st_rl = repair_vl_fr4_frameshift(VL_IGL_FRAMESHIFT, locus="IGL", j_call="IGLJ2*01")
        self.assertEqual(st_rl, "REPAIRED_JC")
        self.assertTrue(r_l.endswith("TVL"))
        self.assertEqual(r_l, VL_IGL_INTACT)

        # Broken/truncated sequence without J-motif stays untouched
        b_seq, st_b = repair_vl_fr4_frameshift(VL_BROKEN, locus="IGK")
        self.assertEqual(st_b, "UNREPAIRED")
        self.assertEqual(b_seq, VL_BROKEN)

        # DataFrame helper tracks counts cleanly
        df = pd.DataFrame([
            {"name": "ok1", "vh_c": VH_VALID, "vl_c": VL_IGK_INTACT, "l_locus": "IGK"},
            {"name": "rep1", "vh_c": VH_VALID, "vl_c": VL_IGK_FRAMESHIFT, "l_locus": "IGK", "j_call": "IGKJ3*01"},
            {"name": "rep2", "vh_c": VH_VALID, "vl_c": VL_IGL_FRAMESHIFT, "l_locus": "IGL"},
            {"name": "bad1", "vh_c": VH_VALID, "vl_c": VL_BROKEN, "l_locus": "IGK"},
        ])
        out_df, counts = apply_optional_fr4_repair(df)
        self.assertEqual(counts, {"OK": 1, "REPAIRED_JC": 2, "UNREPAIRED": 1})
        self.assertEqual(out_df.loc[0, "vl_c"], VL_IGK_INTACT)
        self.assertTrue(out_df.loc[1, "vl_c"].endswith("DIK"))
        self.assertTrue(out_df.loc[2, "vl_c"].endswith("TVL"))
        self.assertEqual(out_df.loc[3, "vl_c"], VL_BROKEN)

    def test_stage2_b2_rank_mean_pae_and_dual_raw_mean_50_50(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b2_csv = root / "b2.csv"
            c1_csv = root / "c1.csv"
            out_csv = root / "fused.csv"
            pd.DataFrame([
                {"panel": "P1", "ab_key": "a1", "ab_ag_iptm_best": 0.80, "ab_ag_iptm_mean": 0.70, "min_sym_pae_best": 2.0},
                {"panel": "P1", "ab_key": "a2", "ab_ag_iptm_best": 0.40, "ab_ag_iptm_mean": 0.30, "min_sym_pae_best": 9.0},
            ]).to_csv(b2_csv, index=False)
            pd.DataFrame([
                {"panel": "P1", "ab_key": "a1", "c1_iptm_best": 0.60, "c1_iptm_mean": 0.50, "c1_min_pae_best": 3.0},
                {"panel": "P1", "ab_key": "a2", "c1_iptm_best": 0.20, "c1_iptm_mean": 0.10, "c1_min_pae_best": 12.0},
            ]).to_csv(c1_csv, index=False)
            fused = fuse_dual_model_scores(b2_csv, c1_csv, out_csv)
            self.assertIn("dual_raw_mean_50_50", fused.columns)
            mp = dict(zip(fused["ab_key"], fused["dual_raw_mean_50_50"]))
            self.assertAlmostEqual(mp["a1"], 0.60, places=4)
            self.assertAlmostEqual(mp["a2"], 0.20, places=4)

            # Verify b2_rank_mean_pae column emitted by parse_boltz_outputs on minimal synthetic CIF/JSON pair
            pred_root = root / "boltz_out" / "predictions"
            for ab, ip_m, pae_v in (("ab_hi", 0.78, 2.2), ("ab_lo", 0.32, 11.5)):
                jdir = pred_root / f"P1__{ab}"
                jdir.mkdir(parents=True)
                st = gemmi.Structure()
                m = gemmi.Model("1")
                for cid, xyz in (("A", (0.0, 0.0, 0.0)), ("B", (5.0, 0.0, 0.0)), ("C", (2.0, 2.0, 0.0))):
                    ch = gemmi.Chain(cid)
                    r = gemmi.Residue()
                    r.name = "ALA"
                    r.seqid = gemmi.SeqId("1")
                    r.entity_type = gemmi.EntityType.Polymer
                    a = gemmi.Atom()
                    a.name = "CA"
                    a.element = gemmi.Element("C")
                    a.pos = gemmi.Position(*xyz)
                    r.add_atom(a)
                    ch.add_residue(r)
                    m.add_chain(ch)
                st.add_model(m)
                st.setup_entities()
                st.assign_subchains()
                st.make_mmcif_document().write_file(str(jdir / f"P1__{ab}_model_0.cif"))
                conf = {
                    "iptm": ip_m,
                    "pair_chains_iptm": {
                        "0": {"0": 0.9, "1": 0.85, "2": ip_m},
                        "1": {"0": 0.85, "1": 0.9, "2": ip_m * 0.8},
                        "2": {"0": ip_m, "1": ip_m * 0.8, "2": 0.9},
                    },
                    "complex_ipde": 1.0,
                    "complex_iplddt": 0.8,
                }
                (jdir / f"confidence_P1__{ab}_model_0.json").write_text(json.dumps(conf), encoding="utf-8")
                pae_mat = np.full((3, 3), pae_v, dtype=np.float32)
                np.fill_diagonal(pae_mat, 0.5)
                np.savez(jdir / f"pae_P1__{ab}_model_0.npz", pae=pae_mat)

            parsed = parse_boltz_outputs(root / "boltz_out", root / "parsed.csv")
            self.assertIn("b2_rank_mean_pae", parsed.columns)
            rmap = dict(zip(parsed["ab_key"], parsed["b2_rank_mean_pae"]))
            self.assertAlmostEqual(rmap["ab_hi"], 0.75, places=4)
            self.assertAlmostEqual(rmap["ab_lo"], 0.25, places=4)

    def test_run_pipeline_sh_forwards_repair_fr4_opt_in(self):
        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            r_def = subprocess.run(
                [bash, "scripts/run_pipeline.sh", "--input", "examples/sample_antibodies.csv", "--targets", "EBV_gB", "--out_dir", f"{td}/d0", "--single_sequence_msa", "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            self.assertNotIn("--repair_fr4", r_def.stdout)

            r_on = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB",
                    "--out_dir", f"{td}/d1",
                    "--repair_fr4",
                    "--custom_probe_pkl", f"{td}/probe.pkl",
                    "--single_sequence_msa",
                    "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_on.returncode, 0, r_on.stderr)
            self.assertIn("--repair_fr4", r_on.stdout)
            self.assertIn("--custom_probe_pkl", r_on.stdout)
            self.assertNotIn("--custom_probe_pkl", r_def.stdout)


if __name__ == "__main__":
    unittest.main()
