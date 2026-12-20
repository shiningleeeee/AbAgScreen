"""Reliability and regression tests for v0.2.0 (P0-1..P0-4, P1-1..P1-3)."""
from __future__ import annotations

import importlib.util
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen.features import annotate_cdr_approx_with_meta
from abagscreen.finetune_fewshot import FEATURE_SPEC_V3, HEAD_PARAM_NAMES, evaluate_forgetting_guard
from abagscreen.predict_v3 import (
    clean_seq,
    fuse_dual_model_scores,
    load_custom_dual_checkpoints,
    load_custom_probe_pkl,
    parse_boltz_outputs,
    score_custom_probe,
    validate_antibody_dataframe,
)


def _make_cif(path: Path, n_ag_chains: int = 1, add_nag: bool = False, include_b: bool = True) -> None:
    st = gemmi.Structure()
    m = gemmi.Model("1")

    def _add_res(ch, seqid, name, atoms):
        r = gemmi.Residue()
        r.name = name
        r.seqid = gemmi.SeqId(str(seqid))
        r.entity_type = gemmi.EntityType.Polymer
        for aname, elem, xyz in atoms:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(elem)
            a.pos = gemmi.Position(*xyz)
            r.add_atom(a)
        ch.add_residue(r)

    cA = gemmi.Chain("A")
    _add_res(cA, 1, "ASP", [("CA", "C", (0.0, 0.0, 0.0)), ("OD1", "O", (0.0, 0.0, 0.0))])
    m.add_chain(cA)
    if include_b:
        cB = gemmi.Chain("B")
        _add_res(cB, 1, "ALA", [("CA", "C", (10.0, 0.0, 0.0))])
        m.add_chain(cB)
    for gi in range(n_ag_chains):
        cid = chr(ord("C") + gi)
        cG = gemmi.Chain(cid)
        _add_res(cG, 1, "LYS", [("CA", "C", (3.2, float(gi * 5), 0.0)), ("NZ", "N", (3.2, float(gi * 5), 0.0))])
        m.add_chain(cG)
    if add_nag:
        cL = gemmi.Chain(chr(ord("C") + n_ag_chains))
        r = gemmi.Residue()
        r.name = "NAG"
        r.seqid = gemmi.SeqId("1")
        r.entity_type = gemmi.EntityType.NonPolymer
        a = gemmi.Atom()
        a.name = "C1"
        a.element = gemmi.Element("C")
        a.pos = gemmi.Position(0.0, 5.0, 0.0)
        r.add_atom(a)
        cL.add_residue(r)
        m.add_chain(cL)
    st.add_model(m)
    st.setup_entities()
    st.assign_subchains()
    st.make_mmcif_document().write_file(str(path))


class TestV020Reliability(unittest.TestCase):
    # ---- P0-1: Forgetting guard (passed / exceeded / missing / invalid) ----
    def test_forgetting_guard_pass_fail_missing(self):
        y = np.array([1, 1, 1, 0, 0, 0])
        pre = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])  # AUROC = 1.0

        # 1. Passed (no drop)
        res_ok = evaluate_forgetting_guard(y, pre, pre, max_forgetting=0.015, val_source="val.csv")
        self.assertEqual(res_ok["status"], "passed")
        self.assertTrue(res_ok["passed"])
        self.assertTrue(res_ok["allow_export"])
        self.assertAlmostEqual(res_ok["drop_auroc"], 0.0, places=6)

        # 2. Exceeded threshold (drop = 1.0 - 0.5 = 0.5 > 0.015)
        post_bad = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        res_bad = evaluate_forgetting_guard(y, pre, post_bad, max_forgetting=0.015, val_source="val.csv")
        self.assertEqual(res_bad["status"], "failed_exceeded_threshold")
        self.assertFalse(res_bad["passed"])
        self.assertFalse(res_bad["allow_export"])
        self.assertGreater(res_bad["drop_auroc"], 0.015)

        # 3. Missing validation set (never marked passed; blocked if require_guard=True)
        res_miss = evaluate_forgetting_guard(None, None, None, max_forgetting=0.015, require_guard=False)
        self.assertEqual(res_miss["status"], "not_run_no_val_set")
        self.assertFalse(res_miss["passed"])
        self.assertTrue(res_miss["allow_export"])

        res_miss_req = evaluate_forgetting_guard(None, None, None, max_forgetting=0.015, require_guard=True)
        self.assertEqual(res_miss_req["status"], "not_run_no_val_set")
        self.assertFalse(res_miss_req["passed"])
        self.assertFalse(res_miss_req["allow_export"])

        # 4. Single-class invalid validation set
        res_inv = evaluate_forgetting_guard(np.ones(4), pre[:4], pre[:4], max_forgetting=0.015)
        self.assertEqual(res_inv["status"], "failed_invalid_val_set")
        self.assertFalse(res_inv["allow_export"])

    # ---- P0-2 & P1-1: Custom probe/checkpoint export-load-score & strict head-only L2-SP ----
    def test_custom_probe_export_load_score_and_errors(self):
        rng = np.random.default_rng(7)
        d_ab = 64
        X = rng.normal(size=(12, d_ab)).astype(np.float32)
        y = np.array([1] * 6 + [0] * 6)
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
        clf.fit(Xn, y)

        with tempfile.TemporaryDirectory() as td:
            pkl_p = Path(td) / "EBV_gB_l2_probe_C0.05.pkl"
            bundle = {
                "format_version": 2,
                "model_type": "l2_linear_probe",
                "feature_spec": FEATURE_SPEC_V3,
                "d_ab": d_ab,
                "target": "EBV_gB",
                "C": 0.05,
                "model": clf,
            }
            with open(pkl_p, "wb") as fh:
                pickle.dump(bundle, fh)

            loaded = load_custom_probe_pkl(pkl_p, expected_d_ab=d_ab)
            scores = score_custom_probe(loaded, X)
            self.assertEqual(scores.shape, (12,))
            self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))
            np.testing.assert_allclose(scores, clf.predict_proba(Xn)[:, 1], atol=1e-6)

            # Error checks: missing file, dimension mismatch, wrong feature_spec
            with self.assertRaises(FileNotFoundError):
                load_custom_probe_pkl(Path(td) / "missing.pkl", expected_d_ab=d_ab)
            with self.assertRaises(ValueError):
                load_custom_probe_pkl(pkl_p, expected_d_ab=d_ab + 1)

            bad_p = Path(td) / "bad_spec.pkl"
            with open(bad_p, "wb") as fh:
                pickle.dump({**bundle, "feature_spec": "unknown_v1"}, fh)
            with self.assertRaises(ValueError):
                load_custom_probe_pkl(bad_p, expected_d_ab=d_ab)

    def test_custom_dual_missing_dir_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_custom_dual_checkpoints(Path(td) / "no_such_dir")
            with self.assertRaises(FileNotFoundError):
                load_custom_dual_checkpoints(Path(td))

    def test_strict_head_only_l2sp_and_checkpoint_roundtrip(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in lightweight CI")
        from abagscreen.finetune_fewshot import fit_head_only_l2sp, score_dual, select_head_only_params
        from abagscreen.models_v3 import CDRDualEncoderV3

        d_ab, d_ag, hidden = 32, 16, 16
        base = CDRDualEncoderV3(d_ab, d_ag, hidden=hidden, dropout=0.1).eval()
        trainable, frozen = select_head_only_params(base)
        self.assertEqual({nm for nm, _ in trainable}, set(HEAD_PARAM_NAMES))
        self.assertFalse(any(nm.startswith("ag_net") for nm, _ in trainable))
        self.assertFalse(any(nm in ("ab_net.0.bias", "ab_net.2.bias", "ab_net.3.bias") for nm, _ in trainable))
        self.assertGreater(len(frozen), 0)

        rng = np.random.default_rng(11)
        X = rng.normal(size=(8, d_ab)).astype(np.float32)
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        ag = rng.normal(size=(d_ag,)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            base_p = Path(td) / "v3_dual_cdr_exp_seed42.pt"
            torch.save({"d_ab": d_ab, "d_ag": d_ag, "hidden": hidden, "state_dict": base.state_dict()}, base_p)
            # Must succeed even when caller previously disabled grad globally
            with torch.no_grad():
                ft = fit_head_only_l2sp(base_p, X, y, ag, epochs=3, device="cpu", verify_frozen=True)

            out_dir = Path(td) / "custom_out"
            out_dir.mkdir()
            out_pt = out_dir / "custom_EBV_gB_dual_seed42.pt"
            torch.save({
                "format_version": 2,
                "model_class": "CDRDualEncoderV3",
                "feature_spec": FEATURE_SPEC_V3,
                "d_ab": d_ab,
                "d_ag": d_ag,
                "hidden": hidden,
                "state_dict": ft.state_dict(),
            }, out_pt)

            loaded = load_custom_dual_checkpoints(out_dir, device="cpu", expected_d_ab=d_ab, expected_d_ag=d_ag)
            self.assertEqual(len(loaded), 1)
            preds = score_dual(loaded, X, ag, device="cpu")
            self.assertEqual(preds.shape, (8,))
            self.assertTrue(np.isfinite(preds).all())

            # Incompatible dimension must raise (no silent fallback)
            with self.assertRaises(ValueError):
                load_custom_dual_checkpoints(out_dir, device="cpu", expected_d_ab=d_ab + 1, expected_d_ag=d_ag)

    # ---- P0-3: Strict Boltz-2 parser without silent global ipTM fallback or exception swallowing ----
    def test_boltz_parser_strict_no_silent_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "boltz_results_t" / "predictions"

            # 1. Valid multi-chain antigen + NAG ligand
            j_ok = pr / "CHIKV_E2E1__ab_ok"
            j_ok.mkdir(parents=True)
            _make_cif(j_ok / "CHIKV_E2E1__ab_ok_model_0.cif", n_ag_chains=2, add_nag=True)
            conf_ok = {
                "iptm": 0.99,
                "pair_chains_iptm": {
                    "0": {"0": 0.9, "1": 0.92, "2": 0.55, "3": 0.72, "4": 0.99},
                    "1": {"0": 0.92, "1": 0.9, "2": 0.40, "3": 0.50, "4": 0.99},
                    "2": {"0": 0.57, "1": 0.40, "2": 0.85, "3": 0.80, "4": 0.95},
                    "3": {"0": 0.70, "1": 0.50, "2": 0.80, "3": 0.85, "4": 0.95},
                    "4": {"0": 0.99, "1": 0.99, "2": 0.95, "3": 0.95, "4": 0.99},
                },
            }
            (j_ok / "confidence_CHIKV_E2E1__ab_ok_model_0.json").write_text(json.dumps(conf_ok))

            # 2. Missing pair_chains_iptm -> MUST be NaN (never global 0.95)
            j_miss = pr / "CHIKV_E2E1__ab_miss_pci"
            j_miss.mkdir(parents=True)
            _make_cif(j_miss / "CHIKV_E2E1__ab_miss_pci_model_0.cif", n_ag_chains=1)
            (j_miss / "confidence_CHIKV_E2E1__ab_miss_pci_model_0.json").write_text(json.dumps({"iptm": 0.95}))

            # 3. Corrupted CIF with NAG 0.99 in pair_chains_iptm -> MUST fail, never leak NAG
            j_cif = pr / "CHIKV_E2E1__ab_bad_cif"
            j_cif.mkdir(parents=True)
            (j_cif / "CHIKV_E2E1__ab_bad_cif_model_0.cif").write_text("NOT_A_VALID_MMCIF_FILE{{{")
            (j_cif / "confidence_CHIKV_E2E1__ab_bad_cif_model_0.json").write_text(json.dumps(conf_ok))

            # 4. Chain mapping mismatch (CIF has 2 Ag chains = 4 prot chains, JSON pci has only 3)
            j_map = pr / "CHIKV_E2E1__ab_bad_map"
            j_map.mkdir(parents=True)
            _make_cif(j_map / "CHIKV_E2E1__ab_bad_map_model_0.cif", n_ag_chains=2)
            conf_short = {"iptm": 0.88, "pair_chains_iptm": {"0": {"1": 0.9, "2": 0.5}, "1": {"0": 0.9, "2": 0.5}, "2": {"0": 0.5, "1": 0.5}}}
            (j_map / "confidence_CHIKV_E2E1__ab_bad_map_model_0.json").write_text(json.dumps(conf_short))

            # 5. Corrupted JSON
            j_json = pr / "CHIKV_E2E1__ab_bad_json"
            j_json.mkdir(parents=True)
            _make_cif(j_json / "CHIKV_E2E1__ab_bad_json_model_0.cif", n_ag_chains=1)
            (j_json / "confidence_CHIKV_E2E1__ab_bad_json_model_0.json").write_text("{broken json")

            # 6. Job dir with zero confidence files
            j_empty = pr / "CHIKV_E2E1__ab_empty"
            j_empty.mkdir(parents=True)

            df = parse_boltz_outputs(root, root / "out.csv").set_index("ab_key")
            self.assertEqual(df.loc["ab_ok", "parse_status"], "OK")
            self.assertAlmostEqual(df.loc["ab_ok", "ab_ag_iptm_best"], 0.71, places=4)  # (0.72+0.70)/2, excludes NAG 0.99
            self.assertAlmostEqual(df.loc["ab_ok", "global_iptm_best"], 0.99, places=4)
            self.assertEqual(int(df.loc["ab_ok", "ag_protein_chains"]), 2)
            self.assertEqual(int(df.loc["ab_ok", "n_cross_pairs_best"]), 4)

            for bad_k, expected_err in (
                ("ab_miss_pci", "missing_pair_chains_iptm"),
                ("ab_bad_cif", "cif_error"),
                ("ab_bad_map", "chain_mapping_mismatch"),
                ("ab_bad_json", "json_error"),
                ("ab_empty", "missing_confidence_json"),
            ):
                self.assertEqual(df.loc[bad_k, "parse_status"], "FAILED", f"Failed status check for {bad_k}")
                self.assertTrue(pd.isna(df.loc[bad_k, "ab_ag_iptm_best"]), f"Implicit fallback leaked for {bad_k}")
                self.assertIn(expected_err, str(df.loc[bad_k, "parse_error"]))
            self.assertAlmostEqual(df.loc["ab_miss_pci", "global_iptm_best"], 0.95, places=4)

    # ---- P0-4: Outer-join fusion, partial failures, duplicates, and dual-template alignment ----
    def test_dual_fusion_outer_join_statuses_dups_and_dual_template(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf = pd.DataFrame([
                {"panel": "EBV_gB", "ab_key": "ab1"},
                {"panel": "EBV_gB", "ab_key": "ab2"},
                {"panel": "EBV_gB", "ab_key": "ab3"},
                {"panel": "EBV_gB", "ab_key": "ab4"},
                {"panel": "EBV_gB", "ab_key": "ab5"},
            ])
            b2 = pd.DataFrame([
                {"panel": "EBV_gB", "ab_key": "ab2", "ab_ag_iptm_best": 0.45},
                {"panel": "EBV_gB", "ab_key": "ab1", "ab_ag_iptm_best": 0.80},
                {"panel": "EBV_gB", "ab_key": "ab3", "ab_ag_iptm_best": 0.70},
            ])
            c1 = pd.DataFrame([
                {"panel": "EBV_gB", "ab_key": "ab1", "c1_iptm_best": 0.35},
                {"panel": "EBV_gB", "ab_key": "ab2", "c1_iptm_best": 0.15},
                {"panel": "EBV_gB", "ab_key": "ab5", "c1_iptm_best": 0.40},  # C1_ONLY
                {"panel": "EBV_gB", "ab_key": "ab_stale_old", "c1_iptm_best": 0.50},  # out-of-manifest stale row
            ])
            mf_p, b2_p, c1_p, out_p = root / "mf.csv", root / "b2.csv", root / "c1.csv", root / "fused.csv"
            mf.to_csv(mf_p, index=False); b2.to_csv(b2_p, index=False); c1.to_csv(c1_p, index=False)

            m = fuse_dual_model_scores(b2_p, c1_p, out_p, manifest_csv=mf_p).set_index("ab_key")
            self.assertEqual(len(m), 5)
            self.assertNotIn("ab_stale_old", m.index)
            self.assertTrue((root / "fused_out_of_manifest.csv").exists())
            self.assertEqual(m.loc["ab1", "fusion_status"], "BOTH_OK")
            self.assertEqual(m.loc["ab2", "fusion_status"], "BOTH_OK")
            self.assertEqual(m.loc["ab3", "fusion_status"], "B2_ONLY")
            self.assertEqual(m.loc["ab4", "fusion_status"], "BOTH_FAILED")
            self.assertEqual(m.loc["ab5", "fusion_status"], "C1_ONLY")
            # Strict dual rank is populated ONLY on BOTH_OK rows
            self.assertTrue(pd.notna(m.loc["ab1", "dual_panel_rank_50_50"]))
            self.assertTrue(pd.isna(m.loc["ab3", "dual_panel_rank_50_50"]))
            self.assertTrue(pd.isna(m.loc["ab4", "dual_panel_rank_50_50"]))
            self.assertTrue(pd.isna(m.loc["ab5", "dual_panel_rank_50_50"]))
            # Fallback rank is explicitly labeled
            self.assertEqual(m.loc["ab3", "score_source"], "b2_only_panel_rank")
            self.assertEqual(m.loc["ab5", "score_source"], "c1_only_panel_rank")
            self.assertEqual(m.loc["ab4", "score_source"], "none")
            self.assertEqual(m.loc["ab3", "agreement_flag"], "SINGLE_MODEL_B2")
            self.assertEqual(m.loc["ab5", "agreement_flag"], "SINGLE_MODEL_C1")
            self.assertEqual(m.loc["ab4", "agreement_flag"], "FAILED")

            # Duplicate join keys must raise ValueError
            b2_dup = pd.concat([b2, b2.iloc[[0]]], ignore_index=True)
            b2_dup_p = root / "b2_dup.csv"
            b2_dup.to_csv(b2_dup_p, index=False)
            with self.assertRaises(ValueError):
                fuse_dual_model_scores(b2_dup_p, c1_p, out_p)

            # Dual-template mode (_notpl / _tpl) aligns cleanly against untemplated Chai-1 panel
            b2_dt = pd.DataFrame([
                {"panel": "EBV_gB_notpl", "ab_key": "ab1", "ab_ag_iptm_best": 0.70},
                {"panel": "EBV_gB_notpl", "ab_key": "ab2", "ab_ag_iptm_best": 0.30},
                {"panel": "EBV_gB_tpl", "ab_key": "ab1", "ab_ag_iptm_best": 0.85},
                {"panel": "EBV_gB_tpl", "ab_key": "ab2", "ab_ag_iptm_best": 0.40},
            ])
            c1_dt = pd.DataFrame([
                {"panel": "EBV_gB", "ab_key": "ab1", "c1_iptm_best": 0.32},
                {"panel": "EBV_gB", "ab_key": "ab2", "c1_iptm_best": 0.14},
            ])
            b2_dt_p, c1_dt_p = root / "b2_dt.csv", root / "c1_dt.csv"
            b2_dt.to_csv(b2_dt_p, index=False); c1_dt.to_csv(c1_dt_p, index=False)
            mdt = fuse_dual_model_scores(b2_dt_p, c1_dt_p, root / "fused_dt.csv")
            self.assertEqual(len(mdt), 4)
            self.assertTrue((mdt["fusion_status"] == "BOTH_OK").all())
            self.assertEqual(set(mdt["panel"]), {"EBV_gB_notpl", "EBV_gB_tpl"})

    # ---- P1-2: Cluster bootstrap unit check ----
    def test_cluster_bootstrap_preserves_clusters(self):
        spec = importlib.util.spec_from_file_location(
            "cluster_boot", ROOT / "experiments/27_cluster_bootstrap_audit.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 6 unique antibodies, each with 1 pos + 1 neg row
        y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        cl = ["ab1", "ab1", "ab2", "ab2", "ab3", "ab3", "ab4", "ab4", "ab5", "ab5", "ab6", "ab6"]
        base = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.9, 0.1, 0.5, 0.5, 0.75, 0.25])
        cand = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.95, 0.05, 0.6, 0.4, 0.85, 0.15])
        res = mod.paired_cluster_bootstrap(y, cl, base, {"base": base, "cand": cand}, n_boot=200, seed=42)
        self.assertEqual(res["n_clusters"], 6)
        self.assertEqual(res["n_single_class_dropped"], 0)
        self.assertAlmostEqual(res["metrics"]["base"]["delta_vs_b2"], 0.0, places=6)
        self.assertEqual(res["metrics"]["base"]["p_two_sided"], 1.0)
        self.assertGreaterEqual(res["metrics"]["cand"]["auroc"], res["metrics"]["base"]["auroc"])

    # ---- P1-3: Input validation, CDR fallback diagnostics, --skip_stage1, and run_pipeline.sh exit code ----
    def test_input_validation_rejects_nan_and_short(self):
        for bad in (None, float("nan"), np.nan, "", "   ", "123---", 42):
            with self.assertRaises(ValueError):
                clean_seq(bad)

        df_nan = pd.DataFrame([{"name": "ab1", "vh": np.nan, "vl": "DIQMTQSPSSLSASVGDRVTITC"}])
        with self.assertRaises(ValueError):
            validate_antibody_dataframe(df_nan)

        df_short = pd.DataFrame([{"name": "ab1", "vh": "EVQLV", "vl": "DIQMTQSPSSLSASVGDRVTITC"}])
        with self.assertRaises(ValueError):
            validate_antibody_dataframe(df_short)

    def test_cdr_approx_with_meta_reports_fallbacks(self):
        vh_canon = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
        _, meta_ok = annotate_cdr_approx_with_meta(vh_canon, is_heavy=True)
        self.assertFalse(meta_ok["used_fallback"])
        self.assertEqual(meta_ok["fallback_reasons"], [])

        _, meta_short = annotate_cdr_approx_with_meta("ACDEFGHIKL", is_heavy=True)
        self.assertTrue(meta_short["used_fallback"])
        self.assertIn("short_seq_lt_75", meta_short["fallback_reasons"])

    def test_skip_stage1_emits_inputs_and_manifest_without_torch(self):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "boltz_yamls"
            cdir = Path(td) / "chai1_fastas"
            subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB",
                    "--skip_stage1",
                    "--emit_boltz_dir", str(bdir),
                    "--emit_chai1_dir", str(cdir),
                ],
                cwd=str(ROOT), check=True, capture_output=True, text=True,
            )
            # Boltz dir must contain ONLY .yaml files (boltz predict rejects .csv files inside input dir)
            self.assertEqual([p.suffix for p in bdir.iterdir()], [".yaml"] * 4)
            self.assertEqual([p.suffix for p in cdir.iterdir()], [".fasta"] * 4)
            mf = pd.read_csv(bdir.parent / "stage2_manifest.csv")
            self.assertEqual(len(mf), 4)
            self.assertEqual(set(mf["panel"]), {"EBV_gB"})

    def test_run_pipeline_sh_exit_codes(self):
        cands = []
        git_bin = shutil.which("git")
        if git_bin:
            cands.append(str(Path(git_bin).resolve().parent.parent / "bin" / "bash.exe"))
        if shutil.which("bash"):
            cands.append(shutil.which("bash"))
        bash = None
        for cand in cands:
            try:
                chk = subprocess.run([cand, "--version"], capture_output=True, text=True)
                if chk.returncode == 0:
                    bash = cand
                    break
            except OSError:
                continue
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            # Single-model offline mode (--with_chai1 omitted, --single_sequence_msa) MUST exit 0 under set -e
            r1 = subprocess.run(
                [bash, "scripts/run_pipeline.sh", "--input", "examples/sample_antibodies.csv",
                 "--targets", "EBV_gB", "--out_dir", f"{td}/r1", "--single_sequence_msa", "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, f"Single-model dry_run failed: {r1.stderr}")

            # Dual-model offline mode (--with_chai1) MUST exit 0 when CHAI1_PY is set
            env = {**__import__("os").environ, "CHAI1_PY": "python"}
            r2 = subprocess.run(
                [bash, "scripts/run_pipeline.sh", "--input", "examples/sample_antibodies.csv",
                 "--targets", "EBV_gB", "--out_dir", f"{td}/r2", "--with_chai1", "--skip_stage1", "--single_sequence_msa", "--dry_run"],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, f"Dual-model dry_run failed: {r2.stderr}")

            # Missing --input MUST exit non-zero
            r3 = subprocess.run(
                [bash, "scripts/run_pipeline.sh", "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r3.returncode, 0)


if __name__ == "__main__":
    unittest.main()
