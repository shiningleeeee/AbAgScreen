"""TDD regression tests for v0.2.4 P0 correctness fixes (Items 01-04):
  01: Shared sequence_digest, engine config_digest, template content hash, provenance check, GFP decoy gating
  02: Manifest-driven 1-to-1 job accounting (missing dirs, partial/all failed, separated decoy table)
  03: Bad value isolation (PAE truncation vs missing, incomplete cross-chain pairs, NaN/text isolation, sort direction & strict --sort_by)
  04: All-antigen-chain metrics + best_pair_chains + opt-in --score_ag_chains on both Boltz-2 and Chai-1
"""
from __future__ import annotations

import json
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

from abagscreen.predict_v3 import (
    compute_sequence_digest,
    fuse_dual_model_scores,
    parse_boltz_outputs,
    reconcile_boltz_out_dir,
    stamp_boltz_provenance,
)
from abagscreen.run_chai1 import (
    compute_chai1_sequence_digest,
    score_chai1_sample_metrics,
)

VH_A = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
VH_B = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHWVRQAPGQGLEWMGIINPSGGSTSYAQKFQGRVTMTRDTSTSTVYMELSSLRSEDTAVYYCARDLSPQNTALDFWGQGTLVTVSS"
VL_A = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
AG_C = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
AG_D = "GSDKIITVVQATDSKGELVVNVTGLKPGQTVTLTFVNDAGKTVTVDGTKVTVKGSKTITVVQATDSKGELVVNVTGLKPGQTVTLTFVNDAGK"


def _make_multi_chain_cif(path: Path, chain_seqs: list[tuple[str, str]]) -> None:
    aa1_to_3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    st = gemmi.Structure()
    m = gemmi.Model("1")
    for ci, (cid, seq) in enumerate(chain_seqs):
        ch = gemmi.Chain(cid)
        for ri, aa in enumerate(seq, start=1):
            r = gemmi.Residue()
            r.name = aa1_to_3.get(aa, "ALA")
            r.seqid = gemmi.SeqId(str(ri))
            r.entity_type = gemmi.EntityType.Polymer
            a = gemmi.Atom()
            a.name = "CA"
            a.element = gemmi.Element("C")
            a.pos = gemmi.Position(float(ci * 3.0), float(ri * 3.8), 0.0)
            r.add_atom(a)
            ch.add_residue(r)
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.assign_subchains()
    st.make_mmcif_document().write_file(str(path))


def _write_boltz_job(
    pred_root: Path,
    jid: str,
    chain_seqs: list[tuple[str, str]],
    pair_iptm: dict,
    pae_mat: np.ndarray | None = None,
    n_models: int = 1,
    global_iptm: float = 0.85,
) -> Path:
    jdir = pred_root / jid
    jdir.mkdir(parents=True, exist_ok=True)
    for mi in range(n_models):
        _make_multi_chain_cif(jdir / f"{jid}_model_{mi}.cif", chain_seqs)
        conf = {"iptm": global_iptm, "pair_chains_iptm": pair_iptm}
        (jdir / f"confidence_{jid}_model_{mi}.json").write_text(json.dumps(conf), encoding="utf-8")
        if pae_mat is not None:
            np.savez(jdir / f"pae_{jid}_model_{mi}.npz", pae=pae_mat)
    return jdir


class TestV024P0Correctness(unittest.TestCase):
    # ---- Item 01: Provenance, shared sequence_digest, template hash, stale quarantine & GFP gating ----
    def test_01_shared_sequence_digest_and_stale_reuse_rejection(self):
        seq_dig_a = compute_sequence_digest(VH_A, VL_A, [AG_C])
        seq_dig_b = compute_sequence_digest(VH_B, VL_A, [AG_C])
        c1_dig_a = compute_chai1_sequence_digest([
            ("protein|name=VH", VH_A),
            ("protein|name=VL", VL_A),
            ("protein|name=Ag0", AG_C),
        ])
        self.assertEqual(seq_dig_a, c1_dig_a)
        self.assertNotEqual(seq_dig_a, seq_dig_b)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            # Write stale job generated for VH_A (score 0.75) + leftover GFP decoy (score 0.88 -> HIGH_STICKY)
            pci_old = {
                "0": {"0": 0.9, "1": 0.9, "2": 0.75},
                "1": {"0": 0.9, "1": 0.9, "2": 0.65},
                "2": {"0": 0.75, "1": 0.65, "2": 0.9},
            }
            pae_a = np.full((len(VH_A) + len(VL_A) + len(AG_C), len(VH_A) + len(VL_A) + len(AG_C)), 2.5, np.float32)
            _write_boltz_job(pred_root, "custom_ag__ab1", [("A", VH_A), ("B", VL_A), ("C", AG_C)], pci_old, pae_mat=pae_a)
            pci_gfp = {
                "0": {"0": 0.9, "1": 0.9, "2": 0.88},
                "1": {"0": 0.9, "1": 0.9, "2": 0.88},
                "2": {"0": 0.88, "1": 0.88, "2": 0.9},
            }
            _write_boltz_job(pred_root, "DECOY_GFP__decoy_ab1", [("A", "D"), ("B", "A"), ("C", "K")], pci_gfp)

            # New run manifest for SAME ab_key "ab1" but DIFFERENT sequence (VH_B) and GFP decoy OFF
            mf_p = root / "stage2_manifest.csv"
            pd.DataFrame([{
                "job_id": "custom_ag__ab1",
                "panel": "custom_ag",
                "base_panel": "custom_ag",
                "template_mode": "default",
                "ab_key": "ab1",
                "input_name": "ab1",
                "sequence_digest": seq_dig_b,
                "boltz_config_digest": "cfg_new",
                "input_digest": "in_new",
                "gfp_decoy_enabled": "false",
            }]).to_csv(mf_p, index=False)

            b2_df = parse_boltz_outputs(root / "boltz_out", root / "b2.csv", manifest_csv=mf_p)
            self.assertEqual(len(b2_df), 1)
            self.assertEqual(b2_df.loc[0, "parse_status"], "STALE_MISMATCH")
            self.assertTrue(pd.isna(b2_df.loc[0, "ab_ag_iptm_best"]))
            # Leftover GFP decoy MUST NOT be ingested when gfp_decoy_enabled=false
            self.assertNotIn("sticky_ab_flag", b2_df.columns)
            self.assertTrue((root / "b2_out_of_manifest.csv").exists())

            # Fusing stale Chai-1 CSV (bearing seq_dig_a) against new manifest (seq_dig_b) MUST NOT produce BOTH_OK
            c1_p = root / "c1.csv"
            pd.DataFrame([{
                "job_id": "custom_ag__ab1",
                "panel": "custom_ag",
                "ab_key": "ab1",
                "sequence_digest": seq_dig_a,
                "input_digest": "c1_old",
                "c1_iptm_best": 0.42,
            }]).to_csv(c1_p, index=False)
            fused = fuse_dual_model_scores(root / "b2.csv", c1_p, root / "fused.csv", manifest_csv=mf_p)
            self.assertEqual(len(fused), 1)
            self.assertEqual(fused.loc[0, "fusion_status"], "BOTH_FAILED")
            self.assertTrue(pd.isna(fused.loc[0, "c1_iptm_best"]))
            self.assertTrue((root / "fused_out_of_manifest.csv").exists())

    def test_01_template_content_hash_and_reconcile_quarantine_vs_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.csv"
            pd.DataFrame([{"name": "ab1", "vh": VH_A, "vl": VL_A}]).to_csv(inp, index=False)
            tpl = root / "my_apo.cif"
            _make_multi_chain_cif(tpl, [("A", AG_C[:10])])

            # Emit run 1 with template content v1
            r1 = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--custom_ag", AG_C, "--skip_stage1",
                    "--emit_boltz_dir", str(root / "r1/boltz_yamls"),
                    "--template_cif", str(tpl), "--template_chains", "A",
                    "--boltz_samples", "4", "--boltz_steps", "75", "--boltz_recycles", "3", "--boltz_seed", "42",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            mf1 = pd.read_csv(root / "r1/stage2_manifest.csv", dtype=str)

            # Mutate template content while keeping the SAME filename
            _make_multi_chain_cif(tpl, [("A", AG_D[:10])])
            r2 = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--custom_ag", AG_C, "--skip_stage1",
                    "--emit_boltz_dir", str(root / "r2/boltz_yamls"),
                    "--template_cif", str(tpl), "--template_chains", "A",
                    "--boltz_samples", "4", "--boltz_steps", "75", "--boltz_recycles", "3", "--boltz_seed", "42",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            mf2 = pd.read_csv(root / "r2/stage2_manifest.csv", dtype=str)
            self.assertEqual(mf1.loc[0, "sequence_digest"], mf2.loc[0, "sequence_digest"])
            self.assertNotEqual(mf1.loc[0, "boltz_config_digest"], mf2.loc[0, "boltz_config_digest"])
            self.assertNotEqual(mf1.loc[0, "input_digest"], mf2.loc[0, "input_digest"])

            # Reduce sample count 4 -> 2 must also change boltz_config_digest
            r3 = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--custom_ag", AG_C, "--skip_stage1",
                    "--emit_boltz_dir", str(root / "r3/boltz_yamls"),
                    "--template_cif", str(tpl), "--template_chains", "A",
                    "--boltz_samples", "2", "--boltz_steps", "75", "--boltz_recycles", "3", "--boltz_seed", "42",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            mf3 = pd.read_csv(root / "r3/stage2_manifest.csv", dtype=str)
            self.assertNotEqual(mf2.loc[0, "boltz_config_digest"], mf3.loc[0, "boltz_config_digest"])

            # Reconcile: identical complete run reuses; changed config quarantines
            pred_root = root / "boltz_out" / "predictions"
            pci = {"0": {"1": 0.9, "2": 0.7}, "1": {"0": 0.9, "2": 0.6}, "2": {"0": 0.7, "1": 0.6}}
            _write_boltz_job(pred_root, "custom_ag__ab1", [("A", VH_A), ("B", VL_A), ("C", AG_C)], pci, n_models=4)
            stamp_boltz_provenance(root / "boltz_out", root / "r2/stage2_manifest.csv")
            rec_same = reconcile_boltz_out_dir(root / "boltz_out", root / "r2/stage2_manifest.csv")
            self.assertEqual(rec_same["reused"], ["custom_ag__ab1"])
            self.assertEqual(rec_same["quarantined"], [])

            rec_diff = reconcile_boltz_out_dir(root / "boltz_out", root / "r3/stage2_manifest.csv")
            self.assertEqual(rec_diff["reused"], [])
            self.assertEqual(rec_diff["quarantined"], ["custom_ag__ab1"])
            self.assertFalse((pred_root / "custom_ag__ab1").exists())

    # ---- Item 02: Manifest-driven 1-to-1 job accounting (missing dir & all-failed) ----
    def test_02_manifest_tracks_missing_dirs_and_all_failed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            pci = {"0": {"1": 0.9, "2": 0.7}, "1": {"0": 0.9, "2": 0.6}, "2": {"0": 0.7, "1": 0.6}}
            pae = np.full((3, 3), 2.5, np.float32)
            _write_boltz_job(pred_root, "P1__abA", [("A", "D"), ("B", "A"), ("C", "K")], pci, pae_mat=pae)
            # Note: P1__abB has NO directory at all!

            mf_p = root / "stage2_manifest.csv"
            pd.DataFrame([
                {"job_id": "P1__abA", "panel": "P1", "ab_key": "abA", "input_name": "abA"},
                {"job_id": "P1__abB", "panel": "P1", "ab_key": "abB", "input_name": "abB"},
            ]).to_csv(mf_p, index=False)

            b2_df = parse_boltz_outputs(root / "boltz_out", root / "b2.csv", manifest_csv=mf_p).set_index("job_id")
            self.assertEqual(set(b2_df.index), {"P1__abA", "P1__abB"})
            self.assertEqual(len(b2_df), 2)
            self.assertEqual(b2_df.loc["P1__abA", "parse_status"], "OK")
            self.assertEqual(b2_df.loc["P1__abB", "parse_status"], "MISSING")
            self.assertIn("missing_prediction_dir", str(b2_df.loc["P1__abB", "parse_error"]))
            self.assertTrue(pd.isna(b2_df.loc["P1__abB", "ab_ag_iptm_best"]))

            # All-missing directory: report still records every expected task, and CLI exits non-zero
            empty_out = root / "empty_boltz_out"
            (empty_out / "predictions").mkdir(parents=True)
            res = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--parse_boltz_dir", str(empty_out),
                    "--manifest_csv", str(mf_p),
                    "--out", str(root / "all_missing.csv"),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0, "All-failed/missing parse must exit non-zero")
            all_m = pd.read_csv(root / "all_missing.csv", dtype=str)
            self.assertEqual(set(all_m["job_id"]), {"P1__abA", "P1__abB"})
            self.assertTrue((all_m["parse_status"] == "MISSING").all())

    # ---- Item 03: PAE truncation, incomplete pairs, NaN/text isolation, sort direction & strict sort_by ----
    def test_03_bad_values_isolated_and_sort_direction_consistent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            chains3 = [("A", "D"), ("B", "A"), ("C", "K")]

            # Case A: Good job with PAE = 1.2
            pci_ok = {"0": {"1": 0.9, "2": 0.72}, "1": {"0": 0.9, "2": 0.55}, "2": {"0": 0.72, "1": 0.55}}
            _write_boltz_job(pred_root, "P1__good_low_pae", chains3, pci_ok, pae_mat=np.full((3, 3), 1.2, np.float32))

            # Case B: Good job with PAE = 9.4 (worse PAE, higher ipTM)
            pci_hi = {"0": {"1": 0.9, "2": 0.85}, "1": {"0": 0.9, "2": 0.60}, "2": {"0": 0.85, "1": 0.60}}
            _write_boltz_job(pred_root, "P1__good_high_pae", chains3, pci_hi, pae_mat=np.full((3, 3), 9.4, np.float32))

            # Case C: 3 protein residues, PAE matrix is only 2x2 -> MUST NOT be OK
            _write_boltz_job(pred_root, "P1__trunc_pae", chains3, pci_ok, pae_mat=np.full((2, 2), 2.0, np.float32))

            # Case D: Expected 2 cross-chain pairs (A-C, B-C), only 1 present (A-C) -> MUST NOT be OK
            pci_inc = {"0": {"1": 0.9, "2": 0.70}, "1": {"0": 0.9}, "2": {"0": 0.70}}
            _write_boltz_job(pred_root, "P1__incomplete_pairs", chains3, pci_inc, pae_mat=np.full((3, 3), 3.0, np.float32))

            # Case E: Non-numeric text & NaN in pair_chains_iptm -> MUST NOT crash the batch!
            pci_bad = {"0": {"1": 0.9, "2": "not_a_number"}, "1": {"0": 0.9, "2": float("nan")}, "2": {"0": "bad", "1": float("nan")}}
            _write_boltz_job(pred_root, "P1__corrupt_score", chains3, pci_bad, pae_mat=np.full((3, 3), 2.0, np.float32))

            # Sort by min_sym_pae_best -> 1.2 MUST come BEFORE 9.4, NaN LAST
            df = parse_boltz_outputs(root / "boltz_out", root / "sorted_pae.csv", sort_by="min_sym_pae_best")
            self.assertEqual(len(df), 5)
            valid_pae_keys = df[df["min_sym_pae_best"].notna()]["ab_key"].tolist()
            self.assertEqual(valid_pae_keys[0], "good_low_pae")
            self.assertLess(valid_pae_keys.index("good_low_pae"), valid_pae_keys.index("good_high_pae"))
            self.assertTrue(pd.isna(df.iloc[-1]["min_sym_pae_best"]))

            by_k = df.set_index("ab_key")
            self.assertEqual(by_k.loc["trunc_pae", "parse_status"], "PARTIAL")
            self.assertEqual(by_k.loc["trunc_pae", "pae_status"], "TRUNCATED")
            self.assertIn("pae", str(by_k.loc["trunc_pae", "parse_error"]).lower())

            self.assertEqual(by_k.loc["incomplete_pairs", "parse_status"], "PARTIAL")
            self.assertEqual(int(by_k.loc["incomplete_pairs", "expected_cross_pairs"]), 2)
            self.assertEqual(int(by_k.loc["incomplete_pairs", "n_cross_pairs_best"]), 1)

            self.assertEqual(by_k.loc["corrupt_score", "parse_status"], "FAILED")
            self.assertTrue(pd.isna(by_k.loc["corrupt_score", "ab_ag_iptm_best"]))

            # Unknown --sort_by MUST raise ValueError (never silent fallback)
            with self.assertRaises(ValueError):
                parse_boltz_outputs(root / "boltz_out", root / "bad_sort.csv", sort_by="nonexistent_col")

    # ---- Item 04: All-complex vs target-chain-scoped scoring (Boltz-2 and Chai-1) ----
    def test_04_all_complex_vs_target_chain_scoped_scoring_both_engines(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            # 4 chains: A (VH, 2 res), B (VL, 2 res), C (target, 2 res), D (chaperone/auxiliary, 2 res)
            chains4 = [("A", "DE"), ("B", "AK"), ("C", "KL"), ("D", "MN")]
            # Target chain C (idx 2) = 0.25; auxiliary chain D (idx 3) = 0.93
            pci4 = {
                "0": {"0": 0.9, "1": 0.9, "2": 0.25, "3": 0.93},
                "1": {"0": 0.9, "1": 0.9, "2": 0.20, "3": 0.80},
                "2": {"0": 0.25, "1": 0.20, "2": 0.9, "3": 0.85},
                "3": {"0": 0.93, "1": 0.80, "2": 0.85, "3": 0.9},
            }
            # PAE: Ab (0..3) <-> C (4..5) has PAE 14.0; Ab (0..3) <-> D (6..7) has PAE 1.5
            pae4 = np.full((8, 8), 20.0, np.float32)
            pae4[:4, 4:6] = pae4[4:6, :4] = 14.0
            pae4[:4, 6:8] = pae4[6:8, :4] = 1.5
            _write_boltz_job(pred_root, "P4__ab1", chains4, pci4, pae_mat=pae4)

            df_all = parse_boltz_outputs(root / "boltz_out", root / "all.csv")
            self.assertAlmostEqual(float(df_all.loc[0, "ab_ag_iptm_best"]), 0.93, places=4)
            self.assertEqual(df_all.loc[0, "best_pair_chains"], "A-D")
            self.assertAlmostEqual(float(df_all.loc[0, "min_sym_pae_best"]), 1.5, places=2)

            df_c = parse_boltz_outputs(root / "boltz_out", root / "only_c.csv", score_ag_chains=["C"])
            # Original columns stay full-complex (backward-compatible)
            self.assertAlmostEqual(float(df_c.loc[0, "ab_ag_iptm_best"]), 0.93, places=4)
            self.assertEqual(df_c.loc[0, "best_pair_chains"], "A-D")
            # Target-scoped columns strictly reflect chain C only
            self.assertEqual(df_c.loc[0, "score_ag_chains"], "C")
            self.assertAlmostEqual(float(df_c.loc[0, "target_ag_iptm_best"]), 0.25, places=4)
            self.assertEqual(df_c.loc[0, "target_best_pair_chains"], "A-C")
            self.assertAlmostEqual(float(df_c.loc[0, "target_min_sym_pae_best"]), 14.0, places=2)

            # Same exact semantics in Chai-1 sample scoring helper
            pcm = np.array([
                [0.90, 0.90, 0.25, 0.93],
                [0.90, 0.90, 0.20, 0.80],
                [0.25, 0.20, 0.90, 0.85],
                [0.93, 0.80, 0.85, 0.90],
            ], dtype=np.float32)
            pde4 = pae4.copy() * 0.5
            m_c1 = score_chai1_sample_metrics(
                pcm=pcm, pae=pae4, pde=pde4, chain_lens=[2, 2, 2, 2], score_ag_chains=["C"]
            )
            self.assertAlmostEqual(m_c1["ip"], 0.93, places=4)
            self.assertEqual(m_c1["best_pair"], "A-D")
            self.assertAlmostEqual(m_c1["pae"], 1.5, places=2)
            self.assertAlmostEqual(m_c1["target_ip"], 0.25, places=4)
            self.assertEqual(m_c1["target_best_pair"], "A-C")
            self.assertAlmostEqual(m_c1["target_pae"], 14.0, places=2)


if __name__ == "__main__":
    unittest.main()
