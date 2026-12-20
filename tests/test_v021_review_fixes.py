"""Regression tests covering all 13 findings from the v0.2.0 repository review."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen.finetune_fewshot import (
    build_oof_dataframe,
    evaluate_forgetting_guard,
    validate_binary_labels,
)
from abagscreen.predict_v3 import (
    _extract_ab_key,
    fuse_dual_model_scores,
    parse_boltz_outputs,
    validate_unique_job_names,
)
from abagscreen.run_chai1 import (
    CHAI1_RUNNER_VERSION,
    compute_chai1_job_digest,
    plan_chai1_resume,
    split_chai1_job_id,
)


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


def _make_minimal_cif(path: Path) -> None:
    st = gemmi.Structure()
    m = gemmi.Model("1")
    for cid, rname, xyz in (("A", "ASP", (0.0, 0.0, 0.0)), ("B", "ALA", (8.0, 0.0, 0.0)), ("C", "LYS", (3.2, 0.0, 0.0))):
        ch = gemmi.Chain(cid)
        r = gemmi.Residue()
        r.name = rname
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
    st.make_mmcif_document().write_file(str(path))


def _write_synthetic_boltz_job(pred_root: Path, jid: str, iptm_val: float) -> None:
    jdir = pred_root / jid
    jdir.mkdir(parents=True, exist_ok=True)
    _make_minimal_cif(jdir / f"{jid}_model_0.cif")
    conf = {
        "iptm": iptm_val,
        "pair_chains_iptm": {
            "0": {"0": 0.9, "1": 0.9, "2": iptm_val},
            "1": {"0": 0.9, "1": 0.9, "2": 0.2},
            "2": {"0": iptm_val, "1": 0.2, "2": 0.9},
        },
    }
    (jdir / f"confidence_{jid}_model_0.json").write_text(json.dumps(conf), encoding="utf-8")


class TestV021ReviewFixes(unittest.TestCase):
    # ---- Finding 01: Name collisions, leading zeros, reserved prefixes, case collisions ----
    def test_01_name_collisions_abort_before_writing_files(self):
        with self.assertRaises(ValueError):
            validate_unique_job_names(["A B", "A_B"])
        with self.assertRaises(ValueError):
            validate_unique_job_names(["Clone1", "clone1"])
        with self.assertRaises(ValueError):
            validate_unique_job_names(["dup", "dup"])

        vh = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
        vl = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "collide.csv"
            bdir = Path(td) / "boltz_yamls"
            pd.DataFrame([
                {"name": "A B", "vh": vh, "vl": vl},
                {"name": "A_B", "vh": vh, "vl": vl},
            ]).to_csv(inp, index=False)
            res = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--targets", "EBV_gB", "--skip_stage1",
                    "--emit_boltz_dir", str(bdir),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse(bdir.exists() and any(bdir.iterdir()), "No files should be written on collision")

    def test_01_leading_zeros_and_reserved_prefixes_roundtrip(self):
        vh = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
        vl = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
        names = ["001", "1", "pos_clone", "neg_ctrl", "decoy_x"]
        self.assertEqual(_extract_ab_key("EBV_gB__pos_clone"), ("EBV_gB", "pos_clone"))
        self.assertEqual(_extract_ab_key("EBV_gB__decoy_x"), ("EBV_gB", "decoy_x"))
        self.assertEqual(_extract_ab_key("DECOY_GFP__decoy_decoy_x"), ("DECOY_GFP", "decoy_x"))
        self.assertEqual(split_chai1_job_id("EBV_gB__pos_clone"), ("EBV_gB", "pos_clone"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "ids.csv"
            pd.DataFrame([{"name": nm, "vh": vh, "vl": vl} for nm in names]).to_csv(inp, index=False)
            bdir = root / "boltz_yamls"
            cdir = root / "chai1_fastas"
            subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--targets", "EBV_gB", "--skip_stage1",
                    "--emit_boltz_dir", str(bdir), "--emit_decoy_gfp", "--emit_chai1_dir", str(cdir),
                ],
                cwd=str(ROOT), check=True, capture_output=True, text=True,
            )
            mf_p = root / "stage2_manifest.csv"
            mf = pd.read_csv(mf_p, dtype=str)
            self.assertEqual(set(mf["ab_key"]), set(names))
            self.assertEqual(set(mf["input_name"]), set(names))
            self.assertTrue((bdir / "DECOY_GFP__decoy_decoy_x.yaml").exists())
            self.assertTrue((bdir / "EBV_gB__001.yaml").exists())
            self.assertTrue((bdir / "EBV_gB__1.yaml").exists())

            # Synthetic Boltz-2 & Chai-1 outputs -> parse & fuse round-trip
            pred_root = root / "boltz_out" / "predictions"
            c1_rows = []
            for idx, nm in enumerate(names):
                _write_synthetic_boltz_job(pred_root, f"EBV_gB__{nm}", 0.50 + 0.05 * idx)
                _write_synthetic_boltz_job(pred_root, f"DECOY_GFP__decoy_{nm}", 0.25)
                c1_rows.append({"job_id": f"EBV_gB__{nm}", "panel": "EBV_gB", "ab_key": nm, "c1_iptm_best": 0.20 + 0.03 * idx})
            b2_csv = root / "b2.csv"
            c1_csv = root / "c1.csv"
            fused_csv = root / "fused.csv"
            pd.DataFrame(c1_rows).to_csv(c1_csv, index=False)

            b2_df = parse_boltz_outputs(root / "boltz_out", b2_csv, manifest_csv=mf_p)
            self.assertEqual(set(b2_df["ab_key"]), set(names))
            self.assertTrue((b2_df["sticky_ab_flag"] == "OK").all())

            fused = fuse_dual_model_scores(b2_csv, c1_csv, fused_csv, manifest_csv=mf_p)
            self.assertEqual(len(fused), len(names))
            self.assertEqual(set(fused["ab_key"]), set(names))
            self.assertTrue((fused["fusion_status"] == "BOTH_OK").all())
            self.assertIn("job_id", fused.columns)
            self.assertNotIn("job_id_x", fused.columns)
            self.assertNotIn("job_id_y", fused.columns)

    # ---- Finding 02: Mixed normal + dual-template (_tpl/_notpl) panels in one batch ----
    def test_02_mixed_normal_and_dual_template_panels_fusion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf = pd.DataFrame([
                {"job_id": "A_tpl__ab1", "panel": "A_tpl", "base_panel": "A", "template_mode": "tpl", "ab_key": "ab1"},
                {"job_id": "A_notpl__ab1", "panel": "A_notpl", "base_panel": "A", "template_mode": "notpl", "ab_key": "ab1"},
                {"job_id": "B__ab1", "panel": "B", "base_panel": "B", "template_mode": "default", "ab_key": "ab1"},
            ])
            b2 = pd.DataFrame([
                {"job_id": "A_tpl__ab1", "panel": "A_tpl", "ab_key": "ab1", "ab_ag_iptm_best": 0.80},
                {"job_id": "A_notpl__ab1", "panel": "A_notpl", "ab_key": "ab1", "ab_ag_iptm_best": 0.70},
                {"job_id": "B__ab1", "panel": "B", "ab_key": "ab1", "ab_ag_iptm_best": 0.65},
            ])
            c1 = pd.DataFrame([
                {"job_id": "A__ab1", "panel": "A", "ab_key": "ab1", "c1_iptm_best": 0.35},
                {"job_id": "B__ab1", "panel": "B", "ab_key": "ab1", "c1_iptm_best": 0.28},
            ])
            mf_p, b2_p, c1_p = root / "mf.csv", root / "b2.csv", root / "c1.csv"
            mf.to_csv(mf_p, index=False); b2.to_csv(b2_p, index=False); c1.to_csv(c1_p, index=False)

            for label, use_mf in (("no_manifest", None), ("with_manifest", mf_p)):
                fused = fuse_dual_model_scores(b2_p, c1_p, root / f"fused_{label}.csv", manifest_csv=use_mf)
                self.assertEqual(len(fused), 3, f"Expected 3 rows in {label}, got {len(fused)}")
                self.assertTrue((fused["fusion_status"] == "BOTH_OK").all(), f"Not all BOTH_OK in {label}")
                self.assertEqual(set(fused["job_id"]), {"A_tpl__ab1", "A_notpl__ab1", "B__ab1"})
                self.assertNotIn("job_id_x", fused.columns)
                self.assertNotIn("job_id_y", fused.columns)

    # ---- Finding 03: Chai-1 digest-gated resume & out-of-manifest stale row isolation ----
    def test_03_chai1_resume_digest_and_stale_row_isolation(self):
        rec_a1 = [("protein|name=VH", "EVQLVESGGG"), ("protein|name=VL", "DIQMTQSPSS"), ("protein|name=Ag0", "MKTAYIAKQR")]
        rec_a2 = [("protein|name=VH", "QVQLQQSGAE"), ("protein|name=VL", "DIQMTQSPSS"), ("protein|name=Ag0", "MKTAYIAKQR")]
        d_a1 = compute_chai1_job_digest(rec_a1, 3, 75, 4, 42, False, False)
        d_a2 = compute_chai1_job_digest(rec_a2, 3, 75, 4, 42, False, False)
        d_a1_seed99 = compute_chai1_job_digest(rec_a1, 3, 75, 4, 99, False, False)
        self.assertNotEqual(d_a1, d_a2)
        self.assertNotEqual(d_a1, d_a1_seed99)

        prev_df = pd.DataFrame([
            {"job_id": "P__same_ok", "input_digest": d_a1, "runner_version": CHAI1_RUNNER_VERSION, "c1_iptm_best": 0.31},
            {"job_id": "P__same_changed", "input_digest": d_a1, "runner_version": CHAI1_RUNNER_VERSION, "c1_iptm_best": 0.22},
            {"job_id": "P__old_removed", "input_digest": d_a1, "runner_version": CHAI1_RUNNER_VERSION, "c1_iptm_best": 0.44},
        ])
        current = {"P__same_ok": d_a1, "P__same_changed": d_a2}
        reusable, stale, invalidated = plan_chai1_resume(prev_df, current)
        self.assertEqual(set(reusable.keys()), {"P__same_ok"})
        self.assertEqual(invalidated, ["P__same_changed"])
        self.assertEqual([r["job_id"] for r in stale], ["P__old_removed"])

        # Also verify out-of-manifest Boltz/Chai-1 rows are separated from current fused batch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_root = root / "boltz_out" / "predictions"
            _write_synthetic_boltz_job(pred_root, "EBV_gB__cur1", 0.72)
            _write_synthetic_boltz_job(pred_root, "EBV_gB__old_stale", 0.88)
            mf_p = root / "stage2_manifest.csv"
            pd.DataFrame([{"job_id": "EBV_gB__cur1", "panel": "EBV_gB", "ab_key": "cur1", "input_name": "cur1"}]).to_csv(mf_p, index=False)

            b2_df = parse_boltz_outputs(root / "boltz_out", root / "b2.csv", manifest_csv=mf_p)
            self.assertEqual(list(b2_df["job_id"]), ["EBV_gB__cur1"])
            self.assertTrue((root / "b2_out_of_manifest.csv").exists())

            c1_p = root / "c1.csv"
            pd.DataFrame([
                {"job_id": "EBV_gB__cur1", "panel": "EBV_gB", "ab_key": "cur1", "c1_iptm_best": 0.30},
                {"job_id": "EBV_gB__old_stale", "panel": "EBV_gB", "ab_key": "old_stale", "c1_iptm_best": 0.45},
            ]).to_csv(c1_p, index=False)
            fused = fuse_dual_model_scores(root / "b2.csv", c1_p, root / "fused.csv", manifest_csv=mf_p)
            self.assertEqual(list(fused["job_id"]), ["EBV_gB__cur1"])
            self.assertTrue((root / "fused_out_of_manifest.csv").exists())

    # ---- Finding 04: Remote MSA default OFF, --custom_ag log redaction, OOF scrubbing, .dockerignore ----
    def test_04_privacy_msa_default_off_redaction_and_dockerignore(self):
        di = ROOT / ".dockerignore"
        self.assertTrue(di.exists(), "Missing .dockerignore at repository root")
        di_txt = di.read_text(encoding="utf-8")
        for pat in ("runs/", "checkpoints/*.pt", ".venv", "*.xlsx", "blind_test"):
            self.assertIn(pat, di_txt)

        # Verify cv_oof_predictions excludes raw sequences and private extra columns by default
        raw_df = pd.DataFrame([
            {"name": "001", "vh": "SECRET_VH_SEQ_1", "vl": "SECRET_VL_SEQ_1", "label": "1", "private_note": "PATIENT_X"},
            {"name": "002", "vh": "SECRET_VH_SEQ_2", "vl": "SECRET_VL_SEQ_2", "label": "0", "private_note": "PATIENT_Y"},
        ])
        oof_clean = build_oof_dataframe(raw_df, np.array([1, 0]), np.array([0, 1]), {"zero_shot_dual": np.array([0.8, 0.2])}, include_input_columns=False)
        self.assertEqual(list(oof_clean.columns), ["name", "label", "clonotype_group", "oof_zero_shot_dual"])
        self.assertNotIn("vh", oof_clean.columns)
        self.assertNotIn("private_note", oof_clean.columns)
        oof_full = build_oof_dataframe(raw_df, np.array([1, 0]), np.array([0, 1]), {"zero_shot_dual": np.array([0.8, 0.2])}, include_input_columns=True)
        self.assertIn("vh", oof_full.columns)
        self.assertIn("private_note", oof_full.columns)

        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            r_help = subprocess.run([bash, "scripts/run_pipeline.sh", "--help"], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r_help.returncode, 0)
            self.assertIn("--use_msa_server", r_help.stdout)
            self.assertIn("--no_msa_server", r_help.stdout)

            # Offline dry-run MUST NOT include --use_msa_server and MUST redact --custom_ag secret
            secret = "SECRETPRIVATEANTIGENSEQUENCEZZZ"
            r_def = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--custom_ag", secret,
                    "--out_dir", f"{td}/r1", "--single_sequence_msa", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            self.assertNotIn(secret, r_def.stdout)
            self.assertNotIn(secret, r_def.stderr)
            self.assertNotIn("+ boltz predict " + f"{td}/r1/boltz_yamls" + " --use_msa_server", r_def.stdout)
            boltz_lines = [ln for ln in r_def.stdout.splitlines() if ln.startswith("+ ") and " predict " in ln]
            self.assertTrue(boltz_lines and all("--use_msa_server" not in ln for ln in boltz_lines))

            # Explicit --use_msa_server shows notice and adds flag
            r_msa = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB",
                    "--out_dir", f"{td}/r2", "--use_msa_server", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_msa.returncode, 0, r_msa.stderr)
            self.assertIn("https://api.colabfold.com", r_msa.stdout)
            boltz_lines2 = [ln for ln in r_msa.stdout.splitlines() if ln.startswith("+ ") and " predict " in ln]
            self.assertTrue(boltz_lines2 and any("--use_msa_server" in ln for ln in boltz_lines2))

    # ---- Finding 05: Strict check_release.py matrix (missing manifest / partial / extra / bad hash) ----
    def test_05_check_release_strict_matrix(self):
        def _run_check(repo_dir: Path, lightweight: bool = False) -> subprocess.CompletedProcess:
            cmd = [sys.executable, str(repo_dir / "scripts/check_release.py")]
            if lightweight:
                cmd.append("--allow-missing-checkpoints")
            return subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "scripts").mkdir()
            (repo / "results/figures").mkdir(parents=True)
            (repo / "checkpoints").mkdir()
            shutil.copy(ROOT / "scripts/check_release.py", repo / "scripts/check_release.py")
            for i in range(1, 13):
                (repo / "results/figures" / f"fig{i}_dummy.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")

            fnames = [f"ckpt_{i:02d}.pt" for i in range(13)]
            sums_lines = []
            for fn in fnames:
                payload = f"weights-{fn}".encode("utf-8")
                (repo / "checkpoints" / fn).write_bytes(payload)
                sums_lines.append(f"{hashlib.sha256(payload).hexdigest()}  {fn}")
            sums_p = repo / "checkpoints/SHA256SUMS.txt"
            sums_p.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

            # 1. All 13 valid -> pass both
            self.assertEqual(_run_check(repo, False).returncode, 0)
            self.assertEqual(_run_check(repo, True).returncode, 0)

            # 2. Extra unlisted .pt -> fail both
            extra = repo / "checkpoints/unlisted.pt"
            extra.write_bytes(b"extra")
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertNotEqual(_run_check(repo, True).returncode, 0)
            extra.unlink()

            # 3. 12/13 present (1 missing) -> fail both
            (repo / "checkpoints" / fnames[-1]).unlink()
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertNotEqual(_run_check(repo, True).returncode, 0)

            # 4. 1/13 present -> fail both
            for fn in fnames[1:-1]:
                (repo / "checkpoints" / fn).unlink()
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertNotEqual(_run_check(repo, True).returncode, 0)

            # 5. 0/13 present with manifest -> fail default, pass lightweight
            (repo / "checkpoints" / fnames[0]).unlink()
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertEqual(_run_check(repo, True).returncode, 0)

            # 6. Missing SHA256SUMS.txt -> fail both
            sums_p.unlink()
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertNotEqual(_run_check(repo, True).returncode, 0)

            # 7. 1 wrong hash -> fail both
            sums_p.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
            for fn in fnames:
                (repo / "checkpoints" / fn).write_bytes(f"weights-{fn}".encode("utf-8"))
            (repo / "checkpoints" / fnames[0]).write_bytes(b"corrupted")
            self.assertNotEqual(_run_check(repo, False).returncode, 0)
            self.assertNotEqual(_run_check(repo, True).returncode, 0)

    # ---- Finding 07: Reject fractional/non-binary labels before int cast ----
    def test_07_strict_binary_label_validation(self):
        np.testing.assert_array_equal(validate_binary_labels(["0", "1", "0", "1"], source="t.csv"), [0, 1, 0, 1])
        for bad_vals in (
            [0.8, 1.2, 0, 1],
            ["0.8", "1.2", "0", "1"],
            ["0.0", "1.0"],
            [0, 1, np.nan],
            ["0", "1", ""],
            [True, False],
            [0, 2],
            ["0", "-1"],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_vals!r}") as ctx:
                validate_binary_labels(bad_vals, source="bad_labels.csv")
            self.assertIn("bad_labels.csv", str(ctx.exception))
            self.assertIn("row", str(ctx.exception))

        # Forgetting guard must also reject fractional labels
        with self.assertRaises(ValueError):
            evaluate_forgetting_guard([0.8, 1.2, 0, 1], [0.9, 0.8, 0.2, 0.1], [0.9, 0.8, 0.2, 0.1], val_source="val.csv")

    # ---- Findings 09, 10, 11: Cluster composition counts, subset recomputed rank, Fig 12 sync ----
    def test_09_10_11_grand52_audit_counts_and_fig12_consistency(self):
        audit = json.loads((ROOT / "results/tables/grand52_cluster_bootstrap_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["cohorts"]["C1_24"]["cluster_label_composition"], {"1pos_0neg": 7, "1pos_2neg": 3, "1pos_3neg": 2})
        self.assertEqual(audit["cohorts"]["NEW_28"]["cluster_label_composition"], {"1pos_1neg": 14})
        self.assertEqual(
            audit["cohorts"]["GRAND_52"]["cluster_label_composition"],
            {"1pos_0neg": 7, "1pos_1neg": 14, "1pos_2neg": 3, "1pos_3neg": 2},
        )
        # Re-verify directly from raw merged CSV
        rows = list(csv.DictReader((ROOT / "results/tables/grand52_boltz2_chai1_merged.csv").open(encoding="utf-8")))
        self.assertEqual(len(rows), 52)
        post45 = audit["cohorts"]["GRAND_POST_45"]["antibody_cluster_bootstrap"]["metrics"]
        self.assertAlmostEqual(post45["ens_prank_best"]["auroc"], 0.7206, places=4)
        self.assertAlmostEqual(post45["ens_prank_best_subset_recomputed"]["auroc"], 0.7136, places=4)

        # Finding 06: verify default hybrid audit SHA-256 hashes match checkpoints/SHA256SUMS.txt
        hyb_audit = json.loads((ROOT / "results/tables/v3_default_hybrid_audit.json").read_text(encoding="utf-8"))
        sums = dict(
            (ln.split()[1], ln.split()[0])
            for ln in (ROOT / "checkpoints/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        self.assertEqual(len(hyb_audit["checkpoint_sha256"]), 8)
        for fn, sha in hyb_audit["checkpoint_sha256"].items():
            self.assertEqual(sums.get(fn), sha, f"SHA-256 mismatch for {fn}")
        self.assertAlmostEqual(hyb_audit["splits"]["test_bal"]["default_hybrid_045_055"]["auroc"], 0.6075, places=4)

        # Fig 12 XML + audit sync (no stale 8/11)
        fig12_script = (ROOT / "experiments/26b_plot_fig12_chai1_ensemble.py").read_text(encoding="utf-8")
        self.assertNotIn("8/11", fig12_script)
        self.assertIn("grand52_cluster_bootstrap_audit.json", fig12_script)
        fig12_svg = (ROOT / "results/figures/fig12_boltz2_vs_chai1_ensemble.svg").read_text(encoding="utf-8")
        ET.fromstring(fig12_svg)
        self.assertIn("post_cutoff_oracle4_union=8/12 (66.7%)", fig12_svg)
        self.assertNotIn("8/11", fig12_svg)

    # ---- Finding 12: setup_envs.sh exit codes under default, WITH_CHAI1=1, and failure ----
    def test_12_setup_envs_sh_exit_codes_mocked(self):
        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mock_bin = root / "mock_bin"
            conda_base = root / "fake_conda"
            mock_bin.mkdir()
            (conda_base / "envs/abagscreen_s1/bin").mkdir(parents=True)
            (conda_base / "envs/abagscreen_boltz/bin").mkdir(parents=True)

            # Fake pip and python scripts
            for p in (
                conda_base / "envs/abagscreen_s1/bin/pip",
                conda_base / "envs/abagscreen_boltz/bin/pip",
            ):
                p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                os.chmod(p, 0o755)

            py_mock = conda_base / "envs/abagscreen_boltz/bin/python"
            py_mock.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"$1\" == \"-m\" && \"$2\" == \"venv\" ]]; then\n"
                "  vdir=\"${!#}\"\n"
                "  mkdir -p \"$vdir/bin\"\n"
                "  printf '#!/usr/bin/env bash\\nexit 0\\n' > \"$vdir/bin/pip\"\n"
                "  printf '#!/usr/bin/env bash\\nexit 0\\n' > \"$vdir/bin/python\"\n"
                "  chmod +x \"$vdir/bin/pip\" \"$vdir/bin/python\"\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            os.chmod(py_mock, 0o755)

            conda_mock = mock_bin / "conda"
            conda_mock.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${MOCK_CONDA_FAIL:-0}\" == \"1\" ]]; then exit 1; fi\n"
                f"if [[ \"$1\" == \"info\" && \"$2\" == \"--base\" ]]; then echo \"{conda_base.as_posix()}\"; exit 0; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            os.chmod(conda_mock, 0o755)

            env_base = {**os.environ, "PATH": f"{mock_bin.as_posix()}:{os.environ.get('PATH', '')}", "CHAI1_VENV": (root / "venv_chai1").as_posix()}
            # 1. Default WITH_CHAI1=0 MUST exit 0
            r0 = subprocess.run([bash, "scripts/setup_envs.sh"], cwd=str(ROOT), env={**env_base, "WITH_CHAI1": "0"}, capture_output=True, text=True)
            self.assertEqual(r0.returncode, 0, f"Default setup_envs.sh failed: {r0.stderr}")

            # 2. WITH_CHAI1=1 MUST exit 0
            r1 = subprocess.run([bash, "scripts/setup_envs.sh"], cwd=str(ROOT), env={**env_base, "WITH_CHAI1": "1"}, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, f"WITH_CHAI1=1 setup_envs.sh failed: {r1.stderr}")

            # 3. Mid-script failure MUST exit non-zero
            rf = subprocess.run([bash, "scripts/setup_envs.sh"], cwd=str(ROOT), env={**env_base, "MOCK_CONDA_FAIL": "1"}, capture_output=True, text=True)
            self.assertNotEqual(rf.returncode, 0)

    # ---- Finding 13: Packaged resources parity & execution outside repo root ----
    def test_13_packaged_resources_parity_and_clean_cwd(self):
        pkg_res = ROOT / "src/abagscreen/resources"
        self.assertEqual(
            (pkg_res / "reference_viral_antigens.json").read_bytes(),
            (ROOT / "data/processed/reference_viral_antigens.json").read_bytes(),
        )
        for cif in sorted((ROOT / "templates").glob("*.cif")):
            self.assertEqual((pkg_res / "templates" / cif.name).read_bytes(), cif.read_bytes(), f"Drift in {cif.name}")

        with tempfile.TemporaryDirectory() as td:
            clean = Path(td)
            sample = clean / "sample.csv"
            shutil.copy(ROOT / "examples/sample_antibodies.csv", sample)
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            r_list = subprocess.run(
                [sys.executable, "-m", "abagscreen.predict_v3", "--list_targets"],
                cwd=str(clean), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_list.returncode, 0, r_list.stderr)
            self.assertIn("EBV_gB", r_list.stdout)

            r_emit = subprocess.run(
                [
                    sys.executable, "-m", "abagscreen.predict_v3",
                    "--input", str(sample), "--targets", "EBV_gB", "--skip_stage1",
                    "--emit_boltz_dir", str(clean / "b2"), "--emit_decoy_gfp",
                ],
                cwd=str(clean), env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_emit.returncode, 0, r_emit.stderr)
            self.assertTrue((clean / "stage2_manifest.csv").exists())
            self.assertTrue(any((clean / "b2").glob("DECOY_GFP__*.yaml")))


if __name__ == "__main__":
    unittest.main()
