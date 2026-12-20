"""TDD regression tests for v0.2.4 P1 reproducibility fixes (Items 05-07):
  05: Complete offline Boltz-2 path (--local_msa_dir, --single_sequence_msa, preflight guard)
  06: Order-independent Chai-1 MSA conversion & cache/resume invalidation on source or max_unpaired change
  07: Probe target_seq_sha256 export & load guard preventing custom_ag cross-target misapplication
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen.finetune_fewshot import compute_target_seq_sha256
from abagscreen.predict_v3 import (
    index_local_msa_dir,
    resolve_probe_target_override,
    write_boltz_yaml,
)
from abagscreen.run_chai1 import (
    build_chai1_offload_wrapper,
    compute_chai1_job_digest,
    convert_boltz_csv_to_aligned_pqt,
    prepare_chai1_job_msas,
    seq_sha256_basename,
)

VH_1 = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
VH_2 = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHWVRQAPGQGLEWMGIINPSGGSTSYAQKFQGRVTMTRDTSTSTVYMELSSLRSEDTAVYYCARDLSPQNTALDFWGQGTLVTVSS"
VL_SHARED = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
AG_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
AG_B = "GSDKIITVVQATDSKGELVVNVTGLKPGQTVTLTFVNDAGKTVTVDGTKVTVKGSKTITVVQATDSKGELVVNVTGLKPGQTVTLTFVNDAGK"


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


class TestV024P1Reproducibility(unittest.TestCase):
    # ---- Item 05: Offline local MSA, single-sequence msa: empty, and preflight check ----
    def test_05_offline_local_msa_and_single_sequence_yaml(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            msa_dir = root / "msas"
            msa_dir.mkdir()
            vh_csv = msa_dir / "vh1.csv"
            vl_csv = msa_dir / "vl_shared.csv"
            ag_a3m = msa_dir / "ag_a.a3m"
            vh_csv.write_text(f"key,sequence\n0,{VH_1}\n1,{VH_1}\n", encoding="utf-8")
            vl_csv.write_text(f"key,sequence\n0,{VL_SHARED}\n1,{VL_SHARED}\n", encoding="utf-8")
            ag_a3m.write_text(f">query\n{AG_A}\n>hom1\n{AG_A}\n", encoding="utf-8")

            idx = index_local_msa_dir(msa_dir)
            self.assertIn(VH_1, idx)
            self.assertIn(VL_SHARED, idx)
            self.assertIn(AG_A, idx)

            # 1) Local MSA mode writes resolved paths
            y_loc = root / "local.yaml"
            write_boltz_yaml(
                y_loc, VH_1, VL_SHARED, AG_A,
                msa_map={k: str(v[0]) for k, v in idx.items()},
                msa_mode="local",
            )
            doc_loc = yaml.safe_load(y_loc.read_text(encoding="utf-8"))
            self.assertEqual(len(doc_loc["sequences"]), 3)
            for item in doc_loc["sequences"]:
                self.assertIn("msa", item["protein"])
                self.assertTrue(Path(item["protein"]["msa"]).exists())

            # 2) Strict local mode MUST fail when a chain lacks an MSA
            with self.assertRaises(FileNotFoundError):
                write_boltz_yaml(
                    root / "missing.yaml", VH_2, VL_SHARED, AG_A,
                    msa_map={k: str(v[0]) for k, v in idx.items()},
                    msa_mode="local",
                )

            # 3) Single-sequence offline mode writes explicit `msa: empty`
            y_emp = root / "empty.yaml"
            write_boltz_yaml(y_emp, VH_1, VL_SHARED, AG_A, msa_mode="empty")
            doc_emp = yaml.safe_load(y_emp.read_text(encoding="utf-8"))
            for item in doc_emp["sequences"]:
                self.assertEqual(item["protein"]["msa"], "empty")

            # 4) Hybrid offline: local antigen MSA + --single_sequence_msa fallback for unmatched antibody
            inp = root / "in.csv"
            pd.DataFrame([{"name": "ab2", "vh": VH_2, "vl": VL_SHARED}]).to_csv(inp, index=False)
            r1 = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--custom_ag", AG_A, "--skip_stage1",
                    "--emit_boltz_dir", str(root / "r1/boltz_yamls"),
                    "--local_msa_dir", str(msa_dir), "--single_sequence_msa",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            y_hyb = yaml.safe_load((root / "r1/boltz_yamls/custom_ag__ab2.yaml").read_text(encoding="utf-8"))
            by_id = {x["protein"]["id"]: x["protein"]["msa"] for x in y_hyb["sequences"]}
            self.assertEqual(by_id["A"], "empty")
            self.assertEqual(Path(by_id["B"]).resolve(), vl_csv.resolve())
            self.assertEqual(Path(by_id["C"]).resolve(), ag_a3m.resolve())
            mf1 = pd.read_csv(root / "r1/stage2_manifest.csv", dtype=str)

            # Mutating local MSA file content must invalidate boltz_config_digest
            ag_a3m.write_text(f">query\n{AG_A}\n>hom1\n{AG_A}\n>hom2\n{AG_A}\n", encoding="utf-8")
            r2 = subprocess.run(
                [
                    sys.executable, "src/predict_v3.py",
                    "--input", str(inp), "--custom_ag", AG_A, "--skip_stage1",
                    "--emit_boltz_dir", str(root / "r2/boltz_yamls"),
                    "--local_msa_dir", str(msa_dir), "--single_sequence_msa",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            mf2 = pd.read_csv(root / "r2/stage2_manifest.csv", dtype=str)
            self.assertNotEqual(mf1.loc[0, "boltz_config_digest"], mf2.loc[0, "boltz_config_digest"])

    def test_05_run_pipeline_sh_offline_preflight_guard(self):
        bash = _find_usable_bash()
        if not bash:
            self.skipTest("usable bash not available on PATH")
        with tempfile.TemporaryDirectory() as td:
            # Missing all MSA options (no --use_msa_server, no --local_msa_dir, no --single_sequence_msa) MUST fail early
            r_fail = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB", "--out_dir", f"{td}/bad", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_fail.returncode, 0)
            self.assertIn("--single_sequence_msa", r_fail.stderr + r_fail.stdout)

            # Explicit --single_sequence_msa succeeds offline without --use_msa_server
            r_ok = subprocess.run(
                [
                    bash, "scripts/run_pipeline.sh",
                    "--input", "examples/sample_antibodies.csv",
                    "--targets", "EBV_gB", "--out_dir", f"{td}/ok",
                    "--single_sequence_msa", "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertIn("--single_sequence_msa", r_ok.stdout)
            boltz_lines = [ln for ln in r_ok.stdout.splitlines() if ln.startswith("+ ") and " predict " in ln]
            self.assertTrue(boltz_lines and all("--use_msa_server" not in ln for ln in boltz_lines))

    # ---- Item 06: Order-independent Chai-1 MSA cache & invalidation on source/max_unpaired ----
    def test_06_chai1_msa_cache_order_independent_and_invalidates_on_change(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_msa = root / "boltz_msa"
            b_msa.mkdir()
            # Shared VL_SHARED across two distinct antibodies (VH_1 and VH_2)
            (b_msa / "vh1.csv").write_text(f"key,sequence\n0,{VH_1}\n1,{VH_1}\n-1,{VH_1}\n-1,{VH_1}\n", encoding="utf-8")
            (b_msa / "vh2.csv").write_text(f"key,sequence\n0,{VH_2}\n1,{VH_2}\n-1,{VH_2}\n-1,{VH_2}\n", encoding="utf-8")
            (b_msa / "vl.csv").write_text(f"key,sequence\n0,{VL_SHARED}\n1,{VL_SHARED}\n-1,{VL_SHARED}\n-1,{VL_SHARED}\n", encoding="utf-8")
            (b_msa / "ag_a.csv").write_text(f"key,sequence\n0,{AG_A}\n1,{AG_A}\n-1,{AG_A}\n", encoding="utf-8")

            fdir = root / "fastas"
            fdir.mkdir()
            f1 = fdir / "P1__ab1.fasta"
            f2 = fdir / "P1__ab2.fasta"
            f1.write_text(f">protein|name=VH\n{VH_1}\n>protein|name=VL\n{VL_SHARED}\n>protein|name=Ag0\n{AG_A}\n", encoding="utf-8")
            f2.write_text(f">protein|name=VH\n{VH_2}\n>protein|name=VL\n{VL_SHARED}\n>protein|name=Ag0\n{AG_A}\n", encoding="utf-8")

            # Run forward [f1, f2], reverse [f2, f1], and single [f2]
            m_fwd = prepare_chai1_job_msas(b_msa, root / "c_fwd", [f1, f2], max_unpaired=8192)
            m_rev = prepare_chai1_job_msas(b_msa, root / "c_rev", [f2, f1], max_unpaired=8192)
            m_one = prepare_chai1_job_msas(b_msa, root / "c_one", [f2], max_unpaired=8192)

            vl_name = seq_sha256_basename(VL_SHARED)
            vh1_name = seq_sha256_basename(VH_1)
            vh2_name = seq_sha256_basename(VH_2)

            # In forward run: job 1 VH & VL pairing keys MUST match each other, AND job 2 VH & VL MUST match each other!
            df_j1_vh = pd.read_parquet(m_fwd["P1__ab1"]["msa_dir"] / vh1_name)
            df_j1_vl = pd.read_parquet(m_fwd["P1__ab1"]["msa_dir"] / vl_name)
            df_j2_vh = pd.read_parquet(m_fwd["P1__ab2"]["msa_dir"] / vh2_name)
            df_j2_vl = pd.read_parquet(m_fwd["P1__ab2"]["msa_dir"] / vl_name)
            self.assertEqual(df_j1_vh.iloc[1]["pairing_key"], df_j1_vl.iloc[1]["pairing_key"])
            self.assertEqual(df_j2_vh.iloc[1]["pairing_key"], df_j2_vl.iloc[1]["pairing_key"])
            self.assertNotEqual(df_j1_vl.iloc[1]["pairing_key"], df_j2_vl.iloc[1]["pairing_key"])

            # Forward, reverse, and solo runs MUST yield identical pairing_key and msa_digests for P1__ab2
            df_j2_vl_rev = pd.read_parquet(m_rev["P1__ab2"]["msa_dir"] / vl_name)
            df_j2_vl_one = pd.read_parquet(m_one["P1__ab2"]["msa_dir"] / vl_name)
            self.assertEqual(df_j2_vl["pairing_key"].tolist(), df_j2_vl_rev["pairing_key"].tolist())
            self.assertEqual(df_j2_vl["pairing_key"].tolist(), df_j2_vl_one["pairing_key"].tolist())
            self.assertEqual(m_fwd["P1__ab2"]["msa_digests"], m_rev["P1__ab2"]["msa_digests"])
            self.assertEqual(m_fwd["P1__ab2"]["msa_digests"], m_one["P1__ab2"]["msa_digests"])

            # Changing max_unpaired invalidates both single-file cache and job digest
            p_u2 = convert_boltz_csv_to_aligned_pqt(b_msa / "vh1.csv", root / "single_cache", pair_prefix="p", max_unpaired=2)
            self.assertEqual(len(pd.read_parquet(p_u2)), 4)  # query + 1 paired + 2 unpaired
            p_u1 = convert_boltz_csv_to_aligned_pqt(b_msa / "vh1.csv", root / "single_cache", pair_prefix="p", max_unpaired=1)
            self.assertEqual(len(pd.read_parquet(p_u1)), 3)  # MUST regenerate, not return stale 4-row cache!

            recs2 = [("protein|name=VH", VH_2), ("protein|name=VL", VL_SHARED), ("protein|name=Ag0", AG_A)]
            d_u8192 = compute_chai1_job_digest(recs2, 3, 75, 4, 42, False, False, max_unpaired=8192, msa_digests=m_fwd["P1__ab2"]["msa_digests"])
            d_u1 = compute_chai1_job_digest(recs2, 3, 75, 4, 42, False, False, max_unpaired=1, msa_digests=m_fwd["P1__ab2"]["msa_digests"])
            self.assertNotEqual(d_u8192, d_u1)

            # Mutating source CSV invalidates msa_digests and job digest
            (b_msa / "vl.csv").write_text(f"key,sequence\n0,{VL_SHARED}\n1,{VL_SHARED}\n2,{VL_SHARED}\n", encoding="utf-8")
            m_mut = prepare_chai1_job_msas(b_msa, root / "c_fwd", [f1, f2], max_unpaired=8192)
            self.assertNotEqual(m_fwd["P1__ab2"]["msa_digests"], m_mut["P1__ab2"]["msa_digests"])
            d_mut = compute_chai1_job_digest(recs2, 3, 75, 4, 42, False, False, max_unpaired=8192, msa_digests=m_mut["P1__ab2"]["msa_digests"])
            self.assertNotEqual(d_u8192, d_mut)

    def test_06b_chai1_offload_wrapper_works_with_jit_module_base(self):
        """Regression: chai_lab==0.6.1 ModuleWrapper stores `jit_module` (not `module`)."""
        class _DummyJit:
            def __init__(self):
                self.device = "cpu"
                self.history = []

            def to(self, dev):
                self.device = str(dev)
                self.history.append(self.device)
                return self

            def forward_1536(self, x):
                assert self.device == "cuda:0", f"Expected cuda:0 during forward, got {self.device}"
                return x * 2

        class _FakeModuleWrapper:
            def __init__(self, jit_module):
                self.jit_module = jit_module

            def forward(self, crop_size, *, move_to_device=None, **kw):
                return getattr(self.jit_module, f"forward_{crop_size}")(**kw)

        mod = _DummyJit()
        cleared = []
        wrap = build_chai1_offload_wrapper(_FakeModuleWrapper, mod, "cuda:0", empty_cache_fn=lambda: cleared.append(1))
        self.assertFalse(hasattr(wrap, "module"))
        out = wrap.forward(1536, move_to_device="cuda:0", x=21)
        self.assertEqual(out, 42)
        self.assertEqual(mod.device, "cpu")
        self.assertEqual(mod.history, ["cuda:0", "cpu"])
        self.assertEqual(len(cleared), 1)

    # ---- Item 07: Prevent custom probe misapplication across targets ----
    def test_07_probe_target_seq_sha256_prevents_custom_ag_mismatch(self):
        sha_a = compute_target_seq_sha256(AG_A)
        sha_b = compute_target_seq_sha256(AG_B)
        self.assertEqual(sha_a, hashlib.sha256(AG_A.encode("utf-8")).hexdigest())
        self.assertNotEqual(sha_a, sha_b)

        probe_a = {"target": "custom_ag", "target_seq_sha256": sha_a}
        # Matching custom_ag sequence -> overrides ranking
        ov_ok, warns_ok = resolve_probe_target_override(probe_a, {"custom_ag": AG_A})
        self.assertEqual(ov_ok, {"custom_ag": "probe_custom_ag"})
        self.assertEqual(warns_ok, [])

        # Different custom_ag sequence (target B) -> MUST NOT override ranking!
        ov_bad, warns_bad = resolve_probe_target_override(probe_a, {"custom_ag": AG_B})
        self.assertEqual(ov_bad, {})
        self.assertTrue(any("mismatch" in w.lower() for w in warns_bad))

        # Legacy probe WITHOUT target_seq_sha256:
        #   - For custom_ag: MUST NOT silently override ranking (unless force_probe_target=True)
        legacy_custom = {"target": "custom_ag"}
        ov_lc, warns_lc = resolve_probe_target_override(legacy_custom, {"custom_ag": AG_B})
        self.assertEqual(ov_lc, {})
        self.assertTrue(any("target_seq_sha256" in w for w in warns_lc))

        ov_lc_force, _ = resolve_probe_target_override(legacy_custom, {"custom_ag": AG_B}, force_probe_target=True)
        self.assertEqual(ov_lc_force, {"custom_ag": "probe_custom_ag"})

        #   - For named built-in target (backward compat with v0.2.3 saved probes): warns clearly & overrides
        legacy_named = {"target": "EBV_gH_gL_gp42"}
        ov_ln, warns_ln = resolve_probe_target_override(legacy_named, {"EBV_gH_gL_gp42": AG_A})
        self.assertEqual(ov_ln, {"EBV_gH_gL_gp42": "probe_EBV_gH_gL_gp42"})
        self.assertTrue(any("target_seq_sha256" in w for w in warns_ln))


if __name__ == "__main__":
    unittest.main()
