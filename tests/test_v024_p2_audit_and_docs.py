"""TDD regression tests for v0.2.4 P2 evaluation audit & documentation sync (Items 08-11)."""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abagscreen.predict_v3 import panel_rank_blend_50_50


class TestV024P2AuditAndDocs(unittest.TestCase):
    def test_08_09_10_shared_rounding_ab_exclusion_and_funnel_audit(self):
        # 1) Shared panel-rank blend helper reproduces exact 0.6820 (never 0.6812 from float noise)
        df52 = pd.read_csv(ROOT / "results/tables/grand52_boltz2_chai1_merged.csv")
        blended = panel_rank_blend_50_50(df52["panel"].tolist(), df52["iptm_best"].to_numpy(float), df52["c1_iptm_best"].to_numpy(float))
        np.testing.assert_allclose(blended, df52["ens_prank_best"].to_numpy(float), atol=1e-8)

        spec = importlib.util.spec_from_file_location("audit27", ROOT / "experiments/27_cluster_bootstrap_audit.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertAlmostEqual(mod.roc_auc_exact(df52["label"].to_numpy(int), blended), 0.6820, places=4)

        # 2) Verify updated grand52_cluster_bootstrap_audit.json covers Items 08, 09, 10
        audit = json.loads((ROOT / "results/tables/grand52_cluster_bootstrap_audit.json").read_text(encoding="utf-8"))

        # Item 08: C1_24 50%-budget Stage-1 funnel recall
        funnel = audit["stage1_budgeted_recall_c1_24"]
        self.assertEqual(funnel["total_kept_positives"], 7)
        self.assertEqual(funnel["total_positives"], 12)
        self.assertAlmostEqual(funnel["recall"], 7.0 / 12.0, places=4)
        self.assertAlmostEqual(funnel["stratified_random_expected"], 6.0, places=4)
        self.assertEqual(len(funnel["per_positive_trace"]), 12)

        # Item 09: Both row-level AND ab_key-level pre-cutoff exclusion cohorts present
        self.assertIn("NEW_POST_23", audit["cohorts"])
        self.assertIn("NEW_POST_18_AB_EXCL", audit["cohorts"])
        self.assertIn("GRAND_POST_40_AB_EXCL", audit["cohorts"])
        n18 = audit["cohorts"]["NEW_POST_18_AB_EXCL"]
        self.assertEqual(n18["pre_cutoff_ab_residual"], 0)
        self.assertEqual(n18["antibody_cluster_bootstrap"]["n_rows"], 18)
        self.assertEqual(n18["antibody_cluster_bootstrap"]["n_pos"], 9)
        self.assertEqual(n18["antibody_cluster_bootstrap"]["n_neg"], 9)
        self.assertEqual(n18["antibody_cluster_bootstrap"]["n_clusters"], 9)
        m18 = n18["antibody_cluster_bootstrap"]["metrics"]
        self.assertAlmostEqual(m18["b2_iptm_best"]["auroc"], 0.6914, places=4)
        self.assertAlmostEqual(m18["c1_iptm_best"]["auroc"], 0.7284, places=4)
        self.assertAlmostEqual(m18["ens_prank_best_subset_recomputed"]["auroc"], 0.7901, places=4)

        # Item 10: Single-model panel-rank baseline + exact tie rounding on GRAND_52
        g52 = audit["cohorts"]["GRAND_52"]
        m52 = g52["antibody_cluster_bootstrap"]["metrics"]
        self.assertAlmostEqual(m52["b2_iptm_best"]["auroc"], 0.6509, places=4)
        self.assertAlmostEqual(m52["b2_panel_rank_best"]["auroc"], 0.6598, places=4)
        self.assertAlmostEqual(m52["ens_prank_best_subset_recomputed"]["auroc"], 0.6820, places=4)
        vs_pr = g52["antibody_cluster_bootstrap_vs_b2_panel_rank"]["metrics"]["ens_prank_best"]
        self.assertAlmostEqual(vs_pr["delta_vs_base"], 0.0222, places=4)

    def test_11_docs_license_and_fewshot_table_sync(self):
        # Anonymized 13-cohort few-shot summary table exists & preserves privacy
        fs_p = ROOT / "results/tables/fewshot_13cohort_summary.csv"
        self.assertTrue(fs_p.exists())
        fs_txt = fs_p.read_text(encoding="utf-8")
        self.assertNotIn("wetlab", fs_txt.lower())
        fs_df = pd.read_csv(fs_p)
        self.assertEqual(len(fs_df), 13)
        multi12 = fs_df[fs_df["cohort_group"] != "single_scaffold"]
        self.assertEqual(len(multi12), 12)
        self.assertAlmostEqual(float(multi12["full_std_auroc"].mean()), 0.6697, places=4)
        self.assertAlmostEqual(float(multi12["adaptive_dual_proto_auroc"].mean()), 0.7121, places=4)
        worst_drop = float((fs_df["adaptive_dual_proto_auroc"] - fs_df["full_std_auroc"]).min())
        self.assertAlmostEqual(worst_drop, -0.0133, places=3)

        # Both READMEs: IgBert MIT license, subshell sha256sum, no loose Pareto phrasing, offline & target-chain docs
        for fn in ("README.md", "README_zh.md"):
            txt = (ROOT / fn).read_text(encoding="utf-8")
            self.assertNotIn("IgBert Apache-2.0", txt)
            self.assertNotIn("`Exscientia/IgBert`) — Apache-2.0", txt)
            self.assertIn("(cd checkpoints && sha256sum -c SHA256SUMS.txt)", txt)
            self.assertNotIn("Pareto non-regression", txt)
            self.assertNotIn("Pareto 非退化", txt)
            self.assertIn("--score_ag_chains", txt)
            self.assertIn("--local_msa_dir", txt)
            self.assertIn("--single_sequence_msa", txt)
            self.assertIn("0.6697", txt)
            self.assertIn("0.7121", txt)
            self.assertIn("0.013", txt)


if __name__ == "__main__":
    unittest.main()
