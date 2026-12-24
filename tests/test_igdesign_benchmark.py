"""Check the reported aggregate IgDesign results without running inference."""

import csv
import unittest
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PANELS = ("ACVR2B", "C5", "TNFRSF9", "IL36R", "FXI")
METHODS = ("S", "B", "E", "SB", "SE", "BE", "SBE")
BUDGET = ("N", "positives", "M", "positives_in_M", "K")
CHANGES = ("slots_changed_vs_SB", "positives_added_vs_SB", "positives_removed_vs_SB")


def load_results():
    with (ROOT / "results/tables/igdesign_reranking.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row.pop("panel"), row.pop("method")
            yield key, {k: float(v) if k == "auroc" else int(v) for k, v in row.items()}


class TestIgDesignBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = list(load_results())
        cls.rows = dict(cls.entries)

    def test_panel_budgets_and_paired_changes(self):
        self.assertEqual(len(self.entries), 35)
        self.assertEqual(set(self.rows), {(p, m) for p in PANELS for m in METHODS})
        for (panel, method), row in self.entries:
            with self.subTest(panel=panel, method=method):
                sb = self.rows[panel, "SB"]
                self.assertEqual([row[k] for k in BUDGET], [sb[k] for k in BUDGET])
                n, positives, m, kept, k = (row[key] for key in BUDGET)
                self.assertEqual((m, k), ((n + 1) // 2, (n + 4) // 5))
                self.assertTrue(0 <= kept <= m and 0 <= positives - kept <= n - m)
                self.assertTrue(max(0, k - m + kept) <= row["tie_min"] <= row["hits"])
                self.assertTrue(row["hits"] <= row["tie_max"] <= min(k, kept))
                self.assertTrue(0 <= row["auroc"] <= 1)
                changed, added, removed = (row[key] for key in CHANGES)
                self.assertTrue(0 <= changed <= min(k, m - k))
                self.assertTrue(0 <= added <= min(changed, kept - sb["hits"]))
                self.assertTrue(0 <= removed <= min(changed, sb["hits"]))
                self.assertTrue(0 <= sb["hits"] - removed <= k - changed)
                self.assertEqual(row["hits"] - sb["hits"], added - removed)
                if method == "SB":
                    self.assertEqual(changed, 0)

    def test_report_tables(self):
        reports = []
        for suffix in ("", "_zh"):
            path = ROOT / "docs" / f"IGDESIGN_BENCHMARK{suffix}.md"
            lines = path.read_text(encoding="utf-8").replace("**", "").replace("−", "-").splitlines()
            reports.append({line for line in lines if line.startswith("| ")})

        def check_row(label, *cells):
            expected = "| " + " | ".join(map(str, (label, *cells))) + " |"
            for report in reports:
                self.assertIn(expected, report)

        totals = []
        for p in PANELS:
            sb, sbe = self.rows[p, "SB"], self.rows[p, "SBE"]
            net = sbe["hits"] - sb["hits"]
            cells = [sbe["N"], sbe["M"], sbe["K"], sb["hits"], sbe["hits"]]
            cells.extend(sbe[key] for key in CHANGES)
            check_row(p, *cells, f"{net:+d}")
            totals.append([*cells, net])
        total = list(map(sum, zip(*totals)))
        self.assertEqual(total, [556, 279, 113, 55, 61, 21, 11, 5, 6])
        for label, report in zip(("Total", "合计"), reports):
            cells = [label, *map(str, total[:-1]), f"{total[-1]:+d}"]
            self.assertIn("| " + " | ".join(cells) + " |", report)
        self.assertEqual([sum(self.rows[p, "SB"][key] for p in PANELS) for key in BUDGET],
                         [556, 128, 279, 86, 113])

        for method in METHODS:
            rows = [self.rows[p, method] for p in PANELS]
            hits = sum(row["hits"] for row in rows)
            auc = mean(row["auroc"] for row in rows)
            lo, hi = (sum(row[key] for row in rows) for key in ("tie_min", "tie_max"))
            check_row(method, hits, f"{hits / 113:.2%}", f"{auc:.4f}", f"{lo}–{hi}")
