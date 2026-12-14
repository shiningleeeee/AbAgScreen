"""
Offline antibody-cluster bootstrap & Top-1 vs oracle-4 epitope audit on GRAND_52.

Addresses within-antibody correlation in paired bootstrap: the 7 panels in GRAND_52 are
each positive/negative balanced (26 pos / 26 neg total), while the 26 unique `ab_key`
clusters contribute 1 to 4 rows each (7 x 1pos/0neg, 14 x 1pos/1neg [all in NEW_28],
3 x 1pos/2neg, 2 x 1pos/3neg). Preserves all historical outputs untouched and writes
the audit table to:
  results/tables/grand52_cluster_bootstrap_audit.json

Uses only Python standard library + NumPy so it runs without GPU or heavy dependencies.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Exact average-tie ranks matching scipy.stats.rankdata(method='average')."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def roc_auc_exact(y: np.ndarray, s: np.ndarray) -> float:
    y_arr = np.asarray(y, dtype=np.int32)
    n_pos = int(y_arr.sum())
    n_neg = len(y_arr) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata_average(s)
    return float((r[y_arr == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def norm_rank(x: np.ndarray) -> np.ndarray:
    return np.round((rankdata_average(x) - 0.5) / len(x), 10)


def panel_norm_rank(panels: list[str], vals: np.ndarray) -> np.ndarray:
    """Compute within-panel normalized ranks strictly over the retained subset rows."""
    out = np.empty(len(vals), dtype=np.float64)
    by_p: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(panels):
        by_p[p].append(i)
    for idxs in by_p.values():
        arr_idx = np.asarray(idxs, dtype=np.int32)
        out[arr_idx] = norm_rank(vals[arr_idx])
    return out


def summarize_cluster_composition(y: np.ndarray, clusters: list[str]) -> dict[str, int]:
    """Count unique clusters by (n_pos, n_neg) label composition (e.g. '1pos_1neg')."""
    by_c: dict[str, list[int]] = defaultdict(list)
    for lbl, cl in zip(y.tolist(), clusters):
        by_c[cl].append(int(lbl))
    cnt = Counter((sum(v), len(v) - sum(v)) for v in by_c.values())
    return {f"{p}pos_{n}neg": int(c) for (p, n), c in sorted(cnt.items())}


def paired_cluster_bootstrap(
    y: np.ndarray,
    clusters: list[str],
    base_s: np.ndarray,
    cand_dict: dict[str, np.ndarray],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Cluster paired bootstrap resampling unique antibody clusters with replacement.

    All rows belonging to a sampled cluster are kept together, and the exact same
    cluster draw sequence is reused across all models for paired ΔAUROC estimation.
    Single-class bootstrap replicates are skipped and explicitly counted.
    """
    y_arr = np.asarray(y, dtype=np.int32)
    base_arr = np.asarray(base_s, dtype=np.float64)
    cl_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        cl_to_idx[c].append(i)
    uniq_clusters = sorted(cl_to_idx.keys())
    cl_arrays = [np.asarray(cl_to_idx[c], dtype=np.int32) for c in uniq_clusters]
    k = len(cl_arrays)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))

    idx_list = [np.concatenate([cl_arrays[c] for c in row]) for row in draws]
    a_base_pt = roc_auc_exact(y_arr, base_arr)
    a_base_b = np.array([roc_auc_exact(y_arr[ix], base_arr[ix]) for ix in idx_list], dtype=np.float64)
    n_single_class = int(np.isnan(a_base_b).sum())

    metrics = {}
    for name, s in cand_dict.items():
        s_arr = np.asarray(s, dtype=np.float64)
        pt = roc_auc_exact(y_arr, s_arr)
        ab = np.array([roc_auc_exact(y_arr[ix], s_arr[ix]) for ix in idx_list], dtype=np.float64)
        ok = ~np.isnan(ab) & ~np.isnan(a_base_b)
        diff = ab[ok] - a_base_b[ok]
        p = 1.0 if np.allclose(diff, 0.0) else float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
        metrics[name] = {
            "auroc": round(pt, 4),
            "ci_lo": round(float(np.percentile(ab[ok], 2.5)), 4),
            "ci_hi": round(float(np.percentile(ab[ok], 97.5)), 4),
            "delta_vs_b2": round(pt - a_base_pt, 4),
            "delta_ci_lo": round(float(np.percentile(diff, 2.5)), 4),
            "delta_ci_hi": round(float(np.percentile(diff, 97.5)), 4),
            "p_two_sided": round(p, 4),
            "n_valid_replicates": int(ok.sum()),
        }
    return {
        "n_rows": int(len(y_arr)),
        "n_pos": int(y_arr.sum()),
        "n_neg": int(len(y_arr) - y_arr.sum()),
        "n_clusters": k,
        "n_boot_requested": n_boot,
        "n_single_class_dropped": n_single_class,
        "seed": seed,
        "metrics": metrics,
    }


def paired_row_bootstrap(
    y: np.ndarray,
    base_s: np.ndarray,
    cand_dict: dict[str, np.ndarray],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Row-level paired bootstrap (matching historical 25b_dual_model_bootstrap.py) for comparison."""
    y_arr = np.asarray(y, dtype=np.int32)
    base_arr = np.asarray(base_s, dtype=np.float64)
    n = len(y_arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    a_base_pt = roc_auc_exact(y_arr, base_arr)
    a_base_b = np.array([roc_auc_exact(y_arr[ix], base_arr[ix]) for ix in idx], dtype=np.float64)
    out = {}
    for name, s in cand_dict.items():
        s_arr = np.asarray(s, dtype=np.float64)
        pt = roc_auc_exact(y_arr, s_arr)
        ab = np.array([roc_auc_exact(y_arr[ix], s_arr[ix]) for ix in idx], dtype=np.float64)
        ok = ~np.isnan(ab) & ~np.isnan(a_base_b)
        diff = ab[ok] - a_base_b[ok]
        p = 1.0 if np.allclose(diff, 0.0) else float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
        out[name] = {
            "auroc": round(pt, 4),
            "ci_lo": round(float(np.percentile(ab[ok], 2.5)), 4),
            "ci_hi": round(float(np.percentile(ab[ok], 97.5)), 4),
            "delta_vs_b2": round(pt - a_base_pt, 4),
            "delta_ci_lo": round(float(np.percentile(diff, 2.5)), 4),
            "delta_ci_hi": round(float(np.percentile(diff, 97.5)), 4),
            "p_two_sided": round(p, 4),
            "n_valid_replicates": int(ok.sum()),
        }
    return out


def summarize_epitopes(ep_csv: Path) -> dict:
    rows = list(csv.DictReader(ep_csv.open(encoding="utf-8")))

    def _subset_stats(sub: list[dict]) -> dict:
        n = len(sub)
        b2_top1 = [float(r["b2_ep_best"]) for r in sub]
        b2_or4 = [float(r["b2_ep_oracle4"]) for r in sub]
        c1_top1 = [float(r["c1_ep_best"]) for r in sub]
        c1_or4 = [float(r["c1_ep_oracle4"]) for r in sub]
        u_top1 = [max(a, b) for a, b in zip(b2_top1, c1_top1)]
        u_or4 = [max(a, b) for a, b in zip(b2_or4, c1_or4)]

        def _hit(vals, thr):
            k = sum(v >= thr for v in vals)
            return {"count": k, "total": n, "pct": round(100.0 * k / max(1, n), 1)}

        return {
            "n_pdb_positives": n,
            "top1_f1_ge_040": {"boltz2": _hit(b2_top1, 0.40), "chai1": _hit(c1_top1, 0.40), "dual_union_top1": _hit(u_top1, 0.40)},
            "top1_f1_ge_030": {"boltz2": _hit(b2_top1, 0.30), "chai1": _hit(c1_top1, 0.30), "dual_union_top1": _hit(u_top1, 0.30)},
            "oracle4_f1_ge_040": {"boltz2": _hit(b2_or4, 0.40), "chai1": _hit(c1_or4, 0.40), "dual_union_oracle4": _hit(u_or4, 0.40)},
            "oracle4_f1_ge_030": {"boltz2": _hit(b2_or4, 0.30), "chai1": _hit(c1_or4, 0.30), "dual_union_oracle4": _hit(u_or4, 0.30)},
        }

    post = [r for r in rows if not r["cutoff_status"].startswith("pre_")]
    return {"all_19_pdb_positives": _subset_stats(rows), "post_cutoff_2024_2026": _subset_stats(post)}


def main() -> None:
    merged_csv = ROOT / "results/tables/grand52_boltz2_chai1_merged.csv"
    ep_csv = ROOT / "results/tables/grand52_epitope_head_to_head.csv"
    out_json = ROOT / "results/tables/grand52_cluster_bootstrap_audit.json"

    rows = list(csv.DictReader(merged_csv.open(encoding="utf-8")))
    subsets = {
        "C1_24": [r for r in rows if r["cohort"] == "C1_24"],
        "NEW_28": [r for r in rows if r["cohort"] == "NEW_28"],
        "GRAND_52": rows,
        "GRAND_POST_45": [r for r in rows if not r["cutoff_status"].startswith("pre_")],
        "NEW_POST_23": [r for r in rows if r["cohort"] == "NEW_28" and not r["cutoff_status"].startswith("pre_")],
    }

    audit = {
        "source_table": "results/tables/grand52_boltz2_chai1_merged.csv",
        "cluster_unit": "ab_key",
        "n_boot": 10000,
        "seed": 42,
        "note": (
            "All 7 viral panels in GRAND_52 are individually positive/negative balanced (26 pos / 26 neg total), "
            "while the 26 unique ab_key clusters contain 1 to 4 rows each: 7 clusters with 1 pos / 0 neg, "
            "14 with 1 pos / 1 neg (all in NEW_28), 3 with 1 pos / 2 neg, and 2 with 1 pos / 3 neg. "
            "Antibody-cluster bootstrap resamples unique ab_key clusters with replacement and retains all rows "
            "per cluster (allowing variable cluster sizes). Because panels also share target antigens, "
            "leave-one-panel-out sensitivity is reported alongside cluster bootstrap. For post-cutoff subsets, "
            "both fixed full-panel ranks (`ens_prank_best`) and ranks recomputed strictly within the retained "
            "subset (`ens_prank_best_subset_recomputed`) are reported."
        ),
        "cohorts": {},
        "leave_one_panel_out_grand52": {},
        "epitope_top1_vs_oracle4": summarize_epitopes(ep_csv),
    }

    print("=== Antibody-Cluster Bootstrap (10,000x, cluster=ab_key) vs Row Bootstrap ===")
    for sname, sub in subsets.items():
        y = np.array([int(r["label"]) for r in sub], dtype=np.int32)
        clusters = [r["ab_key"] for r in sub]
        panels = [r["panel"] for r in sub]
        b2_best = np.array([float(r["iptm_best"]) for r in sub])
        b2_mean = np.array([float(r["iptm_mean"]) for r in sub])
        c1_best = np.array([float(r["c1_iptm_best"]) for r in sub])
        c1_mean = np.array([float(r["c1_iptm_mean"]) for r in sub])
        prank_best = np.array([float(r["ens_prank_best"]) for r in sub])
        prank_mean = np.array([float(r["ens_prank_mean"]) for r in sub])
        prank_best_recomp = 0.5 * (panel_norm_rank(panels, b2_best) + panel_norm_rank(panels, c1_best))
        prank_mean_recomp = 0.5 * (panel_norm_rank(panels, b2_mean) + panel_norm_rank(panels, c1_mean))
        pooled_rank_best = 0.5 * (norm_rank(b2_best) + norm_rank(c1_best))

        cands = {
            "b2_iptm_best": b2_best,
            "b2_iptm_mean": b2_mean,
            "c1_iptm_best": c1_best,
            "c1_iptm_mean": c1_mean,
            "ens_prank_best": prank_best,
            "ens_prank_mean": prank_mean,
            "ens_prank_best_subset_recomputed": prank_best_recomp,
            "ens_prank_mean_subset_recomputed": prank_mean_recomp,
            "ens_pooled_rank_best": pooled_rank_best,
        }
        cl_res = paired_cluster_bootstrap(y, clusters, b2_best, cands, n_boot=10000, seed=42)
        rw_res = paired_row_bootstrap(y, b2_best, cands, n_boot=10000, seed=42)
        comp = summarize_cluster_composition(y, clusters)
        audit["cohorts"][sname] = {
            "cluster_label_composition": comp,
            "rank_scope_note": (
                "ens_prank_best uses fixed full-panel ranks computed on all 52 rows before subsetting; "
                "ens_prank_best_subset_recomputed recomputes within-panel ranks strictly inside this subset."
            ),
            "antibody_cluster_bootstrap": cl_res,
            "row_bootstrap_reference": rw_res,
        }

        print(
            f"\n[{sname}] n={cl_res['n_rows']} (pos={cl_res['n_pos']}, unique_ab_clusters={cl_res['n_clusters']}, "
            f"composition={comp}, single_class_dropped={cl_res['n_single_class_dropped']})"
        )
        for mk in ("b2_iptm_best", "c1_iptm_best", "ens_prank_best", "ens_prank_best_subset_recomputed", "ens_pooled_rank_best"):
            c_m = cl_res["metrics"][mk]
            r_m = rw_res[mk]
            print(
                f"  {mk:22s}: AUROC={c_m['auroc']:.4f} | "
                f"cluster95=[{c_m['ci_lo']:.3f},{c_m['ci_hi']:.3f}] d={c_m['delta_vs_b2']:+.4f} "
                f"dCI=[{c_m['delta_ci_lo']:+.3f},{c_m['delta_ci_hi']:+.3f}] p_cl={c_m['p_two_sided']:.4f} | "
                f"row95=[{r_m['ci_lo']:.3f},{r_m['ci_hi']:.3f}] p_row={r_m['p_two_sided']:.4f}"
            )

    # Leave-one-panel-out sensitivity on GRAND_52 (checks antigen/panel cross-clustering sensitivity)
    panels = sorted({r["panel"] for r in rows})
    print("\n=== Leave-One-Panel-Out Sensitivity (GRAND_52) ===")
    for drop_p in panels:
        sub = [r for r in rows if r["panel"] != drop_p]
        y = np.array([int(r["label"]) for r in sub], dtype=np.int32)
        b2 = roc_auc_exact(y, np.array([float(r["iptm_best"]) for r in sub]))
        c1 = roc_auc_exact(y, np.array([float(r["c1_iptm_best"]) for r in sub]))
        pr = roc_auc_exact(y, np.array([float(r["ens_prank_best"]) for r in sub]))
        audit["leave_one_panel_out_grand52"][f"drop_{drop_p}"] = {
            "n": len(sub), "b2_iptm_best": round(b2, 4), "c1_iptm_best": round(c1, 4),
            "ens_prank_best": round(pr, 4), "delta_prank_vs_b2": round(pr - b2, 4),
        }
        print(f"  drop {drop_p:15s} (n={len(sub):2d}): B2={b2:.4f} | C1={c1:.4f} | dual_prank={pr:.4f} (d={pr-b2:+.4f})")

    ep = audit["epitope_top1_vs_oracle4"]
    print("\n=== 3D <5A Epitope Recovery: Top-1 vs Oracle-4 (Protein-Only) ===")
    for k_sub, st in ep.items():
        t40 = st["top1_f1_ge_040"]
        o40 = st["oracle4_f1_ge_040"]
        t30 = st["top1_f1_ge_030"]
        print(
            f"  {k_sub:26s} | Top-1 F1>=0.40: B2={t40['boltz2']['count']}/{t40['boltz2']['total']}, "
            f"C1={t40['chai1']['count']}/{t40['chai1']['total']}, union={t40['dual_union_top1']['count']}/{t40['dual_union_top1']['total']} | "
            f"Top-1 F1>=0.30: B2={t30['boltz2']['count']}/{t30['boltz2']['total']}, C1={t30['chai1']['count']}/{t30['chai1']['total']}, union={t30['dual_union_top1']['count']}/{t30['dual_union_top1']['total']} | "
            f"Oracle-4 F1>=0.40: B2={o40['boltz2']['count']}/{o40['boltz2']['total']}, C1={o40['chai1']['count']}/{o40['chai1']['total']}, union={o40['dual_union_oracle4']['count']}/{o40['dual_union_oracle4']['total']}"
        )

    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nSaved audit -> {out_json}")


if __name__ == "__main__":
    main()
