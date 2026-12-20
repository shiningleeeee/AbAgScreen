"""
Clonotype-grouped few-shot adaptation CLI for Stage-1 models.

Given a labeled CSV (columns: vh, vl, label [0/1]; optional name), runs clonotype-grouped
(VH >=85% identity) cross-validation comparing:
  1) zero_shot_dual      : base v3_dual_cdr_exp ensemble
  2) proto_max_cos       : nearest-positive cosine similarity on frozen paired IgBert + ESM-2 features
  3) adaptive_dual_proto : sample-size-adaptive dual-view linear (Full+CDR SoftStd) + multi-epitope
                           LSE cosine prototype ensemble (recommended Pareto-validated probe)
  4) l2_linear_probe     : L2-regularized logistic regression (C in {0.005, 0.02, 0.1})
  5) l2sp_head_ft        : strict head-only fine-tuning (ab_net.6 + scale + bias) with BCE + L2-SP
                           anchor regularization toward pretrained weights (no historical sample replay)

Safeguards:
  - Warns when n_pos < 5 and refuses to export neural weights below that threshold.
  - Optional independent general validation guard via `--val_csv` + `--max_forgetting` (default 0.015).
    Do NOT pass final held-out test sets (e.g., TestC3) to `--val_csv`; use an independent general
    validation set (e.g., val_bal). If `--val_csv` is omitted, forgetting guard status is explicitly
    recorded as `not_run_no_val_set` (never marked passed), and `--require_forgetting_guard` blocks export.
  - Exported models (`.pt` checkpoints or `.pkl` linear probes) include explicit metadata and can be
    loaded in `src/predict_v3.py` via `--custom_dual_dir` or `--custom_probe_pkl`.

Example:
  python src/finetune_fewshot.py \
    --input my_target_elisa.csv --target EBV_EBNA1_380_641 \
    --val_csv general_val_pairs.csv --max_forgetting 0.015 \
    --out_dir checkpoints/custom_ebna1 --save_best
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .features import annotate_cdr_approx, apply_optional_fr4_repair
    from .fewshot_probes import AdaptiveDualProtoProbe
    from .predict_v3 import (
        clean_seq,
        embed_esm2,
        embed_paired_igbert,
        resolve_ref_json,
        validate_antibody_dataframe,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from features import annotate_cdr_approx, apply_optional_fr4_repair
    from fewshot_probes import AdaptiveDualProtoProbe
    from predict_v3 import (
        clean_seq,
        embed_esm2,
        embed_paired_igbert,
        resolve_ref_json,
        validate_antibody_dataframe,
    )

FEATURE_SPEC_V3 = "paired_igbert_esm2_v3"
HEAD_PARAM_NAMES = ("ab_net.6.weight", "ab_net.6.bias", "scale", "bias")


def compute_target_seq_sha256(ag_str: str) -> str:
    """Compute canonical SHA-256 digest of a cleaned '|'-joined antigen sequence string."""
    cleaned = "|".join(clean_seq(c) for c in str(ag_str).split("|") if str(c).strip())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def validate_binary_labels(values, source: str = "input", allow_numeric_exact_float: bool = False) -> np.ndarray:
    """Strictly validate binary {0, 1} labels BEFORE casting to int.

    Rejects missing/NaN values, booleans, fractional values (e.g. 0.8, 1.2), and out-of-range
    values, reporting the source file, 0-based row index, and offending value.
    """
    out: list[int] = []
    for idx, raw in enumerate(values):
        if raw is None or isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"Invalid label in {source} at row {idx}: {raw!r} (expected exact binary 0 or 1, not {type(raw).__name__})."
            )
        if isinstance(raw, str):
            s = raw.strip()
            if s == "":
                raise ValueError(f"Missing/empty label in {source} at row {idx}.")
            if s not in ("0", "1"):
                raise ValueError(
                    f"Invalid label in {source} at row {idx}: {raw!r} (must be exact binary '0' or '1', no decimals or text)."
                )
            out.append(int(s))
            continue
        try:
            is_na = bool(pd.isna(raw))
        except Exception:
            is_na = False
        if is_na:
            raise ValueError(f"Missing/NaN label in {source} at row {idx}.")
        if isinstance(raw, (int, np.integer)):
            iv = int(raw)
            if iv not in (0, 1):
                raise ValueError(f"Out-of-range label in {source} at row {idx}: {raw!r} (expected 0 or 1).")
            out.append(iv)
            continue
        if isinstance(raw, (float, np.floating)):
            fv = float(raw)
            if allow_numeric_exact_float and np.isfinite(fv) and fv in (0.0, 1.0):
                out.append(int(fv))
                continue
            raise ValueError(
                f"Non-integer/fractional label in {source} at row {idx}: {raw!r} (expected exact integer 0 or 1)."
            )
        raise ValueError(f"Unsupported label type in {source} at row {idx}: {raw!r} ({type(raw).__name__}).")
    return np.asarray(out, dtype=int)


def cluster_clonotypes_greedy(vhs: list[str], thr: float = 0.85) -> np.ndarray:
    """Greedy global sequence-identity clonotype clustering (length-normalized match)."""
    from Bio.Align import PairwiseAligner

    al = PairwiseAligner()
    al.mode = "global"
    al.match_score = 1.0
    al.mismatch_score = 0.0
    al.open_gap_score = -1.0
    al.extend_gap_score = -0.5
    reps, groups = [], np.zeros(len(vhs), dtype=int)
    for i, s in enumerate(vhs):
        assigned = -1
        for gid, rs in enumerate(reps):
            if abs(len(s) - len(rs)) / max(len(s), len(rs)) > (1.0 - thr):
                continue
            ident = al.score(s, rs) / max(len(s), len(rs))
            if ident >= thr:
                assigned = gid
                break
        if assigned < 0:
            assigned = len(reps)
            reps.append(s)
        groups[i] = assigned
    return groups


def cdr_weighted_mean(arr: np.ndarray, seq: str, is_h: bool) -> np.ndarray:
    c = annotate_cdr_approx(seq, is_h)
    w = 1.5 * c[:, 0] + 1.5 * c[:, 1] + 3.0 * c[:, 2]
    af = arr.astype(np.float32)
    return (af * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else af.mean(0)


def build_ab_features(vhs, vls, device):
    esm = embed_esm2(list(vhs) + list(vls), device=device)
    igb = embed_paired_igbert(list(zip(vhs, vls)), device=device)
    vecs = []
    for vh, vl in zip(vhs, vls):
        ih, il = igb[(vh, vl)]
        vecs.append(np.concatenate([
            esm[vh].astype(np.float32).mean(0),
            esm[vl].astype(np.float32).mean(0),
            cdr_weighted_mean(esm[vh], vh, True),
            cdr_weighted_mean(esm[vl], vl, False),
            ih.astype(np.float32).mean(0),
            il.astype(np.float32).mean(0),
            cdr_weighted_mean(ih, vh, True),
            cdr_weighted_mean(il, vl, False),
        ]))
    return np.stack(vecs).astype(np.float32)


def build_ag_feature(ag_str: str, device: str) -> np.ndarray:
    chs = [clean_seq(c) for c in ag_str.split("|") if str(c).strip()]
    esm = embed_esm2(chs, device=device)
    ws = np.array([len(c) for c in chs], np.float32)
    return (
        (np.stack([esm[c].astype(np.float32).mean(0) for c in chs]) * ws[:, None]).sum(0) / ws.sum()
    ).astype(np.float32)


def load_zero_shot_dual(ckpt_dir: Path, device: str):
    import torch
    try:
        from .models_v3 import CDRDualEncoderV3
    except ImportError:
        from models_v3 import CDRDualEncoderV3

    mods = []
    for p in sorted(ckpt_dir.glob("v3_dual_cdr_exp_seed*.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=ck.get("hidden", 320), dropout=0.45).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        mods.append(m)
    if not mods:
        raise FileNotFoundError(f"No v3_dual_cdr_exp_seed*.pt found in {ckpt_dir}")
    return mods


def score_dual(mods, X_ab: np.ndarray, ag_vec: np.ndarray, device: str) -> np.ndarray:
    """Score antibodies against either one shared antigen vector [d_ag] or per-row [N, d_ag]."""
    import torch

    with torch.inference_mode():
        xt = torch.from_numpy(np.asarray(X_ab, dtype=np.float32)).to(device)
        ag_arr = np.asarray(ag_vec, dtype=np.float32)
        if ag_arr.ndim == 1:
            at = torch.from_numpy(ag_arr[None]).repeat(len(X_ab), 1).to(device)
        elif ag_arr.ndim == 2 and ag_arr.shape[0] == len(X_ab):
            at = torch.from_numpy(ag_arr).to(device)
        else:
            raise ValueError(f"ag_vec must have shape [d_ag] or [{len(X_ab)}, d_ag], got {ag_arr.shape}")
        ps = []
        for m in mods:
            o = m(xt, at)
            lg = o[0] if isinstance(o, tuple) else o
            ps.append(torch.sigmoid(lg).squeeze(-1).cpu().numpy())
    return np.mean(ps, axis=0)


def select_head_only_params(model) -> tuple[list[tuple[str, object]], list[tuple[str, object]]]:
    """Explicitly unfreeze ONLY the final antibody linear projection (ab_net.6) + scale + bias.

    All antigen encoder parameters (`ag_net.*`) and earlier antibody encoder layers (`ab_net.0..3`)
    remain strictly frozen.
    """
    named = dict(model.named_parameters())
    missing = [nm for nm in HEAD_PARAM_NAMES if nm not in named]
    if missing:
        raise ValueError(
            f"Model architecture does not contain expected head parameters {missing}; "
            f"available: {sorted(named.keys())}"
        )
    trainable, frozen = [], []
    for nm, p in model.named_parameters():
        if nm in HEAD_PARAM_NAMES:
            p.requires_grad_(True)
            trainable.append((nm, p))
        else:
            p.requires_grad_(False)
            frozen.append((nm, p))
    if any(nm.startswith("ag_net") for nm, _ in trainable):
        raise RuntimeError("Invariant violated: antigen encoder parameters must stay frozen.")
    return trainable, frozen


def fit_head_only_l2sp(
    base_ckpt: Path,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    ag_vec: np.ndarray,
    epochs: int = 12,
    lr: float = 3e-4,
    wd: float = 0.05,
    l2sp_weight: float = 0.05,
    device: str = "cuda",
    verify_frozen: bool = True,
):
    """Strict head-only fine-tuning (ab_net.6 + scale + bias) with BCE + L2-SP anchor regularization.

    Note: This function does NOT sample historical SAbDab/ASD replay pairs; it relies solely on
    strict head freezing and L2-SP anchoring toward the pretrained base checkpoint.
    """
    import torch
    import torch.nn as nn
    try:
        from .models_v3 import CDRDualEncoderV3
    except ImportError:
        from models_v3 import CDRDualEncoderV3

    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=ck.get("hidden", 320), dropout=0.45).to(device)
    m.load_state_dict(ck["state_dict"])
    init_sd = {k: v.detach().clone().to(device) for k, v in m.state_dict().items()}
    trainable, frozen = select_head_only_params(m)

    opt = torch.optim.AdamW([p for _, p in trainable], lr=lr, weight_decay=wd)
    xt = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(device)
    at = torch.from_numpy(np.asarray(ag_vec, dtype=np.float32)[None]).repeat(len(X_tr), 1).to(device)
    yt = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(device)
    pos_w = torch.tensor([(np.asarray(y_tr) == 0).sum() / max(1, (np.asarray(y_tr) == 1).sum())], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    m.train()
    with torch.enable_grad():
        for _ in range(epochs):
            opt.zero_grad()
            o = m(xt, at)
            lg = (o[0] if isinstance(o, tuple) else o).squeeze(-1)
            l2sp = sum(((p - init_sd[nm]) ** 2).sum() for nm, p in trainable)
            loss = bce(lg, yt) + l2sp_weight * l2sp
            loss.backward()
            opt.step()
    m.eval()

    if verify_frozen:
        for nm, p in frozen:
            if not torch.equal(p.detach(), init_sd[nm]):
                raise RuntimeError(f"Frozen parameter '{nm}' changed during head-only fine-tuning.")
    return m


def evaluate_forgetting_guard(
    y_val: np.ndarray | None,
    pre_scores: np.ndarray | None,
    post_scores: np.ndarray | None,
    max_forgetting: float = 0.015,
    val_source: str | None = None,
    require_guard: bool = False,
) -> dict:
    """Evaluate general-capability forgetting on an independent validation set.

    Returns a structured audit dict with status in:
      - 'passed'
      - 'failed_exceeded_threshold'
      - 'not_run_no_val_set'
      - 'failed_invalid_val_set'
    """
    if y_val is None or pre_scores is None or post_scores is None:
        return {
            "status": "not_run_no_val_set",
            "passed": False,
            "allow_export": not require_guard,
            "val_source": val_source,
            "n_val": 0,
            "pre_auroc": None,
            "post_auroc": None,
            "delta_auroc": None,
            "drop_auroc": None,
            "max_forgetting": float(max_forgetting),
        }
    yv = validate_binary_labels(y_val, source=val_source or "val_set", allow_numeric_exact_float=True)
    if len(yv) < 2 or len(set(yv.tolist())) < 2:
        return {
            "status": "failed_invalid_val_set",
            "passed": False,
            "allow_export": False,
            "val_source": val_source,
            "n_val": int(len(yv)),
            "pre_auroc": None,
            "post_auroc": None,
            "delta_auroc": None,
            "drop_auroc": None,
            "max_forgetting": float(max_forgetting),
        }
    pre_auc = float(roc_auc_score(yv, np.asarray(pre_scores, dtype=float)))
    post_auc = float(roc_auc_score(yv, np.asarray(post_scores, dtype=float)))
    delta = post_auc - pre_auc
    drop = pre_auc - post_auc
    passed = drop <= float(max_forgetting)
    return {
        "status": "passed" if passed else "failed_exceeded_threshold",
        "passed": bool(passed),
        "allow_export": bool(passed),
        "val_source": val_source,
        "n_val": int(len(yv)),
        "pre_auroc": round(pre_auc, 6),
        "post_auroc": round(post_auc, 6),
        "delta_auroc": round(delta, 6),
        "drop_auroc": round(drop, 6),
        "max_forgetting": float(max_forgetting),
    }


def build_oof_dataframe(
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    oof: dict[str, np.ndarray],
    include_input_columns: bool = False,
) -> pd.DataFrame:
    """Build CV out-of-fold table omitting raw sequences and arbitrary input columns by default."""
    if include_input_columns:
        oof_df = df.drop(columns=[c for c in ("vh_c", "vl_c") if c in df.columns]).copy()
        oof_df["label"] = y
    else:
        oof_df = pd.DataFrame({"name": df["name"].astype(str), "label": y})
    oof_df["clonotype_group"] = groups
    for nm, pred in oof.items():
        oof_df[f"oof_{nm}"] = np.round(pred, 4)
    return oof_df


def _evaluate_val_csv(val_csv: Path, zs_mods, ft_mods, device: str, max_forgetting: float, require_guard: bool) -> dict:
    """Run independent general validation CSV (columns: vh, vl, ag_seq, label)."""
    vdf = pd.read_csv(val_csv, dtype={"name": str, "label": str})
    for col in ("vh", "vl", "ag_seq", "label"):
        if col not in vdf.columns:
            raise ValueError(f"--val_csv missing required column '{col}' (expected: vh, vl, ag_seq, label)")
    vdf = validate_antibody_dataframe(vdf, source=str(val_csv))
    ag_list = []
    for idx, raw_ag in enumerate(vdf["ag_seq"]):
        if pd.isna(raw_ag) or not str(raw_ag).strip():
            raise ValueError(f"Missing/empty 'ag_seq' in {val_csv} at row {idx}")
        ag_list.append("|".join(clean_seq(c) for c in str(raw_ag).split("|") if str(c).strip()))
    y_val = validate_binary_labels(vdf["label"].tolist(), source=str(val_csv))
    X_val = build_ab_features(vdf["vh_c"].tolist(), vdf["vl_c"].tolist(), device)
    unique_chains = sorted({c for ag in ag_list for c in ag.split("|")})
    esm_ag = embed_esm2(unique_chains, device=device)
    ag_vecs = []
    for ag in ag_list:
        chs = ag.split("|")
        ws = np.array([len(c) for c in chs], np.float32)
        ag_vecs.append((np.stack([esm_ag[c].astype(np.float32).mean(0) for c in chs]) * ws[:, None]).sum(0) / ws.sum())
    ag_mat = np.stack(ag_vecs).astype(np.float32)
    pre_s = score_dual(zs_mods, X_val, ag_mat, device)
    post_s = score_dual(ft_mods, X_val, ag_mat, device)
    return evaluate_forgetting_guard(
        y_val=y_val,
        pre_scores=pre_s,
        post_scores=post_s,
        max_forgetting=max_forgetting,
        val_source=str(val_csv),
        require_guard=require_guard,
    )


def main(argv: list[str] | None = None):
    import torch

    ap = argparse.ArgumentParser(description="Clonotype-grouped few-shot adaptation CLI")
    ap.add_argument("--input", required=True, help="CSV with columns: vh, vl, label (0/1), optional name")
    ap.add_argument("--target", default="EBV_EBNA1_380_641", help="Key in reference_viral_antigens.json")
    ap.add_argument("--custom_ag", default=None, help="Custom antigen sequence ('|' between chains)")
    ap.add_argument("--n_splits", type=int, default=5, help="Max clonotype-grouped CV folds")
    ap.add_argument("--clonotype_thr", type=float, default=0.85, help="VH identity threshold for grouping")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--out_dir", default="checkpoints/fewshot_out")
    ap.add_argument("--val_csv", default=None,
                    help="Independent general validation CSV (vh, vl, ag_seq, label) for forgetting guard (do NOT pass TestC3)")
    ap.add_argument("--max_forgetting", type=float, default=0.015,
                    help="Max allowed AUROC drop on --val_csv before blocking neural export (default 0.015)")
    ap.add_argument("--require_forgetting_guard", action="store_true",
                    help="Refuse to export neural weights unless --val_csv is provided and passes --max_forgetting")
    ap.add_argument("--save_best", action="store_true", help="Export best CV model if it beats zero-shot")
    ap.add_argument(
        "--strategy",
        default="auto",
        choices=["auto", "adaptive_dual_proto", "l2_probe", "l2sp_head_ft"],
        help="Export selection strategy when --save_best is set (default: auto best CV; "
             "'adaptive_dual_proto' pins the Pareto-validated adaptive probe without inner-CV winner-take-all variance)",
    )
    ap.add_argument(
        "--repair_fr4",
        action="store_true",
        help="Opt-in conservative repair of canonical 1-bp VL J-C junction FR4 frameshifts (strict no-op on intact VL)",
    )
    ap.add_argument("--include_input_columns", action="store_true",
                    help="Include raw sequences and extra input columns in cv_oof_predictions.csv (omitted by default)")
    ap.add_argument("--ref_json", default="auto",
                    help="Reference antigen JSON path (default: auto -> repo or packaged resource)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.input, dtype={"name": str, "label": str})
    if "label" not in df.columns:
        raise ValueError(f"Missing required column 'label' in {args.input}")
    df = validate_antibody_dataframe(df, source=str(args.input))
    if args.repair_fr4:
        df, fr4_counts = apply_optional_fr4_repair(df)
        print(f"Optional VL FR4 QC (--repair_fr4): {fr4_counts}")
    y = validate_binary_labels(df["label"].tolist(), source=str(args.input))
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    print(f"Loaded {len(df)} labeled antibodies: {n_pos} positive, {n_neg} negative.")
    if n_pos < 2 or n_neg < 2:
        raise ValueError("Need at least 2 positives and 2 negatives for clonotype-grouped CV.")
    if n_pos < 5:
        print(f"[WARNING] Only n_pos={n_pos} (<5). Fine-tuning on small N risks overfitting; prefer zero_shot_dual or l2_probe.")

    target_key = "custom_ag" if args.custom_ag else args.target
    if args.custom_ag:
        ag_str = "|".join(clean_seq(c) for c in args.custom_ag.split("|") if str(c).strip())
    else:
        refs = json.loads(resolve_ref_json(args.ref_json).read_text(encoding="utf-8"))
        if args.target not in refs:
            raise KeyError(f"Unknown target key {args.target!r} in {args.ref_json}")
        ag_str = refs[args.target]
    target_seq_sha256 = compute_target_seq_sha256(ag_str)
    print(f"Target antigen: {target_key} (chains={[len(c) for c in ag_str.split('|')]}, sha256={target_seq_sha256[:12]})")

    groups = cluster_clonotypes_greedy(df["vh_c"].tolist(), thr=args.clonotype_thr)
    n_pos_grp = len(set(groups[y == 1]))
    n_neg_grp = len(set(groups[y == 0]))
    k = min(args.n_splits, n_pos_grp, n_neg_grp)
    print(f"Clonotype clustering (@{args.clonotype_thr:.2f}): {len(set(groups))} clusters ({n_pos_grp} pos, {n_neg_grp} neg) -> {k}-fold StratifiedGroupKFold.")
    if k < 2:
        raise ValueError("Fewer than 2 distinct positive or negative clonotypes; cannot run clonotype-grouped CV.")

    X = build_ab_features(df["vh_c"].tolist(), df["vl_c"].tolist(), args.device)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    ag_vec = build_ag_feature(ag_str, args.device)
    ckpt_dir = Path(args.ckpt_dir)
    zs_mods = load_zero_shot_dual(ckpt_dir, args.device)
    ckpt_paths = sorted(ckpt_dir.glob("v3_dual_cdr_exp_seed*.pt"))

    oof = {
        "zero_shot_dual": score_dual(zs_mods, X, ag_vec, args.device),
        "proto_max_cos": np.zeros(len(df), np.float32),
        "adaptive_dual_proto": np.zeros(len(df), np.float32),
        "l2_probe_C0.005": np.zeros(len(df), np.float32),
        "l2_probe_C0.02": np.zeros(len(df), np.float32),
        "l2_probe_C0.1": np.zeros(len(df), np.float32),
        "l2sp_head_ft": np.zeros(len(df), np.float32),
    }

    sgkf = StratifiedGroupKFold(n_splits=k)
    for _, (tr, va) in enumerate(sgkf.split(X, y, groups)):
        pos_m = y[tr] == 1
        oof["proto_max_cos"][va] = (Xn[va] @ Xn[tr][pos_m].T).max(axis=1)
        adp = AdaptiveDualProtoProbe(k0=20.0, C=0.005, tau=0.25)
        adp.fit(X[tr], y[tr])
        oof["adaptive_dual_proto"][va] = adp.predict_proba(X[va])[:, 1]
        for C, key in ((0.005, "l2_probe_C0.005"), (0.02, "l2_probe_C0.02"), (0.1, "l2_probe_C0.1")):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
            clf.fit(Xn[tr], y[tr])
            oof[key][va] = clf.predict_proba(Xn[va])[:, 1]
        ft_mods = [fit_head_only_l2sp(p, X[tr], y[tr], ag_vec, device=args.device) for p in ckpt_paths]
        oof["l2sp_head_ft"][va] = score_dual(ft_mods, X[va], ag_vec, args.device)

    print(f"\n=== {k}-FOLD CLONOTYPE-GROUPED OOF BENCHMARK ===")
    report = {}
    for name, pred in oof.items():
        auc = float(roc_auc_score(y, pred))
        ap_s = float(average_precision_score(y, pred))
        report[name] = {"auroc": round(auc, 4), "auprc": round(ap_s, 4)}
        print(f"  {name:20s}: AUROC={auc:.4f} | AUPRC={ap_s:.4f}")

    if args.strategy == "adaptive_dual_proto":
        best_nm = "adaptive_dual_proto"
    elif args.strategy == "l2_probe":
        best_nm = max((s for s in report if s.startswith("l2_probe_")), key=lambda s: report[s]["auroc"])
    elif args.strategy == "l2sp_head_ft":
        best_nm = "l2sp_head_ft"
    else:
        best_nm = max(report, key=lambda s: report[s]["auroc"])
    zs_auc = report["zero_shot_dual"]["auroc"]
    print(f"\nSelected strategy ({args.strategy}): {best_nm} (AUROC={report[best_nm]['auroc']:.4f} vs zero_shot={zs_auc:.4f}, delta={report[best_nm]['auroc'] - zs_auc:+.4f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forgetting_guard = evaluate_forgetting_guard(
        None, None, None,
        max_forgetting=args.max_forgetting,
        val_source=args.val_csv,
        require_guard=args.require_forgetting_guard,
    )
    exported_files: list[str] = []

    if args.save_best:
        if report[best_nm]["auroc"] <= zs_auc + 0.005:
            print("[GUARD] No strategy beat zero_shot_dual by >0.005 AUROC; keeping zero_shot_dual.")
            forgetting_guard = {
                "status": "not_needed_kept_zero_shot",
                "passed": True,
                "allow_export": False,
                "val_source": args.val_csv,
                "n_val": 0,
                "pre_auroc": None,
                "post_auroc": None,
                "delta_auroc": None,
                "drop_auroc": None,
                "max_forgetting": float(args.max_forgetting),
            }
        elif best_nm == "adaptive_dual_proto":
            probe = AdaptiveDualProtoProbe(k0=20.0, C=0.005, tau=0.25)
            probe.fit(X, y)
            out_pkl = out_dir / f"{target_key}_adaptive_dual_proto.pkl"
            bundle = {
                "format_version": 2,
                "model_type": "adaptive_dual_proto",
                "input_norm": "none",
                "feature_spec": FEATURE_SPEC_V3,
                "d_ab": int(X.shape[1]),
                "target": target_key,
                "target_seq_sha256": target_seq_sha256,
                "k0": 20.0,
                "C": 0.005,
                "tau": 0.25,
                "cv_auroc": report[best_nm]["auroc"],
                "n_pos": n_pos,
                "n_neg": n_neg,
                "forgetting_guard": {"status": "not_applicable_frozen_probe", "passed": True, "allow_export": True},
                "model": probe,
            }
            with open(out_pkl, "wb") as f:
                pickle.dump(bundle, f)
            exported_files.append(str(out_pkl))
            print(f"Saved frozen AdaptiveDualProtoProbe -> {out_pkl}")
        elif best_nm.startswith("l2_probe_"):
            C = float(best_nm.split("C")[1])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
            clf.fit(Xn, y)
            out_pkl = out_dir / f"{target_key}_{best_nm}.pkl"
            bundle = {
                "format_version": 2,
                "model_type": "l2_linear_probe",
                "feature_spec": FEATURE_SPEC_V3,
                "d_ab": int(X.shape[1]),
                "target": target_key,
                "target_seq_sha256": target_seq_sha256,
                "C": C,
                "cv_auroc": report[best_nm]["auroc"],
                "n_pos": n_pos,
                "n_neg": n_neg,
                "forgetting_guard": {"status": "not_applicable_frozen_probe", "passed": True, "allow_export": True},
                "model": clf,
            }
            with open(out_pkl, "wb") as f:
                pickle.dump(bundle, f)
            exported_files.append(str(out_pkl))
            print(f"Saved frozen L2 linear probe -> {out_pkl}")
        elif best_nm == "l2sp_head_ft":
            if n_pos < 5:
                print("[GUARD] Refusing to export neural FT weights with n_pos < 5; use zero_shot_dual or l2_probe.")
            else:
                ft_full = [fit_head_only_l2sp(p, X, y, ag_vec, device=args.device) for p in ckpt_paths]
                if args.val_csv:
                    forgetting_guard = _evaluate_val_csv(
                        Path(args.val_csv), zs_mods, ft_full, args.device, args.max_forgetting, args.require_forgetting_guard
                    )
                    print(
                        f"[FORGETTING GUARD] status={forgetting_guard['status']} "
                        f"pre={forgetting_guard['pre_auroc']} post={forgetting_guard['post_auroc']} "
                        f"drop={forgetting_guard['drop_auroc']} max={args.max_forgetting}"
                    )
                else:
                    print(
                        "[WARN] No --val_csv provided: general forgetting check was NOT run "
                        "(status=not_run_no_val_set)."
                    )
                if not forgetting_guard["allow_export"]:
                    print(f"[GUARD] Blocking neural weight export (forgetting_guard.status={forgetting_guard['status']}).")
                else:
                    for p, m in zip(ckpt_paths, ft_full):
                        ck = torch.load(p, map_location="cpu", weights_only=False)
                        ck["format_version"] = 2
                        ck["model_class"] = "CDRDualEncoderV3"
                        ck["feature_spec"] = FEATURE_SPEC_V3
                        ck["hidden"] = ck.get("hidden", 320)
                        ck["target"] = target_key
                        ck["target_seq_sha256"] = target_seq_sha256
                        ck["mode"] = f"l2sp_head_ft_{target_key}"
                        ck["trainable_params"] = list(HEAD_PARAM_NAMES)
                        ck["forgetting_guard"] = forgetting_guard
                        ck["state_dict"] = {k_: v_.cpu() for k_, v_ in m.state_dict().items()}
                        out_pt = out_dir / p.name.replace("v3_dual_cdr_exp", f"custom_{target_key}_dual")
                        torch.save(ck, out_pt)
                        exported_files.append(str(out_pt))
                    print(f"Saved {len(exported_files)} L2-SP head-tuned checkpoints -> {out_dir}/")

    summary = {
        "target": target_key,
        "target_seq_sha256": target_seq_sha256,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "k_folds": k,
        "trainable_params_l2sp": list(HEAD_PARAM_NAMES),
        "metrics": report,
        "best": best_nm,
        "forgetting_guard": forgetting_guard,
        "exported_files": exported_files,
    }
    (out_dir / "cv_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    oof_df = build_oof_dataframe(df, y, groups, oof, include_input_columns=bool(args.include_input_columns))
    oof_df.to_csv(out_dir / "cv_oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
