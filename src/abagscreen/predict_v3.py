"""
Two-stage antibody-antigen screening CLI (IgBert + ESM-2 Stage 1 -> Boltz-2 / Chai-1 Stage 2).

Summary of defaults:
  - Stage 1 (Sequence): paired IgBert ([CLS] VH [SEP] VL [SEP]) + ESM-2 650M hybrid ensemble.
    * Reports both absolute probabilities and cross-target relative margins (`rel_margin_<target>`)
      when >=2 targets are scored, to flag broadly elevated CDR-H3 baselines.
    * Uses zero-shot weights (`v3_dual_cdr_exp_seed*.pt`) by default; pass `--use_prod` for
      replay-adapted weights (`v3_prod_dual_seed*.pt`). For small-sample targets (EBNA1, gB),
      zero-shot is recommended until local experimental data are added via `src/finetune_fewshot.py`.
    * For disordered antigen regions (e.g., `EBV_EBNA1_1_120`), match the construct length in
      Stage 1 and avoid relying on Boltz-2 ipTM alone.
  - Stage 2 YAML emitter (`--emit_boltz_dir`):
    * Collapses identical homooligomer chains (e.g., `CHIKV_E2_AB_trimer`, `EBV_gB_D34_trimer`,
      `EBV_gB_D1_trimer`) into Boltz-2 shared-entity `id: [C, D, E]` syntax.
    * `--dual_template_mode` (alias `--dual_template`) emits both un-templated and apo-templated
      YAMLs when an apo template is available.
    * `--emit_decoy_gfp` adds a GFP (`1EMA`, 221 aa) decoy per unique antibody for stickiness checks.
  - Stage 2 parser (`--parse_boltz_dir`):
    * Ranks by `ab_ag_iptm_best` by default; reports `ab_ag_iptm_top2`, `ab_ag_iptm_mean`,
      `n_ge_060`, `min_sym_pae_best`, `top10_pae_best`, `cdr_frac_best`, `n_polar_35_mean`,
      and `pose_jaccard`.
    * Flags `HIGH_STICKY` when `gfp_mean >= 0.55` or `gfp_frac_ge_060 >= 0.50`.
"""
import argparse
import hashlib
from importlib import resources as importlib_resources
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from . import __version__ as PACKAGE_VERSION
    from .features import (
        annotate_cdr_approx,
        apply_optional_fr4_repair,
        compute_ab_nac_plddt,
        compute_antibody_bio,
        compute_antigen_chain_bio,
        compute_cdr_physchem,
        compute_charge_complementarity,
        deduplicate_clonotypes,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from __init__ import __version__ as PACKAGE_VERSION
    except ImportError:
        PACKAGE_VERSION = "0.2.4"
    from features import (
        annotate_cdr_approx,
        apply_optional_fr4_repair,
        compute_ab_nac_plddt,
        compute_antibody_bio,
        compute_antigen_chain_bio,
        compute_cdr_physchem,
        compute_charge_complementarity,
        deduplicate_clonotypes,
    )

CHAIN_GAP = 3
DEFAULT_REF_JSON_REL = "data/processed/reference_viral_antigens.json"
ID_STR_COLUMNS = (
    "name", "job_id", "panel", "base_panel", "template_mode",
    "ab_key", "input_name", "input_digest", "sequence_digest",
    "boltz_config_digest", "chai1_config_digest",
    "gfp_decoy_enabled", "gfp_decoy_job_id", "gfp_decoy_input_digest",
    "clonotype_cluster_id", "clonotype_rep",
    "parse_status", "pae_status", "best_pair_chains", "ag_chain_ids",
    "score_ag_chains", "target_best_pair_chains",
    "c1_best_pair_chains", "c1_score_ag_chains", "c1_target_best_pair_chains",
)
PROVENANCE_FILENAME = "_abagscreen_provenance.json"
LOWER_IS_BETTER_COLS = {
    "min_sym_pae_best", "top10_pae_best",
    "target_min_sym_pae_best", "target_top10_pae_best",
    "complex_ipde",
    "c1_min_pae_best", "c1_top10_pae_best", "c1_min_pde_best",
    "c1_target_min_pae_best", "c1_target_top10_pae_best",
    "gly_hit_55A_best", "gly_hit_85A_best", "gly_hit_85A_mean", "c1_gly_hit_85A_best",
    "gfp_decoy_iptm_best", "gfp_decoy_iptm_mean", "gfp_frac_ge_060",
}
CANONICAL_BG_KEYS = (
    "CHIKV_E3_E2_E1",
    "EBV_gB",
    "EBV_gH_gL_gp42",
    "EBV_gp42",
    "EBV_gp350",
    "EBV_EBNA1_DBD",
)
STAGE1_RANK_CHOICES = ("hybrid", "rel_margin", "bg_rel_margin", "idr_win_dual_bg_margin", "idr_win_dual_max")
AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYX")
AA3 = {
    "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H",
    "ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q",
    "ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y",
}
DEFAULT_APO_TEMPLATES = {
    "EBV_gB":          ("ebv_gb_3fvc_apo.cif",       ["A"]),
    "EBV_gH_gL_gp42":  ("ebv_ghglgp42_5t1d_apo.cif", ["A", "B", "C"]),
    "EBV_gH_gL":       ("ebv_ghglgp42_5t1d_apo.cif", ["A", "B"]),
    "CHIKV_E3_E2_E1":  ("chikv_e3e2e1_3n42_apo.cif", ["A", "B", "C"]),
    "CHIKV_E2_E1":     ("chikv_e3e2e1_3n42_apo.cif", ["B", "C"]),
}


def clean_seq(s: str) -> str:
    if s is None or (isinstance(s, (float, np.floating)) and np.isnan(s)):
        raise ValueError("Sequence value is missing (None/NaN).")
    if isinstance(s, bool) or isinstance(s, (int, np.integer)):
        raise ValueError(f"Expected amino-acid sequence string, got {type(s).__name__}: {s!r}")
    if pd.isna(s):
        raise ValueError("Sequence value is missing (NA).")
    raw = str(s).strip()
    if not raw:
        raise ValueError("Sequence value is empty.")
    cleaned = re.sub(r"[^A-Za-z]", "", raw).upper()
    if not cleaned:
        raise ValueError(f"Sequence contains no amino-acid letters after cleaning: {raw!r}")
    return "".join(c if c in AA_ALLOWED else "X" for c in cleaned)


def validate_antibody_dataframe(df: pd.DataFrame, source: str = "input", min_len: int = 10) -> pd.DataFrame:
    """Validate required vh/vl columns, reject NaN/empty values, preserve IDs, and report non-standard residues."""
    for col in ("vh", "vl"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {source}")
    out = df.copy()
    if "name" not in out.columns:
        out["name"] = [f"ab_{i}" for i in range(len(out))]
    else:
        if out["name"].isna().any():
            bad_rows = out.index[out["name"].isna()].tolist()
            raise ValueError(f"Missing values in 'name' column of {source} at row(s): {bad_rows[:5]}")
        out["name"] = out["name"].astype(str).str.strip()
        if (out["name"] == "").any():
            bad_rows = out.index[out["name"] == ""].tolist()
            raise ValueError(f"Empty values in 'name' column of {source} at row(s): {bad_rows[:5]}")

    vh_clean, vl_clean = [], []
    n_nonstd = 0
    for idx, row in out.iterrows():
        rid = row["name"]
        for col, dst in (("vh", vh_clean), ("vl", vl_clean)):
            val = row[col]
            try:
                seq = clean_seq(val)
            except ValueError as exc:
                raise ValueError(f"Invalid sequence in column '{col}' at row {idx} (name='{rid}'): {exc}") from exc
            if len(seq) < min_len:
                raise ValueError(
                    f"Sequence in column '{col}' at row {idx} (name='{rid}') is too short "
                    f"({len(seq)} aa < {min_len} aa minimum)."
                )
            if "X" in seq:
                n_nonstd += 1
            dst.append(seq)
    if n_nonstd:
        print(f"[WARN] {n_nonstd} sequence(s) in {source} contained non-standard residues mapped to 'X'.")
    out["vh_c"] = vh_clean
    out["vl_c"] = vl_clean
    return out


def _read_csv_preserve_ids(path: Path) -> pd.DataFrame:
    """Read a CSV while preserving identifier columns as exact strings (never stripping leading zeros)."""
    return pd.read_csv(path, dtype={c: str for c in ID_STR_COLUMNS})


def sanitize_ab_slug(name: str) -> str:
    """Convert an antibody identifier into a filesystem-safe slug for Stage-2 filenames."""
    raw = str(name).strip()
    if not raw:
        raise ValueError("Antibody name cannot be empty.")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
    if slug in ("", ".", "..") or slug.startswith("."):
        raise ValueError(f"Antibody name {raw!r} sanitizes to an unsafe filename slug {slug!r}.")
    return slug


def validate_unique_job_names(names: list[str], source: str = "input") -> dict[str, str]:
    """Validate that raw names and sanitized Stage-2 slugs are unique (including case-insensitively).

    Returns a mapping `{raw_name: safe_slug}` and raises `ValueError` on any collision BEFORE writing files.
    """
    raw_seen: set[str] = set()
    slug_exact: dict[str, str] = {}
    slug_ci: dict[str, tuple[str, str]] = {}
    mapping: dict[str, str] = {}
    for idx, nm in enumerate(names):
        raw = str(nm).strip()
        if not raw:
            raise ValueError(f"Empty antibody name at row {idx} in {source}.")
        if raw in raw_seen:
            raise ValueError(f"Duplicate antibody name {raw!r} in {source}; names must be unique.")
        raw_seen.add(raw)
        slug = sanitize_ab_slug(raw)
        if slug in slug_exact:
            raise ValueError(
                f"Sanitized filename collision in {source}: {slug_exact[slug]!r} and {raw!r} both map to {slug!r}. "
                "Rename one candidate so Stage-2 files and manifests remain 1-to-1."
            )
        low = slug.lower()
        if low in slug_ci:
            prev_raw, prev_slug = slug_ci[low]
            raise ValueError(
                f"Case-insensitive filename collision in {source}: {prev_raw!r} ({prev_slug!r}) and "
                f"{raw!r} ({slug!r}) collide on case-insensitive filesystems. Rename one candidate."
            )
        slug_exact[slug] = raw
        slug_ci[low] = (raw, slug)
        mapping[raw] = slug
    return mapping


def _compute_job_digest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_sequence_digest(vh: str, vl: str, ag_chains: list[str] | str) -> str:
    """Compute canonical SHA-256 over (VH, VL, Ag chains), shared identically across Boltz-2 and Chai-1."""
    if isinstance(ag_chains, str):
        ag_list = [c.strip().upper() for c in ag_chains.split("|") if c.strip()]
    else:
        ag_list = [str(c).strip().upper() for c in ag_chains if str(c).strip()]
    payload = {
        "vh": str(vh).strip().upper(),
        "vl": str(vl).strip().upper(),
        "ag_chains": ag_list,
    }
    return _compute_job_digest(payload)


def compute_file_sha256(path: Path | str | None) -> str | None:
    """Compute SHA-256 over file contents (used for template content hashing)."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_score_ag_chains(raw) -> list[str] | None:
    """Normalize optional --score_ag_chains (e.g. 'C,D' or ['C', 'D']) into ordered uppercase chain IDs."""
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.upper() == "ALL":
            return None
        items = [x.strip().upper() for x in re.split(r"[\s,]+", s) if x.strip()]
    else:
        items = [str(x).strip().upper() for x in raw if str(x).strip()]
    if not items or items == ["ALL"]:
        return None
    out: list[str] = []
    for cid in items:
        if cid in ("A", "B"):
            raise ValueError(f"--score_ag_chains must specify antigen chain IDs, not antibody chain {cid!r}.")
        if cid not in out:
            out.append(cid)
    return out or None


def _safe_finite_float(val) -> tuple[float | None, str | None]:
    """Convert JSON/CSV scalar to finite float without crashing on NaN, Inf, bool, or text."""
    if val is None:
        return None, "null"
    if isinstance(val, (bool, np.bool_)):
        return None, f"bool:{val!r}"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None, f"non_numeric:{val!r}"
    if not math.isfinite(fv):
        return None, f"non_finite:{val!r}"
    return fv, None


def _resolve_sort_col(df: pd.DataFrame, sort_by: str, default_col: str) -> tuple[str, bool]:
    """Resolve sort column and direction (ascending=True for lower-is-better metrics). Raises on unknown column."""
    if sort_by == "auto":
        scol = default_col
    else:
        scol = str(sort_by)
        if scol not in df.columns:
            raise ValueError(
                f"Unknown --sort_by column {scol!r}. Available columns: {list(df.columns)}"
            )
    return scol, (scol in LOWER_IS_BETTER_COLS)


def _norm_str_cell(val) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    return str(val).strip()


def _find_boltz_pred_root(out_dir: Path) -> Path:
    roots = sorted(Path(out_dir).glob("boltz_results_*/predictions"))
    return roots[0] if roots else (Path(out_dir) / "predictions")


def _load_manifest_and_decoys(manifest_csv: Path, decoys_manifest_csv: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    mf_path = Path(manifest_csv)
    mf_df = _read_csv_preserve_ids(mf_path)
    if not {"job_id", "panel", "ab_key"}.issubset(mf_df.columns):
        raise ValueError(f"manifest_csv {mf_path} must contain 'job_id', 'panel', and 'ab_key' columns.")
    _check_unique_keys(mf_df, ["job_id"], "manifest_csv")
    dec_path = Path(decoys_manifest_csv) if decoys_manifest_csv is not None else (mf_path.parent / "stage2_decoys_manifest.csv")
    dec_df = None
    if dec_path.exists() and dec_path.stat().st_size > 0:
        dec_df = _read_csv_preserve_ids(dec_path)
        if {"job_id", "ab_key"}.issubset(dec_df.columns) and len(dec_df) > 0:
            _check_unique_keys(dec_df, ["job_id"], "stage2_decoys_manifest")
        else:
            dec_df = None
    return mf_df, dec_df


def _check_job_provenance_dict(prov: dict, mrec: dict, n_conf_files: int | None = None) -> str | None:
    """Compare a Boltz job provenance dict against a manifest row; return mismatch reason or None."""
    for field in ("sequence_digest", "boltz_config_digest", "input_digest"):
        exp = _norm_str_cell(mrec.get(field))
        got = _norm_str_cell(prov.get(field))
        if exp and got != exp:
            return f"provenance_{field}_mismatch(got={got[:12] or 'missing'},exp={exp[:12]})"
    exp_n_raw = _norm_str_cell(mrec.get("expected_n_samples"))
    if exp_n_raw:
        try:
            exp_n = int(float(exp_n_raw))
        except ValueError:
            exp_n = 0
        if exp_n > 0:
            if n_conf_files is not None and n_conf_files != exp_n:
                return f"sample_count_mismatch(got={n_conf_files},exp={exp_n})"
            prov_n = prov.get("expected_n_samples")
            if prov_n is not None and int(prov_n) != exp_n:
                return f"provenance_samples_mismatch(got={prov_n},exp={exp_n})"
    return None


def stamp_boltz_provenance(
    out_dir: Path,
    manifest_csv: Path,
    decoys_manifest_csv: Path | None = None,
    overwrite: bool = False,
) -> dict[str, list[str]]:
    """Write per-job `_abagscreen_provenance.json` sidecars into Boltz-2 prediction dirs matching the current manifest."""
    pred_root = _find_boltz_pred_root(Path(out_dir))
    mf_df, dec_df = _load_manifest_and_decoys(Path(manifest_csv), decoys_manifest_csv)
    expected_rows = mf_df.to_dict("records") + (dec_df.to_dict("records") if dec_df is not None else [])
    stamped, skipped, missing = [], [], []
    for mrec in expected_rows:
        jid = str(mrec["job_id"])
        jdir = pred_root / jid
        if not jdir.exists() or not jdir.is_dir():
            missing.append(jid)
            continue
        prov_p = jdir / PROVENANCE_FILENAME
        if prov_p.exists() and not overwrite:
            skipped.append(jid)
            continue
        confs = sorted(jdir.glob(f"confidence_{jid}_model_*.json"))
        exp_n_raw = _norm_str_cell(mrec.get("expected_n_samples"))
        exp_n = int(float(exp_n_raw)) if exp_n_raw else None
        payload = {
            "job_id": jid,
            "panel": _norm_str_cell(mrec.get("panel")),
            "ab_key": _norm_str_cell(mrec.get("ab_key")),
            "sequence_digest": _norm_str_cell(mrec.get("sequence_digest")),
            "boltz_config_digest": _norm_str_cell(mrec.get("boltz_config_digest")),
            "input_digest": _norm_str_cell(mrec.get("input_digest")),
            "expected_n_samples": exp_n,
            "n_confidence_files": len(confs),
            "abagscreen_version": PACKAGE_VERSION,
        }
        prov_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stamped.append(jid)
    return {"stamped": stamped, "skipped_existing": skipped, "missing": missing}


def reconcile_boltz_out_dir(
    out_dir: Path,
    manifest_csv: Path,
    decoys_manifest_csv: Path | None = None,
) -> dict[str, object]:
    """Quarantine stale or mismatched Boltz-2 prediction directories BEFORE running `boltz predict`.

    Identical, provenance-verified complete job directories are kept for safe resume; any stale,
    unverified, disabled-decoy, or config-mismatched directory is moved to `_stale_quarantine/`.
    """
    out_root = Path(out_dir)
    pred_root = _find_boltz_pred_root(out_root)
    if not pred_root.exists():
        return {"reused": [], "quarantined": [], "quarantine_dir": None}
    mf_df, dec_df = _load_manifest_and_decoys(Path(manifest_csv), decoys_manifest_csv)
    expected_by_jid = {str(r["job_id"]): r for r in mf_df.to_dict("records")}
    if dec_df is not None:
        for r in dec_df.to_dict("records"):
            expected_by_jid[str(r["job_id"])] = r

    reused: list[str] = []
    quarantined: list[str] = []
    q_dir: Path | None = None
    for jdir in sorted(pred_root.iterdir()):
        if not jdir.is_dir():
            continue
        jid = jdir.name
        mrec = expected_by_jid.get(jid)
        keep = False
        if mrec is not None:
            prov_p = jdir / PROVENANCE_FILENAME
            confs = sorted(jdir.glob(f"confidence_{jid}_model_*.json"))
            cifs = sorted(jdir.glob(f"{jid}_model_*.cif"))
            if prov_p.exists() and len(confs) > 0 and len(cifs) >= len(confs):
                try:
                    prov = json.loads(prov_p.read_text(encoding="utf-8"))
                    if isinstance(prov, dict) and _check_job_provenance_dict(prov, mrec, n_conf_files=len(confs)) is None:
                        keep = True
                except Exception:
                    keep = False
        if keep:
            reused.append(jid)
        else:
            if q_dir is None:
                q_dir = out_root / "_stale_quarantine" / f"run_{int(time.time() * 1000)}"
                q_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(jdir), str(q_dir / jid))
            quarantined.append(jid)
    return {
        "reused": reused,
        "quarantined": quarantined,
        "quarantine_dir": str(q_dir) if q_dir is not None else None,
    }


def _extract_ab_key(job_id: str) -> tuple[str, str]:
    """Split `<panel>__<ab_key>` without stripping user-supplied `pos_`/`neg_`/`decoy_` prefixes.

    Only removes the single emitter-added `decoy_` prefix for `DECOY_GFP__decoy_<ab_key>`.
    """
    if "__" not in job_id:
        return "default", job_id
    panel, tag = job_id.split("__", 1)
    if panel.upper() == "DECOY_GFP" and tag.startswith("decoy_"):
        ab_key = tag[len("decoy_"):]
    else:
        ab_key = tag
    return panel, ab_key


def _split_template_panel(panel: str) -> tuple[str, str]:
    """Split optional `_notpl` / `_tpl` dual-template suffix into `(base_panel, template_mode)`."""
    if panel.endswith("_notpl"):
        return panel[:-6], "notpl"
    if panel.endswith("_tpl"):
        return panel[:-4], "tpl"
    return panel, "default"


def _extract_gfp_seq(gfp_cif: Path) -> str:
    import gemmi
    st = gemmi.read_structure(str(gfp_cif))
    return "".join(AA3[r.name.upper()] for r in st[0]["A"].get_polymer() if r.name.upper() in AA3)


def _antigen_family_group(key: str) -> tuple[str, str]:
    """Return `(virus_family, protein_group)` for reference antigen keys to avoid self-leakage in background panels."""
    u = str(key).upper()
    if u.startswith("CHIKV"):
        return ("CHIKV", "CHIKV_SPIKE")
    if u.startswith("EBV_EBNA1"):
        return ("EBV", "EBV_EBNA1")
    if u.startswith("EBV_GB"):
        return ("EBV", "EBV_GB")
    if u.startswith("EBV_GH_GL"):
        return ("EBV", "EBV_GH_GL")
    if u.startswith("EBV_GP42"):
        return ("EBV", "EBV_GP42")
    if u.startswith("EBV_GP350"):
        return ("EBV", "EBV_GP350")
    return ("OTHER", u)


def select_background_antigens(
    target_keys: list[str],
    target_seqs: dict[str, str],
    ref_d: dict[str, str],
    gfp_seq: str | None = None,
    bg_panel_json: Path | None = None,
    max_bg: int = 6,
) -> dict[str, str]:
    """Select an unrelated fixed background antigen panel for antibody baseline debiasing (`bg_rel_margin`).

    Prioritizes GFP (1EMA) and cross-family antigens whose sequences and protein groups do not
    overlap any queried target, ensuring single-target runs still receive a debiased margin column.
    """
    queried_chains = {c for s in target_seqs.values() for c in str(s).split("|") if c}
    queried_full = set(target_seqs.values())
    queried_viruses = {_antigen_family_group(k)[0] for k in target_keys}
    queried_prots = {_antigen_family_group(k)[1] for k in target_keys}
    # If gH_gL_gp42 is queried, also exclude gp42 and gH_gL from background
    if any("GH_GL_GP42" in str(k).upper() for k in target_keys):
        queried_prots.update({"EBV_GH_GL", "EBV_GP42"})

    def _overlaps_query(seq_str: str) -> bool:
        if seq_str in queried_full:
            return True
        cand_chs = [c for c in str(seq_str).split("|") if c]
        for cc in cand_chs:
            if cc in queried_chains:
                return True
            for qc in queried_chains:
                if len(cc) >= 30 and len(qc) >= 30 and (cc in qc or qc in cc):
                    return True
        return False

    if bg_panel_json is not None:
        raw_bg = json.loads(Path(bg_panel_json).read_text(encoding="utf-8"))
        if not isinstance(raw_bg, dict):
            raise ValueError(f"--bg_panel_json {bg_panel_json} must map antigen names to amino-acid sequences.")
        selected = {}
        for k, v in raw_bg.items():
            cleaned = "|".join(clean_seq(c) for c in str(v).split("|") if str(c).strip())
            if not _overlaps_query(cleaned):
                selected[str(k)] = cleaned
        return selected

    selected: dict[str, str] = {}
    if gfp_seq and not _overlaps_query(gfp_seq):
        selected["BG_GFP_1EMA"] = gfp_seq

    # Tier 1: canonical reference targets from a DIFFERENT virus family
    # Tier 2: canonical reference targets from a DIFFERENT protein group
    # Tier 3: any other non-overlapping key in ref_d (e.g., custom --ref_json)
    ordered_keys = [k for k in CANONICAL_BG_KEYS if k in ref_d] + [
        k for k in sorted(ref_d.keys()) if k not in CANONICAL_BG_KEYS
    ]
    for tier in (1, 2, 3):
        for k in ordered_keys:
            if len(selected) >= max_bg:
                break
            if k in selected or k in target_keys:
                continue
            v_fam, p_grp = _antigen_family_group(k)
            if p_grp in queried_prots:
                continue
            if tier == 1 and (k not in CANONICAL_BG_KEYS or v_fam in queried_viruses):
                continue
            if tier == 2 and k not in CANONICAL_BG_KEYS:
                continue
            seq_s = ref_d[k]
            if _overlaps_query(seq_s):
                continue
            selected[k] = seq_s
    return selected


def build_idr_windows(ag_seq: str, win_size: int = 60, stride: int = 20) -> list[tuple[str, str]]:
    """Split each antigen chain into overlapping sliding windows for disordered-region Stage-1 scanning."""
    if win_size < 10:
        raise ValueError(f"--idr_win_size must be >= 10, got {win_size}")
    if stride < 1:
        raise ValueError(f"--idr_win_stride must be >= 1, got {stride}")
    windows: list[tuple[str, str]] = []
    for ci, ch in enumerate(str(ag_seq).split("|")):
        L = len(ch)
        if L == 0:
            continue
        if L <= win_size:
            windows.append((f"c{ci}_1_{L}", ch))
            continue
        starts = list(range(0, max(1, L - win_size + 1), stride))
        if starts[-1] + win_size < L:
            starts.append(L - win_size)
        for st in starts:
            en = min(L, st + win_size)
            windows.append((f"c{ci}_{st + 1}_{en}", ch[st:en]))
    return windows


def resolve_stage1_rank_col(
    rank_by: str,
    tk: str,
    columns: list[str],
    probe_col: str | None = None,
) -> str:
    """Resolve the Stage-1 ranking column for target `tk` without silent fallback on missing columns."""
    if rank_by not in STAGE1_RANK_CHOICES:
        raise ValueError(f"Unsupported --rank_by '{rank_by}'; expected one of {STAGE1_RANK_CHOICES}.")
    if rank_by == "hybrid" and probe_col and probe_col in columns:
        return probe_col
    col_map = {
        "hybrid": f"hybrid_{tk}",
        "rel_margin": f"rel_margin_{tk}",
        "bg_rel_margin": f"bg_rel_margin_{tk}",
        "idr_win_dual_bg_margin": f"idr_win_dual_bg_margin_{tk}",
        "idr_win_dual_max": f"idr_win_dual_max_{tk}",
    }
    col = col_map[rank_by]
    if col not in columns:
        raise ValueError(
            f"Requested --rank_by '{rank_by}' requires column '{col}', which is unavailable "
            f"(e.g., use >=2 targets for rel_margin, omit --no_bg_margin for bg_rel_margin, "
            f"or pass --idr_window_scan for idr_win_*)."
        )
    return col


POS_SALT_ATOMS = {"LYS": {"NZ"}, "ARG": {"NH1", "NH2", "NE"}}
NEG_SALT_ATOMS = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}


def _inspect_cif_pae(
    cif_p: Path,
    pae_p: Path,
    check_glycans: bool = True,
    score_ag_chains: list[str] | None = None,
    plddt_p: Path | None = None,
) -> dict:
    """Extract protein-only CDR fraction, <3.5A N/O polar contacts, <=4.0A salt bridges,
    N-X-S/T glycan-sequon collisions (<=5.5A / <=8.5A of Asn ND2), <5A epitope set,
    protein antigen chain metadata, CIF sequence digest, non-CDR antibody pLDDT (NAC),
    and cross-interface protein-only symmetric PAE (all Ag chains + optional target-chain subset)
    with explicit `pae_status`."""
    import gemmi

    res = {
        "cdr_frac": np.nan,
        "n_polar": np.nan,
        "salt_bridges": np.nan,
        "gly55": np.nan,
        "gly85": np.nan,
        "ep_set": set(),
        "n_ag_prot": 0,
        "ag_chain_ids": [],
        "cif_sequence_digest": "",
        "ab_lens": (0, 0),
        "ab_nac_plddt": np.nan,
        "ab_plddt": np.nan,
        "min_pae": np.nan,
        "top10_pae": np.nan,
        "target_min_pae": np.nan,
        "target_top10_pae": np.nan,
        "pae_status": "MISSING",
        "parse_error": None,
    }
    if not cif_p.exists():
        res["parse_error"] = f"missing_cif:{cif_p.name}"
        return res
    try:
        st = gemmi.read_structure(str(cif_p))
        if len(st) == 0:
            res["parse_error"] = "cif_empty_model"
            return res
        m = st[0]
        ab_pts, ab_pol, ab_cdr, ab_biso = [], [], [], []
        ab_pos, ab_neg = [], []
        ab_chain_lens: list[int] = []
        ab_chains_found = 0
        ab_seqs: dict[str, str] = {}
        for cid, ish in (("A", True), ("B", False)):
            ch = m.find_chain(cid)
            if not ch:
                continue
            rs = list(ch.get_polymer())
            if not rs:
                continue
            ab_chains_found += 1
            seq = "".join(AA3.get(r.name.upper(), "X") for r in rs)
            ab_seqs[cid] = seq
            cm = annotate_cdr_approx(seq, ish)
            n_ch_res = 0
            for i, r in enumerate(rs):
                rn = r.name.upper()
                heavy_atoms = [a for a in r if a.element.name != "H"]
                pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in heavy_atoms], np.float32)
                pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
                if len(pts):
                    ab_pts.append(pts)
                    ab_pol.append(pol)
                    ab_cdr.append(bool(cm[i].sum() > 0))
                    ca_b = [float(a.b_iso) for a in heavy_atoms if a.name == "CA"]
                    ab_biso.append(ca_b[0] if ca_b else float(np.mean([a.b_iso for a in heavy_atoms])))
                    n_ch_res += 1
                if rn in POS_SALT_ATOMS:
                    for a in r:
                        if a.name in POS_SALT_ATOMS[rn]:
                            ab_pos.append((a.pos.x, a.pos.y, a.pos.z))
                elif rn in NEG_SALT_ATOMS:
                    for a in r:
                        if a.name in NEG_SALT_ATOMS[rn]:
                            ab_neg.append((a.pos.x, a.pos.y, a.pos.z))
            ab_chain_lens.append(n_ch_res)
        if ab_chains_found < 2:
            res["parse_error"] = f"invalid_ab_chains:found={ab_chains_found}"
            return res

        nab = len(ab_pts)
        res["ab_lens"] = (len(ab_seqs.get("A", "")), len(ab_seqs.get("B", "")))
        if nab > 0:
            nac_val, all_val = float("nan"), float("nan")
            if plddt_p is not None and plddt_p.exists():
                try:
                    p_arr = np.load(plddt_p)["plddt"]
                    if p_arr.ndim == 1 and p_arr.size >= nab:
                        nac_val, all_val = compute_ab_nac_plddt(p_arr[:nab], ab_cdr, chain_lengths=ab_chain_lens)
                except Exception:
                    pass
            if np.isnan(all_val):
                nac_val, all_val = compute_ab_nac_plddt(ab_biso, ab_cdr, chain_lengths=ab_chain_lens)
            res["ab_nac_plddt"] = nac_val
            res["ab_plddt"] = all_val
        nag_res = 0
        ag_chain_ids: list[str] = []
        ag_chain_spans: dict[str, tuple[int, int]] = {}
        ag_seqs: list[str] = []
        ep_set = set()
        if nab > 0:
            ab_all = np.vstack(ab_pts)
            ab_pol_valid = [p for p in ab_pol if len(p)]
            ab_pol_all = np.vstack(ab_pol_valid) if ab_pol_valid else np.empty((0, 3), np.float32)
            ag_near, ag_pol, ag_pos, ag_neg = [], [], [], []
            g55, g85 = 0, 0
            for ch in m:
                if ch.name in ("A", "B"):
                    continue
                poly = list(ch.get_polymer())
                if not poly:
                    continue  # Skip NAG / small-molecule ligand chains
                ag_chain_ids.append(ch.name)
                ag_chain_spans[ch.name] = (nab + nag_res, nab + nag_res + len(poly))
                nag_res += len(poly)
                aseq = "".join(AA3.get(r.name.upper(), "X") for r in poly)
                ag_seqs.append(aseq)
                seq_idx = {mt.start() for mt in re.finditer(r"N(?=[^P][ST])", aseq)} if check_glycans else set()
                for i, r in enumerate(poly):
                    rn = r.name.upper()
                    pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name != "H"], np.float32)
                    if not len(pts):
                        continue
                    if i in seq_idx:
                        nd = [a for a in r if a.name in ("ND2", "CG", "CA")]
                        if nd:
                            p0 = np.array([nd[0].pos.x, nd[0].pos.y, nd[0].pos.z], np.float32)
                            dmin2 = float(((ab_all - p0) ** 2).sum(-1).min())
                            if dmin2 <= 30.25:  # 5.5^2
                                g55 += 1
                            if dmin2 <= 72.25:  # 8.5^2
                                g85 += 1
                    if ((ab_all - pts.mean(0)) ** 2).sum(-1).min() <= 121.0:
                        if ((ab_all[:, None, :] - pts[None, :, :]) ** 2).sum(-1).min() <= 25.0:
                            ep_set.add((ch.name, i))
                            ag_near.append(pts)
                            pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
                            if len(pol):
                                ag_pol.append(pol)
                        if rn in POS_SALT_ATOMS:
                            for a in r:
                                if a.name in POS_SALT_ATOMS[rn]:
                                    ag_pos.append((a.pos.x, a.pos.y, a.pos.z))
                        elif rn in NEG_SALT_ATOMS:
                            for a in r:
                                if a.name in NEG_SALT_ATOMS[rn]:
                                    ag_neg.append((a.pos.x, a.pos.y, a.pos.z))
            if not ag_chain_ids:
                res["parse_error"] = "missing_ag_protein_chains"
                return res
            res["n_ag_prot"] = len(ag_chain_ids)
            res["ag_chain_ids"] = ag_chain_ids
            res["cif_sequence_digest"] = compute_sequence_digest(ab_seqs["A"], ab_seqs["B"], ag_seqs)
            res["ep_set"] = ep_set
            res["gly55"], res["gly85"] = g55, g85
            sb = 0
            for p1, p2 in ((ab_pos, ag_neg), (ab_neg, ag_pos)):
                if p1 and p2:
                    a1 = np.asarray(p1, np.float32)
                    a2 = np.asarray(p2, np.float32)
                    sb += int((((a1[:, None, :] - a2[None, :, :]) ** 2).sum(-1) <= 16.0).sum())
            res["salt_bridges"] = sb
            if ag_near:
                agn = np.vstack(ag_near)
                cc, fc = 0, 0
                for pts, ic in zip(ab_pts, ab_cdr):
                    if ((pts[:, None, :] - agn[None, :, :]) ** 2).sum(-1).min() <= 25.0:
                        if ic:
                            cc += 1
                        else:
                            fc += 1
                res["cdr_frac"] = cc / max(1, cc + fc)
                res["n_polar"] = (
                    int((((ab_pol_all[:, None, :] - np.vstack(ag_pol)[None, :, :]) ** 2).sum(-1) <= 12.25).sum())
                    if (ag_pol and len(ab_pol_all)) else 0
                )
            else:
                res["cdr_frac"], res["n_polar"] = 0.0, 0

            if not pae_p.exists():
                res["pae_status"] = "MISSING"
            elif nag_res > 0:
                try:
                    pae = np.load(pae_p)["pae"]
                    need_n = nab + nag_res
                    if pae.ndim != 2 or pae.shape[0] < need_n or pae.shape[1] < need_n:
                        res["pae_status"] = "TRUNCATED"
                        res["parse_error"] = f"pae_truncated(shape={tuple(pae.shape)},need>={need_n})"
                    else:
                        sub = 0.5 * (pae[:nab, nab:need_n] + pae[nab:need_n, :nab].T)
                        if not np.isfinite(sub).all():
                            res["pae_status"] = "NON_FINITE"
                            res["parse_error"] = "pae_non_finite"
                        else:
                            fl = np.sort(sub.ravel())
                            res["min_pae"] = float(fl[0])
                            res["top10_pae"] = float(fl[:min(10, len(fl))].mean())
                            res["pae_status"] = "OK"
                            if score_ag_chains:
                                valid_spans = [ag_chain_spans[c] for c in score_ag_chains if c in ag_chain_spans]
                                if len(valid_spans) == len(score_ag_chains) and valid_spans:
                                    t_idx = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in valid_spans])
                                    sub_t = 0.5 * (pae[:nab, t_idx] + pae[t_idx, :nab].T)
                                    flt = np.sort(sub_t.ravel())
                                    res["target_min_pae"] = float(flt[0])
                                    res["target_top10_pae"] = float(flt[:min(10, len(flt))].mean())
                except Exception as exc:
                    res["pae_status"] = "ERROR"
                    res["parse_error"] = f"pae_error:{type(exc).__name__}:{exc}"
    except Exception as exc:
        res["parse_error"] = f"cif_error:{type(exc).__name__}:{exc}"
        res["n_ag_prot"] = 0
    return res


def _empty_boltz_record(
    jid: str,
    panel: str,
    base_panel: str,
    tpl_mode: str,
    ab_key: str,
    parse_status: str,
    parse_error: str,
    n_samples: int = 0,
    global_iptm_best: float = np.nan,
    pae_status: str = "MISSING",
    score_ag_chains: list[str] | None = None,
    mrec: dict | None = None,
) -> dict:
    rec = {
        "job_id": jid,
        "panel": panel,
        "base_panel": base_panel,
        "template_mode": tpl_mode,
        "ab_key": ab_key,
        "parse_status": parse_status,
        "pae_status": pae_status,
        "parse_error": parse_error,
        "iptm_agg_mode": "max_over_ab_ag_protein_pairs",
        "ag_chain_ids": "",
        "best_pair_chains": "",
        "score_ag_chains": ",".join(score_ag_chains) if score_ag_chains else "ALL",
        "best_model": "",
        "n_samples": n_samples,
        "n_valid_models": 0,
        "ag_protein_chains": 0,
        "expected_cross_pairs": 0,
        "n_cross_pairs_best": 0,
        "ab_ag_iptm_best": np.nan,
        "ab_ag_iptm_top2": np.nan,
        "ab_ag_iptm_mean": np.nan,
        "ab_ag_pair_mean": np.nan,
        "global_iptm_best": global_iptm_best,
        "n_ge_060": f"0/{n_samples}",
        "frac_ge_060": np.nan,
        "min_sym_pae_best": np.nan,
        "top10_pae_best": np.nan,
        "complex_ipde": np.nan,
        "complex_iplddt": np.nan,
        "ab_nac_plddt_median": np.nan,
        "ab_plddt_median": np.nan,
        "vh_vl_iptm": np.nan,
        "cdr_frac_best": np.nan,
        "n_polar_35_mean": np.nan,
        "salt_bridges_best": np.nan,
        "salt_bridges_mean": np.nan,
        "gly_hit_55A_best": np.nan,
        "gly_hit_85A_best": np.nan,
        "gly_hit_85A_mean": np.nan,
        "pose_jaccard": np.nan,
    }
    if score_ag_chains:
        rec.update({
            "target_ag_iptm_best": np.nan,
            "target_ag_iptm_top2": np.nan,
            "target_ag_iptm_mean": np.nan,
            "target_best_pair_chains": "",
            "target_n_ge_060": f"0/{n_samples}",
            "target_frac_ge_060": np.nan,
            "target_min_sym_pae_best": np.nan,
            "target_top10_pae_best": np.nan,
        })
    if mrec:
        for col in ("input_name", "sequence_digest", "boltz_config_digest", "input_digest"):
            v = _norm_str_cell(mrec.get(col))
            if v:
                rec[col] = v
    return rec


def _parse_single_boltz_job(
    jdir: Path,
    jid: str,
    panel: str,
    base_panel: str,
    tpl_mode: str,
    ab_key: str,
    nuclear_keywords: tuple[str, ...],
    score_ag_chains: list[str] | None = None,
    mrec: dict | None = None,
    strict_provenance: bool = False,
) -> tuple[dict, str | None]:
    """Parse one Boltz-2 prediction directory; returns `(record, stale_mismatch_reason)`."""
    confs = sorted(jdir.glob(f"confidence_{jid}_model_*.json"))
    if not confs:
        return (
            _empty_boltz_record(
                jid, panel, base_panel, tpl_mode, ab_key,
                parse_status="FAILED", parse_error="missing_confidence_json",
                score_ag_chains=score_ag_chains, mrec=mrec,
            ),
            None,
        )

    # Provenance sidecar verification when manifest is supplied
    prov_p = jdir / PROVENANCE_FILENAME
    if mrec is not None:
        if prov_p.exists():
            try:
                prov = json.loads(prov_p.read_text(encoding="utf-8"))
                if not isinstance(prov, dict):
                    return (
                        _empty_boltz_record(
                            jid, panel, base_panel, tpl_mode, ab_key,
                            parse_status="STALE_MISMATCH", parse_error="invalid_provenance_json",
                            n_samples=len(confs), score_ag_chains=score_ag_chains, mrec=mrec,
                        ),
                        "invalid_provenance_json",
                    )
                mismatch = _check_job_provenance_dict(prov, mrec, n_conf_files=len(confs))
                if mismatch is not None:
                    return (
                        _empty_boltz_record(
                            jid, panel, base_panel, tpl_mode, ab_key,
                            parse_status="STALE_MISMATCH", parse_error=mismatch,
                            n_samples=len(confs), score_ag_chains=score_ag_chains, mrec=mrec,
                        ),
                        mismatch,
                    )
            except Exception as exc:
                reason = f"provenance_read_error:{type(exc).__name__}"
                return (
                    _empty_boltz_record(
                        jid, panel, base_panel, tpl_mode, ab_key,
                        parse_status="STALE_MISMATCH", parse_error=reason,
                        n_samples=len(confs), score_ag_chains=score_ag_chains, mrec=mrec,
                    ),
                    reason,
                )
        elif strict_provenance:
            reason = "unverified_provenance_missing_sidecar"
            return (
                _empty_boltz_record(
                    jid, panel, base_panel, tpl_mode, ab_key,
                    parse_status="STALE_MISMATCH", parse_error=reason,
                    n_samples=len(confs), score_ag_chains=score_ag_chains, mrec=mrec,
                ),
                reason,
            )

    exp_seq_digest = _norm_str_cell(mrec.get("sequence_digest")) if mrec else ""
    is_nuclear = any(kw.upper() in panel.upper() for kw in nuclear_keywords)
    best_max, best_s = -1.0, None
    t_best_max, t_best_pair = -1.0, ""
    s_max, s_pmean, s_global = [], [], []
    s_t_max, s_t_pae, s_t_t10 = [], [], []
    s_pae, s_t10, s_cdr, s_pol, s_sb, s_g55, s_g85, s_ep = [], [], [], [], [], [], [], []
    s_ab_nac, s_ab_plddt = [], []
    pae_statuses: list[str] = []
    model_errors: list[str] = []
    ag_prot_counts: list[int] = []
    ag_chain_ids_best: list[str] = []

    for cp in confs:
        mid_i = cp.stem.split("_model_")[-1]
        try:
            c = json.loads(cp.read_text(encoding="utf-8"))
        except Exception as exc:
            model_errors.append(f"m{mid_i}:json_error:{type(exc).__name__}")
            continue
        if not isinstance(c, dict):
            model_errors.append(f"m{mid_i}:json_not_object")
            continue
        g_val, g_err = _safe_finite_float(c.get("iptm"))
        if g_val is not None:
            s_global.append(g_val)
        elif c.get("iptm") is not None and g_err is not None:
            model_errors.append(f"m{mid_i}:invalid_global_iptm({g_err})")

        insp = _inspect_cif_pae(
            jdir / f"{jid}_model_{mid_i}.cif",
            jdir / f"pae_{jid}_model_{mid_i}.npz",
            check_glycans=(not is_nuclear),
            score_ag_chains=score_ag_chains,
            plddt_p=jdir / f"plddt_{jid}_model_{mid_i}.npz",
        )
        if insp["parse_error"]:
            model_errors.append(f"m{mid_i}:{insp['parse_error']}")
        pae_statuses.append(insp["pae_status"])

        # Sequence digest check directly against real-length CIF chains (catches stale dirs even without sidecar)
        if exp_seq_digest and insp["cif_sequence_digest"]:
            vh_len, vl_len = insp["ab_lens"]
            if (vh_len >= 10 and vl_len >= 10) or strict_provenance:
                if insp["cif_sequence_digest"] != exp_seq_digest:
                    reason = (
                        f"cif_sequence_digest_mismatch("
                        f"got={insp['cif_sequence_digest'][:12]},exp={exp_seq_digest[:12]})"
                    )
                    return (
                        _empty_boltz_record(
                            jid, panel, base_panel, tpl_mode, ab_key,
                            parse_status="STALE_MISMATCH", parse_error=reason,
                            n_samples=len(confs), score_ag_chains=score_ag_chains, mrec=mrec,
                        ),
                        reason,
                    )

        pci = c.get("pair_chains_iptm")
        if not isinstance(pci, dict) or not pci:
            model_errors.append(f"m{mid_i}:missing_pair_chains_iptm")
            continue
        nag_p = insp["n_ag_prot"]
        ag_cids = insp["ag_chain_ids"]
        if nag_p <= 0:
            model_errors.append(f"m{mid_i}:unverified_ag_protein_chains")
            continue
        n_tot = len(pci)
        if 2 + nag_p > n_tot:
            model_errors.append(f"m{mid_i}:chain_mapping_mismatch(cif_prot={2 + nag_p},pci={n_tot})")
            continue

        ab_cids = ("A", "B")
        expected_pairs = 2 * nag_p
        cross_entries: list[tuple[float, str, str]] = []
        bad_pair_errs: list[str] = []
        for abi in (0, 1):
            row_d = pci.get(str(abi))
            if not isinstance(row_d, dict):
                continue
            for agi in range(2, 2 + nag_p):
                other_d = pci.get(str(agi))
                raw_v1 = row_d.get(str(agi))
                raw_v2 = other_d.get(str(abi)) if isinstance(other_d, dict) else None
                vs: list[float] = []
                for side, rv in (("fwd", raw_v1), ("rev", raw_v2)):
                    if rv is None:
                        continue
                    fv, ferr = _safe_finite_float(rv)
                    if ferr is not None:
                        bad_pair_errs.append(f"{ab_cids[abi]}-{ag_cids[agi - 2]}:{side}={ferr}")
                    else:
                        vs.append(fv)
                if vs:
                    cross_entries.append((float(np.mean(vs)), f"{ab_cids[abi]}-{ag_cids[agi - 2]}", ag_cids[agi - 2]))
        if bad_pair_errs:
            model_errors.append(f"m{mid_i}:invalid_pair_iptm({','.join(bad_pair_errs[:4])})")
        if not cross_entries:
            model_errors.append(f"m{mid_i}:empty_cross_chain_iptm")
            continue
        if len(cross_entries) < expected_pairs:
            model_errors.append(f"m{mid_i}:incomplete_cross_chain_iptm({len(cross_entries)}/{expected_pairs})")

        best_entry = max(cross_entries, key=lambda x: x[0])
        cm, best_pair = best_entry[0], best_entry[1]
        ca = float(np.mean([x[0] for x in cross_entries]))
        ag_prot_counts.append(nag_p)
        s_max.append(cm)
        s_pmean.append(ca)
        s_cdr.append(insp["cdr_frac"])
        s_pol.append(insp["n_polar"])
        s_sb.append(insp["salt_bridges"])
        s_g55.append(insp["gly55"])
        s_g85.append(insp["gly85"])
        s_ep.append(insp["ep_set"])
        if not np.isnan(insp["min_pae"]):
            s_pae.append(insp["min_pae"])
        if not np.isnan(insp["top10_pae"]):
            s_t10.append(insp["top10_pae"])
        if not np.isnan(insp["ab_nac_plddt"]):
            s_ab_nac.append(insp["ab_nac_plddt"])
        if not np.isnan(insp["ab_plddt"]):
            s_ab_plddt.append(insp["ab_plddt"])

        if score_ag_chains:
            missing_t = [ch for ch in score_ag_chains if ch not in ag_cids]
            if missing_t:
                model_errors.append(f"m{mid_i}:score_ag_chains_missing({','.join(missing_t)})")
            else:
                t_entries = [x for x in cross_entries if x[2] in score_ag_chains]
                if t_entries:
                    t_best = max(t_entries, key=lambda x: x[0])
                    s_t_max.append(t_best[0])
                    if t_best[0] > t_best_max:
                        t_best_max = t_best[0]
                        t_best_pair = t_best[1]
                else:
                    model_errors.append(f"m{mid_i}:empty_target_chain_iptm")
                if not np.isnan(insp["target_min_pae"]):
                    s_t_pae.append(insp["target_min_pae"])
                if not np.isnan(insp["target_top10_pae"]):
                    s_t_t10.append(insp["target_top10_pae"])

        if cm > best_max:
            best_max = cm
            hl_val, _ = _safe_finite_float((pci.get("0") or {}).get("1"))
            hl_f = hl_val if hl_val is not None else np.nan
            ag_chain_ids_best = list(ag_cids)
            best_s = (
                c, mid_i, hl_f, insp["cdr_frac"], insp["salt_bridges"],
                insp["gly55"], insp["gly85"], len(cross_entries), expected_pairs, best_pair,
            )

    def _summarize_pae_status(statuses: list[str]) -> str:
        if not statuses:
            return "MISSING"
        if any(s == "TRUNCATED" for s in statuses):
            return "TRUNCATED"
        if any(s in ("NON_FINITE", "ERROR") for s in statuses):
            return "CORRUPT"
        if all(s == "OK" for s in statuses):
            return "OK"
        if all(s == "MISSING" for s in statuses):
            return "MISSING"
        return "PARTIAL"

    pae_st = _summarize_pae_status(pae_statuses)
    n_valid = len(s_max)
    if n_valid == 0 or best_s is None:
        return (
            _empty_boltz_record(
                jid, panel, base_panel, tpl_mode, ab_key,
                parse_status="FAILED",
                parse_error="; ".join(model_errors) if model_errors else "no_valid_models",
                n_samples=len(confs),
                global_iptm_best=round(float(max(s_global)), 4) if s_global else np.nan,
                pae_status=pae_st,
                score_ag_chains=score_ag_chains,
                mrec=mrec,
            ),
            None,
        )

    parse_status = "OK" if (n_valid == len(confs) and not model_errors) else "PARTIAL"
    c, midx, hl, cf_best, sb_best, g55_best, g85_best, n_pairs_best, exp_pairs_best, best_pair_str = best_s
    s_sorted = sorted(s_max, reverse=True)
    jacs = []
    for i in range(len(s_ep)):
        for j in range(i + 1, len(s_ep)):
            u = len(s_ep[i] | s_ep[j])
            jacs.append(len(s_ep[i] & s_ep[j]) / u if u else 0.0)
    n_ge60 = int(sum(v >= 0.60 for v in s_max))
    ipde_raw = c.get("complex_ipde", c.get("complex_pde"))
    ipde_val, _ = _safe_finite_float(ipde_raw)
    iplddt_val, _ = _safe_finite_float(c.get("complex_iplddt"))
    rec = {
        "job_id": jid,
        "panel": panel,
        "base_panel": base_panel,
        "template_mode": tpl_mode,
        "ab_key": ab_key,
        "parse_status": parse_status,
        "pae_status": pae_st,
        "parse_error": "; ".join(model_errors),
        "iptm_agg_mode": "max_over_ab_ag_protein_pairs",
        "ag_chain_ids": ",".join(ag_chain_ids_best),
        "best_pair_chains": best_pair_str,
        "score_ag_chains": ",".join(score_ag_chains) if score_ag_chains else "ALL",
        "best_model": midx,
        "n_samples": len(confs),
        "n_valid_models": n_valid,
        "ag_protein_chains": int(max(ag_prot_counts)) if ag_prot_counts else 0,
        "expected_cross_pairs": int(exp_pairs_best),
        "n_cross_pairs_best": int(n_pairs_best),
        "ab_ag_iptm_best": round(best_max, 4),
        "ab_ag_iptm_top2": round(float(np.mean(s_sorted[:min(2, len(s_sorted))])), 4),
        "ab_ag_iptm_mean": round(float(np.mean(s_max)), 4),
        "ab_ag_pair_mean": round(float(np.mean(s_pmean)), 4),
        "global_iptm_best": round(float(max(s_global)), 4) if s_global else np.nan,
        "n_ge_060": f"{n_ge60}/{n_valid}",
        "frac_ge_060": round(n_ge60 / max(1, n_valid), 3),
        "min_sym_pae_best": round(float(min(s_pae)), 2) if s_pae else np.nan,
        "top10_pae_best": round(float(min(s_t10)), 2) if s_t10 else np.nan,
        "complex_ipde": round(ipde_val, 3) if ipde_val is not None else np.nan,
        "complex_iplddt": round(iplddt_val, 4) if iplddt_val is not None else np.nan,
        "ab_nac_plddt_median": round(float(np.median(s_ab_nac)), 4) if s_ab_nac else np.nan,
        "ab_plddt_median": round(float(np.median(s_ab_plddt)), 4) if s_ab_plddt else np.nan,
        "vh_vl_iptm": round(hl, 4) if not np.isnan(hl) else np.nan,
        "cdr_frac_best": round(float(cf_best), 3) if not np.isnan(cf_best) else np.nan,
        "n_polar_35_mean": round(float(np.nanmean(s_pol)), 1) if any(not np.isnan(v) for v in s_pol) else np.nan,
        "salt_bridges_best": int(sb_best) if not np.isnan(sb_best) else np.nan,
        "salt_bridges_mean": round(float(np.nanmean(s_sb)), 2) if any(not np.isnan(v) for v in s_sb) else np.nan,
        "gly_hit_55A_best": int(g55_best) if not np.isnan(g55_best) else np.nan,
        "gly_hit_85A_best": int(g85_best) if not np.isnan(g85_best) else np.nan,
        "gly_hit_85A_mean": round(float(np.nanmean(s_g85)), 2) if any(not np.isnan(v) for v in s_g85) else np.nan,
        "pose_jaccard": round(float(np.mean(jacs)), 3) if jacs else np.nan,
    }
    if score_ag_chains:
        if s_t_max:
            t_sorted = sorted(s_t_max, reverse=True)
            tn60 = int(sum(v >= 0.60 for v in s_t_max))
            rec.update({
                "target_ag_iptm_best": round(t_best_max, 4),
                "target_ag_iptm_top2": round(float(np.mean(t_sorted[:min(2, len(t_sorted))])), 4),
                "target_ag_iptm_mean": round(float(np.mean(s_t_max)), 4),
                "target_best_pair_chains": t_best_pair,
                "target_n_ge_060": f"{tn60}/{len(s_t_max)}",
                "target_frac_ge_060": round(tn60 / max(1, len(s_t_max)), 3),
                "target_min_sym_pae_best": round(float(min(s_t_pae)), 2) if s_t_pae else np.nan,
                "target_top10_pae_best": round(float(min(s_t_t10)), 2) if s_t_t10 else np.nan,
            })
        else:
            rec.update({
                "target_ag_iptm_best": np.nan,
                "target_ag_iptm_top2": np.nan,
                "target_ag_iptm_mean": np.nan,
                "target_best_pair_chains": "",
                "target_n_ge_060": f"0/{n_valid}",
                "target_frac_ge_060": np.nan,
                "target_min_sym_pae_best": np.nan,
                "target_top10_pae_best": np.nan,
            })
    if mrec:
        for col in ("input_name", "sequence_digest", "boltz_config_digest", "input_digest"):
            v = _norm_str_cell(mrec.get(col))
            if v:
                rec[col] = v
    return rec, None


def parse_boltz_outputs(
    out_dir: Path,
    out_csv: Path,
    sort_by: str = "auto",
    sticky_mean_thr: float = 0.55,
    sticky_frac_thr: float = 0.50,
    nuclear_keywords: tuple[str, ...] = ("EBNA1", "DECOY_GFP"),
    manifest_csv: Path | None = None,
    score_ag_chains: list[str] | str | None = None,
    strict_provenance: bool = False,
    fail_on_all_failed: bool = False,
) -> pd.DataFrame:
    from scipy.stats import rankdata

    target_chains = _parse_score_ag_chains(score_ag_chains)
    pred_root = _find_boltz_pred_root(Path(out_dir))
    if manifest_csv is None and not pred_root.exists():
        raise FileNotFoundError(f"Could not find predictions dir under {out_dir}")

    present_jdirs: dict[str, Path] = (
        {p.name: p for p in sorted(pred_root.iterdir()) if p.is_dir()}
        if pred_root.exists() else {}
    )

    rows: list[dict] = []
    decoy_rows: list[dict] = []
    out_of_manifest_rows: list[dict] = []

    if manifest_csv is not None:
        mf_df, dec_df = _load_manifest_and_decoys(Path(manifest_csv))
        mf_rows = mf_df.to_dict("records")
        mf_jids = {str(r["job_id"]) for r in mf_rows}
        mf_ab_keys = {str(r["ab_key"]) for r in mf_rows}

        # Determine explicitly enabled GFP decoys for this run
        dec_mf_by_jid: dict[str, dict] = (
            {str(r["job_id"]): r for r in dec_df.to_dict("records")}
            if dec_df is not None else {}
        )
        has_decoy_flag_col = "gfp_decoy_enabled" in mf_df.columns
        if dec_mf_by_jid:
            enabled_decoy_jids = set(dec_mf_by_jid.keys())
            decoys_enabled_any = True
        elif has_decoy_flag_col:
            enabled_ab = {
                str(r["ab_key"]) for r in mf_rows
                if _norm_str_cell(r.get("gfp_decoy_enabled")).lower() in ("true", "1", "yes")
            }
            enabled_decoy_jids = {f"DECOY_GFP__decoy_{ak}" for ak in enabled_ab}
            decoys_enabled_any = len(enabled_decoy_jids) > 0
        else:
            # Backward compatibility for legacy manifests without gfp_decoy_enabled column
            enabled_decoy_jids = {f"DECOY_GFP__decoy_{ak}" for ak in mf_ab_keys}
            decoys_enabled_any = any(jid in present_jdirs for jid in enabled_decoy_jids)

        # 1) Manifest-driven target accounting (1-to-1 with manifest; missing dirs explicitly tracked)
        for mrec in mf_rows:
            jid = str(mrec["job_id"])
            panel = str(mrec["panel"])
            ab_key = str(mrec["ab_key"])
            base_panel, tpl_mode = _split_template_panel(panel)
            row_chains = target_chains
            if row_chains is None and "score_ag_chains" in mrec:
                row_chains = _parse_score_ag_chains(_norm_str_cell(mrec.get("score_ag_chains")))
            jdir = present_jdirs.get(jid)
            if jdir is None:
                rows.append(
                    _empty_boltz_record(
                        jid, panel, base_panel, tpl_mode, ab_key,
                        parse_status="MISSING", parse_error="missing_prediction_dir",
                        score_ag_chains=row_chains, mrec=mrec,
                    )
                )
                continue
            rec, stale_reason = _parse_single_boltz_job(
                jdir, jid, panel, base_panel, tpl_mode, ab_key,
                nuclear_keywords=nuclear_keywords,
                score_ag_chains=row_chains,
                mrec=mrec,
                strict_provenance=strict_provenance,
            )
            rows.append(rec)
            if stale_reason is not None:
                out_of_manifest_rows.append({
                    "job_id": jid, "panel": panel, "ab_key": ab_key,
                    "out_of_manifest_reason": stale_reason,
                })

        # 2) Authorized GFP decoys (separated from target rows)
        if decoys_enabled_any:
            for djid in sorted(enabled_decoy_jids):
                dpanel, dab_key = _extract_ab_key(djid)
                dmrec = dec_mf_by_jid.get(djid)
                djdir = present_jdirs.get(djid)
                if djdir is None:
                    if dmrec is not None:
                        decoy_rows.append(
                            _empty_boltz_record(
                                djid, dpanel, dpanel, "default", dab_key,
                                parse_status="MISSING", parse_error="missing_decoy_dir",
                                mrec=dmrec,
                            )
                        )
                    continue
                drec, dstale = _parse_single_boltz_job(
                    djdir, djid, dpanel, dpanel, "default", dab_key,
                    nuclear_keywords=nuclear_keywords,
                    score_ag_chains=None,
                    mrec=dmrec,
                    strict_provenance=strict_provenance if dmrec is not None else False,
                )
                if dstale is not None:
                    out_of_manifest_rows.append({
                        "job_id": djid, "panel": dpanel, "ab_key": dab_key,
                        "out_of_manifest_reason": f"decoy_{dstale}",
                    })
                    decoy_rows.append(drec)
                else:
                    decoy_rows.append(drec)

        # 3) Quarantine any leftover/out-of-manifest directories (including disabled GFP decoys)
        for jid, jdir in present_jdirs.items():
            if jid in mf_jids or jid in enabled_decoy_jids:
                continue
            panel, ab_key = _extract_ab_key(jid)
            base_panel, tpl_mode = _split_template_panel(panel)
            rec, _ = _parse_single_boltz_job(
                jdir, jid, panel, base_panel, tpl_mode, ab_key,
                nuclear_keywords=nuclear_keywords, score_ag_chains=None,
            )
            rec["out_of_manifest_reason"] = (
                "disabled_decoy_leftover" if panel.upper() == "DECOY_GFP" else "not_in_manifest"
            )
            out_of_manifest_rows.append(rec)
    else:
        # Directory-scan mode (no manifest supplied)
        for jid, jdir in present_jdirs.items():
            panel, ab_key = _extract_ab_key(jid)
            base_panel, tpl_mode = _split_template_panel(panel)
            is_decoy = panel.upper() == "DECOY_GFP"
            rec, _ = _parse_single_boltz_job(
                jdir, jid, panel, base_panel, tpl_mode, ab_key,
                nuclear_keywords=nuclear_keywords,
                score_ag_chains=None if is_decoy else target_chains,
            )
            if is_decoy:
                decoy_rows.append(rec)
            else:
                rows.append(rec)

    if out_of_manifest_rows:
        unlisted_csv = out_csv.with_name(out_csv.stem + "_out_of_manifest.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out_of_manifest_rows).to_csv(unlisted_csv, index=False)
        print(f"[WARN] Separated {len(out_of_manifest_rows)} out-of-manifest/stale Boltz-2 job(s) -> {unlisted_csv}")

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(f"No target jobs found under {pred_root}")

    n_failed = int((df["parse_status"] == "FAILED").sum())
    n_missing = int((df["parse_status"] == "MISSING").sum())
    n_stale = int((df["parse_status"] == "STALE_MISMATCH").sum())
    n_partial = int((df["parse_status"] == "PARTIAL").sum())
    if n_failed or n_missing or n_stale or n_partial:
        print(
            f"[WARN] Boltz-2 parse issues: {n_failed} FAILED, {n_missing} MISSING, "
            f"{n_stale} STALE_MISMATCH, {n_partial} PARTIAL out of {len(df)} target job(s)."
        )

    has_decoy = len(decoy_rows) > 0
    if has_decoy:
        dec = pd.DataFrame(decoy_rows).drop_duplicates("ab_key").set_index("ab_key")
        valid_dec = dec[dec["parse_status"].isin(["OK", "PARTIAL"])]
        gb_best = valid_dec["ab_ag_iptm_best"].to_dict()
        gb_mean = valid_dec["ab_ag_iptm_mean"].to_dict()
        gb_f60 = valid_dec["frac_ge_060"].to_dict()
        df["gfp_decoy_iptm_best"] = df["ab_key"].map(gb_best)
        df["gfp_decoy_iptm_mean"] = df["ab_key"].map(gb_mean)
        df["gfp_frac_ge_060"] = df["ab_key"].map(gb_f60)
        df["delta_iptm_gfp"] = (df["ab_ag_iptm_best"] - df["gfp_decoy_iptm_best"]).round(4)
        df["delta_iptm_gfp_mean"] = (df["ab_ag_iptm_mean"] - df["gfp_decoy_iptm_mean"]).round(4)

        def _flag(r):
            gm, gf, gb = r["gfp_decoy_iptm_mean"], r["gfp_frac_ge_060"], r["gfp_decoy_iptm_best"]
            if pd.isna(gm):
                return "NO_DECOY"
            if gm >= sticky_mean_thr or gf >= sticky_frac_thr:
                return "HIGH_STICKY"
            if gb >= 0.75:
                return "OUTLIER_1SAMPLE"
            return "OK"

        df["sticky_ab_flag"] = df.apply(_flag, axis=1)
        decoy_csv = out_csv.with_name(out_csv.stem + "_gfp_decoys.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        dec.reset_index().sort_values("ab_ag_iptm_mean", ascending=False, na_position="last").to_csv(decoy_csv, index=False)
        print(f"Detected {len(dec)} GFP decoy baseline(s) ({len(valid_dec)} valid) -> saved to {decoy_csv}")

    # Auxiliary within-panel diagnostic rank blends (ab_ag_iptm_best stays default sort)
    df["phys_rank_eq3"] = np.nan
    df["b2_rank_mean_pae"] = np.nan
    df["b2_rank_iptm_nac"] = np.nan
    df["b2_rank_iptm_pae_nac"] = np.nan
    for _, idx in df.groupby("panel").groups.items():
        valid_idx = [
            i for i in idx
            if pd.notna(df.loc[i, "ab_ag_iptm_best"]) and pd.notna(df.loc[i, "salt_bridges_best"])
        ]
        if len(valid_idx) >= 2:
            r_ip = np.round((rankdata(df.loc[valid_idx, "ab_ag_iptm_best"]) - 0.5) / len(valid_idx), 10)
            r_sb = np.round((rankdata(df.loc[valid_idx, "salt_bridges_best"]) - 0.5) / len(valid_idx), 10)
            r_gl = np.round((rankdata(-df.loc[valid_idx, "gly_hit_85A_best"].fillna(0)) - 0.5) / len(valid_idx), 10)
            df.loc[valid_idx, "phys_rank_eq3"] = np.round((r_ip + r_sb + r_gl) / 3.0, 6)

        valid_mp = [
            i for i in idx
            if pd.notna(df.loc[i, "ab_ag_iptm_mean"]) and pd.notna(df.loc[i, "min_sym_pae_best"])
        ]
        if len(valid_mp) >= 2:
            r_mean = np.round((rankdata(df.loc[valid_mp, "ab_ag_iptm_mean"]) - 0.5) / len(valid_mp), 10)
            r_pae = np.round((rankdata(-df.loc[valid_mp, "min_sym_pae_best"]) - 0.5) / len(valid_mp), 10)
            df.loc[valid_mp, "b2_rank_mean_pae"] = np.round(0.5 * (r_mean + r_pae), 6)

        valid_mn = [
            i for i in idx
            if pd.notna(df.loc[i, "ab_ag_iptm_mean"]) and pd.notna(df.loc[i, "ab_nac_plddt_median"])
        ]
        if len(valid_mn) >= 2:
            r_mean_n = np.round((rankdata(df.loc[valid_mn, "ab_ag_iptm_mean"]) - 0.5) / len(valid_mn), 10)
            r_nac = np.round((rankdata(df.loc[valid_mn, "ab_nac_plddt_median"]) - 0.5) / len(valid_mn), 10)
            df.loc[valid_mn, "b2_rank_iptm_nac"] = np.round(0.5 * (r_mean_n + r_nac), 6)

        valid_mpn = [
            i for i in idx
            if pd.notna(df.loc[i, "ab_ag_iptm_mean"])
            and pd.notna(df.loc[i, "min_sym_pae_best"])
            and pd.notna(df.loc[i, "ab_nac_plddt_median"])
        ]
        if len(valid_mpn) >= 2:
            r_mean_3 = np.round((rankdata(df.loc[valid_mpn, "ab_ag_iptm_mean"]) - 0.5) / len(valid_mpn), 10)
            r_pae_3 = np.round((rankdata(-df.loc[valid_mpn, "min_sym_pae_best"]) - 0.5) / len(valid_mpn), 10)
            r_nac_3 = np.round((rankdata(df.loc[valid_mpn, "ab_nac_plddt_median"]) - 0.5) / len(valid_mpn), 10)
            df.loc[valid_mpn, "b2_rank_iptm_pae_nac"] = np.round((r_mean_3 + r_pae_3 + r_nac_3) / 3.0, 6)

    scol, asc = _resolve_sort_col(df, sort_by, default_col="ab_ag_iptm_best")
    df = df.sort_values(scol, ascending=asc, na_position="last").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Parsed {len(df)} Boltz-2 target complexes -> {out_csv} (sorted by {scol} {'asc' if asc else 'desc'})")
    show = [
        c for c in [
            "job_id", "parse_status", "pae_status", "best_pair_chains",
            "ab_ag_iptm_best", "ab_ag_iptm_top2", "ab_ag_iptm_mean", "n_ge_060",
            "min_sym_pae_best", "target_ag_iptm_best", "cdr_frac_best", "salt_bridges_best", "gly_hit_85A_best",
        ] if c in df.columns
    ]
    if has_decoy:
        show += ["gfp_decoy_iptm_mean", "sticky_ab_flag"]
    print(df[show].head(25).to_string(index=False))

    n_usable = int(df["parse_status"].isin(["OK", "PARTIAL"]).sum())
    if fail_on_all_failed and n_usable == 0:
        raise RuntimeError(
            f"All {len(df)} expected Boltz-2 target job(s) failed, are missing, or failed provenance verification "
            f"(full diagnostics written to {out_csv})."
        )
    return df

def embed_esm2(seqs, device="cuda"):
    import torch
    from transformers import AutoTokenizer, AutoModel
    uniq = sorted(set(seqs))
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mod = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.bfloat16).eval().to(device)
    out = {}
    with torch.no_grad():
        for i in range(0, len(uniq), 16):
            bs = uniq[i:i+16]
            enc = tok(bs, return_tensors="pt", padding=True, add_special_tokens=True)
            h = mod(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state.to(torch.float16).cpu().numpy()
            for k, s in enumerate(bs):
                out[s] = h[k, 1:1+len(s)]
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def embed_paired_igbert(pairs, device="cuda"):
    import torch
    from transformers import AutoTokenizer, AutoModel
    uniq = sorted(set(pairs))
    tok = AutoTokenizer.from_pretrained("Exscientia/IgBert", do_lower_case=False)
    mod = AutoModel.from_pretrained("Exscientia/IgBert", dtype=torch.bfloat16, add_pooling_layer=False).eval().to(device)
    out = {}
    with torch.no_grad():
        for i in range(0, len(uniq), 24):
            bp = uniq[i:i+24]
            ht = [" ".join(list(h)) for h, _ in bp]
            lt = [" ".join(list(l)) for _, l in bp]
            enc = tok(ht, lt, return_tensors="pt", padding=True, add_special_tokens=True)
            kw = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
            if "token_type_ids" in enc:
                kw["token_type_ids"] = enc["token_type_ids"].to(device)
            h = mod(**kw).last_hidden_state.to(torch.float16).cpu().numpy()
            for k, (vh, vl) in enumerate(bp):
                lh, ll = len(vh), len(vl)
                out[(vh, vl)] = (h[k, 1:1+lh], h[k, 2+lh:2+lh+ll])
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _glycan_chain_id(idx: int, start_ord: int) -> str:
    pool = [chr(c) for c in range(start_ord, ord("Z") + 1)] + [f"G{k}" for k in range(1, 200)]
    return pool[idx]


def index_local_msa_dir(msa_dir: Path) -> dict[str, tuple[Path, str]]:
    """Index local Boltz `.csv` (`key,sequence`) and `.a3m`/`.fasta` MSA files by exact uppercase query sequence.

    Returns `{query_seq: (resolved_path, file_sha256)}`.
    """
    root = Path(msa_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Local MSA directory not found: {root}")
    out: dict[str, tuple[Path, str]] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        suf = fp.suffix.lower()
        qseq = ""
        try:
            if suf == ".csv":
                with open(fp, encoding="utf-8") as fh:
                    hdr = fh.readline().strip().lower()
                    if not hdr.startswith("key,sequence"):
                        continue
                    parts = fh.readline().strip().split(",", 1)
                    if len(parts) == 2:
                        qseq = re.sub(r"[^A-Za-z]", "", parts[1]).upper()
            elif suf in (".a3m", ".fasta", ".fa"):
                buf: list[str] = []
                in_first = False
                with open(fp, encoding="utf-8") as fh:
                    for raw in fh:
                        ln = raw.strip()
                        if not ln:
                            continue
                        if ln.startswith(">"):
                            if in_first:
                                break
                            in_first = True
                        elif in_first:
                            # Strip a3m lowercase insertion chars and gap chars
                            buf.append("".join(c for c in ln if c.isupper()))
                qseq = "".join(buf)
        except Exception:
            continue
        if len(qseq) >= 10 and qseq not in out:
            sha = compute_file_sha256(fp) or ""
            out[qseq] = (fp.resolve(), sha)
    return out


def _resolve_chain_msa(
    seq: str,
    msa_map: dict[str, str] | None,
    msa_mode: str,
    allow_empty_fallback: bool,
) -> str | None:
    if msa_mode == "server":
        return None
    if msa_mode == "empty":
        return "empty"
    if msa_mode == "local":
        hit = (msa_map or {}).get(seq)
        if hit is not None:
            return str(hit)
        if allow_empty_fallback:
            return "empty"
        raise FileNotFoundError(
            f"No local MSA file matched sequence (len={len(seq)}, sha256={hashlib.sha256(seq.encode()).hexdigest()[:12]}). "
            "Supply matching .csv/.a3m in --local_msa_dir, or add --single_sequence_msa to emit `msa: empty` for unmatched chains."
        )
    raise ValueError(f"Unsupported msa_mode={msa_mode!r}; expected 'server', 'local', or 'empty'.")


def write_boltz_yaml(path: Path, vh: str, vl: str, ag_str: str,
                     tpl_cif: str | None = None, tpl_chain_ids: list[str] | None = None,
                     tpl_force: bool = False, tpl_threshold: float = 2.5,
                     add_nglycans: bool = False,
                     msa_map: dict[str, str] | None = None,
                     msa_mode: str = "server",
                     allow_empty_fallback: bool = False):
    """Write Boltz-2 YAML, collapsing identical homooligomer antigen chains into `id: [C, D, E]`.

    `msa_mode`:
      - `"server"`: omit `msa:` (for `boltz predict --use_msa_server`)
      - `"local"`: write `msa: <resolved_path>` per chain from `msa_map` (or `"empty"` if `allow_empty_fallback=True`)
      - `"empty"`: explicitly write `msa: empty` on every protein chain for offline single-sequence mode
    """
    lines = ["version: 1", "sequences:"]

    def _append_protein(id_expr: str, seq: str) -> None:
        msa_val = _resolve_chain_msa(seq, msa_map, msa_mode, allow_empty_fallback)
        lines.extend(["  - protein:", f"      id: {id_expr}", f"      sequence: {seq}"])
        if msa_val is not None:
            lines.append(f"      msa: {msa_val}")

    _append_protein("A", vh)
    _append_protein("B", vl)
    ag_list = ag_str.split("|")
    ag_ids = [chr(ord("C") + ci) for ci in range(len(ag_list))]
    if len(ag_list) > 1 and len(set(ag_list)) == 1:
        _append_protein(f"[{', '.join(ag_ids)}]", ag_list[0])
    else:
        for cid, cs in zip(ag_ids, ag_list):
            _append_protein(cid, cs)
    bonds = []
    if add_nglycans:
        gly_ids = []
        start_ord = ord("C") + len(ag_list)
        for cid, cs in zip(ag_ids, ag_list):
            for mt in re.finditer(r"N(?=[^P][ST])", cs):
                gid = _glycan_chain_id(len(gly_ids), start_ord)
                gly_ids.append(gid)
                bonds.append((cid, mt.start() + 1, gid))
        if gly_ids:
            lines.extend(["  - ligand:", f"      id: [{', '.join(gly_ids)}]", "      ccd: NAG"])
    if tpl_cif and tpl_chain_ids and len(tpl_chain_ids) == len(ag_ids):
        lines.extend([
            "templates:",
            f"  - cif: {tpl_cif}",
            f"    chain_id: [{', '.join(ag_ids)}]",
            f"    template_id: [{', '.join(tpl_chain_ids)}]",
        ])
        if tpl_force:
            lines.extend(["    force: true", f"    threshold: {tpl_threshold}"])
    if bonds:
        lines.append("constraints:")
        for cid, pos1, gid in bonds:
            lines.extend(["  - bond:", f"      atom1: [{cid}, {pos1}, ND2]", f"      atom2: [{gid}, 1, C1]"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def find_nglycan_sequons_1based(seq: str) -> list[int]:
    """Return 1-based positions of canonical N-X-S/T (X != P) N-glycosylation sequons."""
    return [m.start() + 1 for m in re.finditer(r"N(?=[^P][ST])", seq.upper())]


def _norm_rank_exact(x) -> np.ndarray:
    from scipy.stats import rankdata
    arr = np.asarray(x, dtype=np.float64)
    return np.round((rankdata(arr, method="average") - 0.5) / max(1, len(arr)), 10)


def _panel_rank_exact(df: pd.DataFrame, col: str, sign: float = 1.0) -> np.ndarray:
    out = np.full(len(df), np.nan, dtype=np.float64)
    for _, idx in df.groupby("panel", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        vals = df.iloc[pos][col].to_numpy(dtype=np.float64)
        if not np.isnan(vals).any():
            out[pos] = _norm_rank_exact(sign * vals)
    return out


def panel_rank_blend_50_50(
    panels: list[str] | np.ndarray,
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    sign_a: float = 1.0,
    sign_b: float = 1.0,
) -> np.ndarray:
    """Shared exact 50/50 within-panel normalized rank blend (rounded to 8 decimals to preserve exact ties)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    n = len(a)
    if len(panels) != n or len(b) != n:
        raise ValueError("panels, vals_a, and vals_b must have equal length.")
    ra = np.full(n, np.nan, dtype=np.float64)
    rb = np.full(n, np.nan, dtype=np.float64)
    by_p: dict[str, list[int]] = {}
    for i, p in enumerate(panels):
        by_p.setdefault(str(p), []).append(i)
    for idxs in by_p.values():
        pos = np.asarray(idxs, dtype=np.int64)
        va, vb = a[pos], b[pos]
        if not np.isnan(va).any():
            ra[pos] = _norm_rank_exact(sign_a * va)
        if not np.isnan(vb).any():
            rb[pos] = _norm_rank_exact(sign_b * vb)
    return np.round(0.5 * (ra + rb), 8)


def _packaged_resource_path(*parts: str) -> Path | None:
    """Return a filesystem Path to bundled package resources if present."""
    try:
        ref = importlib_resources.files("abagscreen").joinpath("resources", *parts)
        p = Path(str(ref))
        if p.exists():
            return p
    except Exception:
        pass
    local = Path(__file__).resolve().parent / "resources" / Path(*parts)
    return local if local.exists() else None


def resolve_ref_json(ref_json: str | Path) -> Path:
    """Resolve reference antigen JSON from explicit path, repo CWD, or bundled package resources."""
    raw = str(ref_json)
    if raw != "auto":
        p = Path(raw)
        if p.exists():
            return p
        if raw != DEFAULT_REF_JSON_REL:
            raise FileNotFoundError(
                f"Reference antigen JSON not found at {p}. Pass --ref_json auto or a valid file path."
            )
    for cand in (Path(DEFAULT_REF_JSON_REL), Path(__file__).resolve().parents[2] / DEFAULT_REF_JSON_REL):
        if cand.exists():
            return cand
    pkg = _packaged_resource_path("reference_viral_antigens.json")
    if pkg is not None:
        return pkg
    raise FileNotFoundError(
        "Could not locate reference_viral_antigens.json in CWD, repository root, or packaged resources."
    )


def _resolve_template_dir(template_dir: str) -> Path:
    if template_dir != "auto":
        p = Path(template_dir)
        if not p.exists():
            raise FileNotFoundError(f"Template directory not found: {p}")
        return p
    for cand in (
        Path("templates"),
        Path("boltz_c2/templates"),
        Path(__file__).resolve().parents[2] / "templates",
        _packaged_resource_path("templates"),
    ):
        if cand is not None and cand.exists():
            return cand
    return Path("templates")


def list_reference_targets(ref_json: Path) -> None:
    ref_d = json.loads(ref_json.read_text(encoding="utf-8"))
    print(f"Reference targets in {ref_json} ({len(ref_d)} entries):")
    print(f"  {'target_key':24s} {'chains':>6s} {'total_aa':>8s} {'chain_lens':20s} {'N-X-S/T':>7s}  apo_template")
    for k, astr in ref_d.items():
        cs = astr.split("|")
        lens = "|".join(str(len(c)) for c in cs)
        nseq = sum(len(find_nglycan_sequons_1based(c)) for c in cs)
        tpl = DEFAULT_APO_TEMPLATES[k][0] if k in DEFAULT_APO_TEMPLATES else "-"
        print(f"  {k:24s} {len(cs):6d} {sum(len(c) for c in cs):8d} {lens:20s} {nseq:7d}  {tpl}")


def write_chai1_fasta(path: Path, vh: str, vl: str, ag_str: str) -> None:
    """Write Chai-1 multi-chain FASTA (`>protein|name=VH/VL/Ag*`)."""
    lines = [">protein|name=VH", vh, ">protein|name=VL", vl]
    for gi, cs in enumerate(ag_str.split("|")):
        lines.extend([f">protein|name=Ag{gi}", cs])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_custom_dual_checkpoints(
    custom_dir: Path,
    device: str = "cpu",
    expected_d_ab: int = 9216,
    expected_d_ag: int = 1280,
):
    """Load and strictly validate custom few-shot CDRDualEncoderV3 `.pt` checkpoints.

    Security note: uses `torch.load(..., weights_only=False)` for checkpoint metadata dicts; load
    only from trusted, integrity-verified sources. Never falls back to default weights if incompatible.
    """
    cdir = Path(custom_dir)
    if not cdir.exists() or not cdir.is_dir():
        raise FileNotFoundError(f"Custom dual checkpoint directory not found: {cdir}")
    ckpts = sorted(cdir.glob("custom_*_dual_seed*.pt"))
    if not ckpts:
        ckpts = sorted(cdir.glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No .pt checkpoints found in custom directory: {cdir}")

    import torch
    try:
        from .models_v3 import CDRDualEncoderV3
    except ImportError:
        from models_v3 import CDRDualEncoderV3

    mods = []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "state_dict" not in ck or "d_ab" not in ck or "d_ag" not in ck:
            raise ValueError(f"Incompatible checkpoint schema in {p}: missing state_dict/d_ab/d_ag.")
        if ck.get("model_class") not in (None, "CDRDualEncoderV3"):
            raise ValueError(f"Incompatible model_class={ck.get('model_class')!r} in {p}; expected CDRDualEncoderV3.")
        if ck.get("feature_spec") not in (None, "paired_igbert_esm2_v3"):
            raise ValueError(
                f"Incompatible feature_spec={ck.get('feature_spec')!r} in {p}; expected 'paired_igbert_esm2_v3'."
            )
        if int(ck["d_ab"]) != expected_d_ab or int(ck["d_ag"]) != expected_d_ag:
            raise ValueError(
                f"Incompatible feature dimensions in {p}: got (d_ab={ck['d_ab']}, d_ag={ck['d_ag']}), "
                f"expected ({expected_d_ab}, {expected_d_ag})."
            )
        m = CDRDualEncoderV3(
            int(ck["d_ab"]), int(ck["d_ag"]), hidden=int(ck.get("hidden", 320)), dropout=0.45
        ).to(device)
        m.load_state_dict(ck["state_dict"], strict=True)
        mods.append(m.eval())
    return mods


def load_custom_probe_pkl(probe_path: Path, expected_d_ab: int = 9216) -> dict:
    """Load and strictly validate a few-shot L2 linear probe `.pkl` bundle.

    Security note: `pickle.load` can execute arbitrary code on untrusted files; load only trusted,
    integrity-verified probe files. Schema checks below validate structure, not provenance.
    """
    import pickle

    pp = Path(probe_path)
    if not pp.exists() or not pp.is_file():
        raise FileNotFoundError(f"Custom probe file not found: {pp}")
    with open(pp, "rb") as fh:
        bundle = pickle.load(fh)
    if not isinstance(bundle, dict) or "model" not in bundle or not hasattr(bundle["model"], "predict_proba"):
        raise ValueError(f"Incompatible probe bundle in {pp}: expected dict with sklearn 'model' supporting predict_proba.")
    if bundle.get("model_type") not in (None, "l2_linear_probe", "adaptive_dual_proto"):
        raise ValueError(
            f"Incompatible model_type={bundle.get('model_type')!r} in {pp}; "
            "expected 'l2_linear_probe' or 'adaptive_dual_proto'."
        )
    if bundle.get("feature_spec") not in (None, "paired_igbert_esm2_v3"):
        raise ValueError(
            f"Incompatible feature_spec={bundle.get('feature_spec')!r} in {pp}; expected 'paired_igbert_esm2_v3'."
        )
    if "d_ab" in bundle and int(bundle["d_ab"]) != expected_d_ab:
        raise ValueError(f"Incompatible d_ab={bundle['d_ab']} in {pp}; expected {expected_d_ab}.")
    return bundle


def resolve_probe_target_override(
    probe_bundle: dict,
    tmap: dict[str, str],
    force_probe_target: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Verify whether a loaded custom probe may safely override ranking for its target in `tmap`.

    Checks `target_seq_sha256` against the queried target's canonical sequence digest so a probe trained
    on custom antigen A never silently overrides ranking for a different `custom_ag` antigen B.
    Legacy probes missing `target_seq_sha256` emit a clear warning and refuse auto-override for
    `custom_ag` unless `force_probe_target=True`.
    """
    p_tgt = str(probe_bundle.get("target", "custom"))
    p_col = f"probe_{p_tgt}"
    p_sha = _norm_str_cell(probe_bundle.get("target_seq_sha256"))
    warnings: list[str] = []
    if p_tgt not in tmap:
        warnings.append(
            f"[WARN] Custom probe target '{p_tgt}' is not in queried targets {list(tmap.keys())}; "
            f"scores written to '{p_col}' without overriding target ranking."
        )
        return {}, warnings

    t_sha = hashlib.sha256(str(tmap[p_tgt]).encode("utf-8")).hexdigest()
    if p_sha:
        if p_sha == t_sha:
            return {p_tgt: p_col}, warnings
        warnings.append(
            f"[WARN] Custom probe target_seq_sha256 mismatch for '{p_tgt}' "
            f"(probe={p_sha[:12]}, queried={t_sha[:12]}); refusing to override ranking "
            f"(scores written to '{p_col}' only)."
        )
        return {}, warnings

    # Legacy probe bundle lacking target_seq_sha256
    if p_tgt == "custom_ag" and not force_probe_target:
        warnings.append(
            f"[WARN] Legacy custom probe lacks 'target_seq_sha256' for ambiguous target 'custom_ag'; "
            f"refusing automatic ranking override (pass --force_probe_target to override explicitly)."
        )
        return {}, warnings

    warnings.append(
        f"[WARN] Legacy custom probe for '{p_tgt}' lacks 'target_seq_sha256'; "
        f"re-export with v0.2.4+ finetune_fewshot.py to enable sequence-digest verification."
    )
    return {p_tgt: p_col}, warnings


def score_custom_probe(probe_bundle: dict, ab_vecs: np.ndarray) -> np.ndarray:
    """Score antibodies with a loaded few-shot probe bundle and return positive probabilities.

    Legacy `l2_linear_probe` bundles apply global L2 normalization (`input_norm="l2"`, default),
    while `adaptive_dual_proto` bundles operate directly on raw 9,216-d features (`input_norm="none"`).
    """
    X = np.asarray(ab_vecs, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    expected = probe_bundle.get("d_ab")
    if expected is not None and X.shape[1] != int(expected):
        raise ValueError(f"Probe expected {expected} antibody features, got {X.shape[1]}.")
    default_norm = "none" if probe_bundle.get("model_type") == "adaptive_dual_proto" else "l2"
    input_norm = str(probe_bundle.get("input_norm", default_norm)).lower()
    if input_norm == "none":
        X_in = X
    elif input_norm == "l2":
        X_in = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    else:
        raise ValueError(f"Unsupported probe input_norm={input_norm!r}; expected 'l2' or 'none'.")
    probs = probe_bundle["model"].predict_proba(X_in)[:, 1]
    return np.asarray(probs, dtype=np.float64)


def _check_unique_keys(df: pd.DataFrame, keys: list[str], label: str) -> None:
    dups = df[df.duplicated(subset=keys, keep=False)]
    if len(dups) > 0:
        sample = dups[keys].head(5).to_dict("records")
        raise ValueError(f"Duplicate join keys {keys} in {label} ({len(dups)} rows), examples: {sample}")


def fuse_dual_model_scores(
    boltz_csv: Path, chai1_csv: Path, out_csv: Path,
    sort_by: str = "auto", b2_high_thr: float = 0.60, c1_high_thr: float = 0.25,
    manifest_csv: Path | None = None,
    strict_provenance: bool = False,
) -> pd.DataFrame:
    """Outer-join dual-model 50/50 rank fusion of Boltz-2.2.1 and Chai-1 v2 scores.

    Preserves all candidates (including single-model and failed rows), checks key uniqueness,
    validates shared `sequence_digest` / engine `input_digest` provenance before merging,
    performs per-row mapping so mixed normal panels and `--dual_template_mode` (`_notpl`/`_tpl`)
    panels align cleanly against untemplated Chai-1 runs in the same batch, preserves a single
    `job_id` column and separate `parse_status` / `pae_status` / `fusion_status` columns,
    separates out-of-manifest or digest-mismatched rows, computes strict dual-fusion columns
    ONLY on `BOTH_OK` rows, and records single-model fallback ranks separately.
    """
    b2, c1 = _read_csv_preserve_ids(Path(boltz_csv)), _read_csv_preserve_ids(Path(chai1_csv))
    b2_best = "ab_ag_iptm_best" if "ab_ag_iptm_best" in b2.columns else "iptm_best"
    b2_mean = "ab_ag_iptm_mean" if "ab_ag_iptm_mean" in b2.columns else "iptm_mean"
    b2_pae = "min_sym_pae_best" if "min_sym_pae_best" in b2.columns else ("min_pae_best" if "min_pae_best" in b2.columns else None)
    if b2_best not in b2.columns or "c1_iptm_best" not in c1.columns:
        raise ValueError("Need Boltz-2 `ab_ag_iptm_best`/`iptm_best` and Chai-1 `c1_iptm_best`.")

    # Normalize panel / ab_key / base_panel / template_mode / job_id columns cleanly
    for df_, lbl in ((b2, "boltz_csv"), (c1, "chai1_csv")):
        if not {"panel", "ab_key"}.issubset(df_.columns):
            if "job_id" in df_.columns:
                parsed = df_["job_id"].astype(str).map(_extract_ab_key)
                df_["panel"] = [p for p, _ in parsed]
                df_["ab_key"] = [a for _, a in parsed]
            else:
                raise ValueError(f"Need (panel, ab_key) or job_id columns in {lbl}.")
        df_["panel"] = df_["panel"].astype(str)
        df_["ab_key"] = df_["ab_key"].astype(str)
        bp_tm = df_["panel"].map(_split_template_panel)
        df_["base_panel"] = [bp for bp, _ in bp_tm]
        df_["template_mode"] = [tm for _, tm in bp_tm]
        if "job_id" not in df_.columns:
            df_["job_id"] = df_["panel"] + "__" + df_["ab_key"]
        else:
            df_["job_id"] = df_["job_id"].fillna(df_["panel"] + "__" + df_["ab_key"]).astype(str)

    _check_unique_keys(b2, ["panel", "ab_key"], "boltz_csv")
    _check_unique_keys(c1, ["panel", "ab_key"], "chai1_csv")

    c1_val_cols = [c for c in c1.columns if c.startswith("c1_")]
    c1_extra_prov = [c for c in ("chai1_config_digest",) if c in c1.columns]
    out_of_manifest_rows: list[dict] = []

    if manifest_csv is not None:
        mf = _read_csv_preserve_ids(Path(manifest_csv))
        if not {"panel", "ab_key"}.issubset(mf.columns):
            raise ValueError(f"manifest_csv {manifest_csv} must contain 'panel' and 'ab_key' columns.")
        mf["panel"] = mf["panel"].astype(str)
        mf["ab_key"] = mf["ab_key"].astype(str)
        _check_unique_keys(mf, ["panel", "ab_key"], "manifest_csv")
        bp_tm = mf["panel"].map(_split_template_panel)
        mf["base_panel"] = [bp for bp, _ in bp_tm]
        mf["template_mode"] = [tm for _, tm in bp_tm]
        if "job_id" not in mf.columns:
            mf["job_id"] = mf["panel"] + "__" + mf["ab_key"]
        else:
            mf["job_id"] = mf["job_id"].fillna(mf["panel"] + "__" + mf["ab_key"]).astype(str)

        mf_by_key = {(str(r["panel"]), str(r["ab_key"])): r for r in mf.to_dict("records")}
        b2_keep_idx: list[int] = []
        for idx, rec in enumerate(b2.to_dict("records")):
            k = (str(rec["panel"]), str(rec["ab_key"]))
            mrec = mf_by_key.get(k)
            if mrec is None:
                rec["out_of_manifest_source"] = "boltz2"
                rec["out_of_manifest_reason"] = "not_in_manifest"
                out_of_manifest_rows.append(rec)
                continue
            mismatch_reason = None
            for dfld in ("sequence_digest", "boltz_config_digest", "input_digest"):
                exp_d = _norm_str_cell(mrec.get(dfld))
                got_d = _norm_str_cell(rec.get(dfld))
                if exp_d and got_d and got_d != exp_d:
                    mismatch_reason = f"boltz2_{dfld}_mismatch"
                    break
                if strict_provenance and exp_d and not got_d:
                    mismatch_reason = f"boltz2_missing_{dfld}"
                    break
            if mismatch_reason is not None:
                rec["out_of_manifest_source"] = "boltz2"
                rec["out_of_manifest_reason"] = mismatch_reason
                out_of_manifest_rows.append(rec)
                continue
            b2_keep_idx.append(idx)
        b2_in = b2.iloc[b2_keep_idx].copy()

        b2_drop = [
            c for c in ("job_id", "base_panel", "template_mode", "input_name", "sequence_digest", "boltz_config_digest", "input_digest")
            if c in b2_in.columns and c in mf.columns
        ]
        m = mf.merge(b2_in.drop(columns=b2_drop), on=["panel", "ab_key"], how="left")
    else:
        m = b2.copy()

    # Build per-row Chai-1 lookup indexes: exact (panel, ab_key) first, then default-mode (base_panel, ab_key)
    c1_exact: dict[tuple[str, str], int] = {
        (str(p), str(a)): idx for idx, (p, a) in enumerate(zip(c1["panel"], c1["ab_key"]))
    }
    c1_default = c1[c1["template_mode"] == "default"]
    if len(c1_default) > 0:
        _check_unique_keys(c1_default, ["base_panel", "ab_key"], "chai1_csv (default base_panel)")
    c1_base: dict[tuple[str, str], int] = {
        (str(bp), str(a)): int(idx)
        for idx, bp, a in zip(c1_default.index, c1_default["base_panel"], c1_default["ab_key"])
    }

    has_m_seq_dig = "sequence_digest" in m.columns
    has_c1_seq_dig = "sequence_digest" in c1.columns
    matched_c1_indices: set[int] = set()
    rejected_c1_reasons: dict[int, str] = {}
    c1_match_idx: list[int | None] = []
    for row_i, (p, bp, tm, a) in enumerate(zip(m["panel"], m["base_panel"], m["template_mode"], m["ab_key"])):
        hit = c1_exact.get((str(p), str(a)))
        if hit is None and str(tm) in ("notpl", "tpl"):
            hit = c1_base.get((str(bp), str(a)))
        if hit is not None:
            exp_seq = _norm_str_cell(m.iloc[row_i]["sequence_digest"]) if has_m_seq_dig else ""
            got_seq = _norm_str_cell(c1.iloc[hit]["sequence_digest"]) if has_c1_seq_dig else ""
            if exp_seq and got_seq and got_seq != exp_seq:
                rejected_c1_reasons[hit] = "chai1_sequence_digest_mismatch"
                hit = None
            elif strict_provenance and exp_seq and not got_seq:
                rejected_c1_reasons[hit] = "chai1_missing_sequence_digest"
                hit = None
        if hit is not None:
            matched_c1_indices.add(hit)
        c1_match_idx.append(hit)

    for col in c1_val_cols + c1_extra_prov:
        m[col] = [c1.iloc[i][col] if i is not None else np.nan for i in c1_match_idx]
    if "input_digest" in c1.columns:
        m["chai1_input_digest"] = [
            _norm_str_cell(c1.iloc[i]["input_digest"]) if i is not None else "" for i in c1_match_idx
        ]

    # Handle Chai-1 rows not matched to any left row (or rejected by provenance mismatch)
    unmatched_indices = [i for i in range(len(c1)) if i not in matched_c1_indices]
    if unmatched_indices:
        for i in unmatched_indices:
            rec = c1.iloc[i].to_dict()
            if manifest_csv is not None or i in rejected_c1_reasons:
                rec["out_of_manifest_source"] = "chai1"
                rec["out_of_manifest_reason"] = rejected_c1_reasons.get(i, "not_in_manifest")
                out_of_manifest_rows.append(rec)
            else:
                row_d = {
                    "job_id": str(rec["job_id"]),
                    "panel": str(rec["panel"]),
                    "base_panel": str(rec["base_panel"]),
                    "template_mode": str(rec["template_mode"]),
                    "ab_key": str(rec["ab_key"]),
                }
                if "sequence_digest" in rec:
                    row_d["sequence_digest"] = rec["sequence_digest"]
                for col in c1_val_cols + c1_extra_prov:
                    row_d[col] = rec[col]
                if "input_digest" in rec:
                    row_d["chai1_input_digest"] = _norm_str_cell(rec["input_digest"])
                m = pd.concat([m, pd.DataFrame([row_d])], ignore_index=True)

    if out_of_manifest_rows:
        oom_csv = out_csv.with_name(out_csv.stem + "_out_of_manifest.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out_of_manifest_rows).to_csv(oom_csv, index=False)
        print(f"[WARN] Separated {len(out_of_manifest_rows)} out-of-manifest/mismatched fusion row(s) -> {oom_csv}")

    m = m.reset_index(drop=True)
    if len(m) == 0:
        raise RuntimeError(f"No rows found after merging {boltz_csv} and {chai1_csv}.")
    if "job_id" not in m.columns:
        m["job_id"] = m["panel"].astype(str) + "__" + m["ab_key"].astype(str)
    else:
        m["job_id"] = m["job_id"].fillna(m["panel"].astype(str) + "__" + m["ab_key"].astype(str)).astype(str)

    # Coerce numeric score columns safely so corrupt text / ±inf / out-of-range pLDDT never crashes fusion
    for ncol in (
        b2_best, b2_mean, b2_pae, "c1_iptm_best", "c1_iptm_mean", "c1_min_pae_best",
        "target_ag_iptm_best", "target_ag_iptm_mean", "c1_target_iptm_best", "c1_target_iptm_mean",
    ):
        if ncol and ncol in m.columns:
            vals = pd.to_numeric(m[ncol], errors="coerce")
            vals = vals.where(np.isfinite(vals), np.nan)
            m[ncol] = vals
    for pcol in ("ab_nac_plddt_median", "ab_plddt_median", "c1_ab_nac_plddt_median", "c1_ab_plddt_median"):
        if pcol in m.columns:
            vals = pd.to_numeric(m[pcol], errors="coerce")
            vals = vals.where(np.isfinite(vals) & (vals >= 0.0) & (vals <= 1.0), np.nan)
            m[pcol] = vals

    b2_status_ok = (
        ~m["parse_status"].isin(["FAILED", "MISSING", "STALE_MISMATCH"])
        if "parse_status" in m.columns else pd.Series(True, index=m.index)
    )
    b2_ok = m[b2_best].notna() & b2_status_ok
    c1_ok = m["c1_iptm_best"].notna()
    both_ok = b2_ok & c1_ok
    m["fusion_status"] = np.where(
        both_ok, "BOTH_OK",
        np.where(b2_ok, "B2_ONLY", np.where(c1_ok, "C1_ONLY", "BOTH_FAILED")),
    )

    for col in ("dual_raw_iptm_50_50", "dual_pooled_rank_50_50", "dual_panel_rank_50_50"):
        m[col] = np.nan
    if b2_mean in m.columns and "c1_iptm_mean" in m.columns:
        m["dual_raw_mean_50_50"] = np.nan
        m["dual_panel_rank_mean_50_50"] = np.nan
    if b2_pae and "c1_min_pae_best" in m.columns:
        m["dual_panel_rank_pae_50_50"] = np.nan
    if "ab_nac_plddt_median" in m.columns and "c1_ab_nac_plddt_median" in m.columns:
        m["dual_panel_rank_nac_50_50"] = np.nan
    if "target_ag_iptm_mean" in m.columns and "c1_target_iptm_mean" in m.columns:
        m["target_dual_raw_mean_50_50"] = np.nan

    # Compute strict dual-model fusion columns ONLY on BOTH_OK rows
    if both_ok.any():
        sub = m.loc[both_ok].copy()
        m.loc[both_ok, "dual_raw_iptm_50_50"] = np.round(0.5 * (sub[b2_best] + sub["c1_iptm_best"]), 4)
        m.loc[both_ok, "dual_pooled_rank_50_50"] = np.round(
            0.5 * (_norm_rank_exact(sub[b2_best]) + _norm_rank_exact(sub["c1_iptm_best"])), 8
        )
        m.loc[both_ok, "dual_panel_rank_50_50"] = panel_rank_blend_50_50(
            sub["panel"].tolist(), sub[b2_best].to_numpy(float), sub["c1_iptm_best"].to_numpy(float)
        )
        if b2_mean in m.columns and "c1_iptm_mean" in m.columns:
            both_mean = both_ok & m[b2_mean].notna() & m["c1_iptm_mean"].notna()
            if both_mean.any():
                sub_m = m.loc[both_mean]
                m.loc[both_mean, "dual_raw_mean_50_50"] = np.round(
                    0.5 * (sub_m[b2_mean] + sub_m["c1_iptm_mean"]), 4
                )
                m.loc[both_mean, "dual_panel_rank_mean_50_50"] = panel_rank_blend_50_50(
                    sub_m["panel"].tolist(), sub_m[b2_mean].to_numpy(float), sub_m["c1_iptm_mean"].to_numpy(float)
                )
        if b2_pae and "c1_min_pae_best" in m.columns:
            both_pae = both_ok & m[b2_pae].notna() & m["c1_min_pae_best"].notna()
            if both_pae.any():
                sub_p = m.loc[both_pae]
                m.loc[both_pae, "dual_panel_rank_pae_50_50"] = panel_rank_blend_50_50(
                    sub_p["panel"].tolist(), sub_p[b2_pae].to_numpy(float), sub_p["c1_min_pae_best"].to_numpy(float),
                    sign_a=-1.0, sign_b=-1.0,
                )
        if "ab_nac_plddt_median" in m.columns and "c1_ab_nac_plddt_median" in m.columns:
            both_nac = both_ok & m["ab_nac_plddt_median"].notna() & m["c1_ab_nac_plddt_median"].notna()
            if both_nac.any():
                sub_n = m.loc[both_nac]
                m.loc[both_nac, "dual_panel_rank_nac_50_50"] = panel_rank_blend_50_50(
                    sub_n["panel"].tolist(),
                    sub_n["ab_nac_plddt_median"].to_numpy(float),
                    sub_n["c1_ab_nac_plddt_median"].to_numpy(float),
                )
        if "target_ag_iptm_mean" in m.columns and "c1_target_iptm_mean" in m.columns:
            both_tm = both_ok & m["target_ag_iptm_mean"].notna() & m["c1_target_iptm_mean"].notna()
            if both_tm.any():
                sub_tm = m.loc[both_tm]
                m.loc[both_tm, "target_dual_raw_mean_50_50"] = np.round(
                    0.5 * (sub_tm["target_ag_iptm_mean"] + sub_tm["c1_target_iptm_mean"]), 4
                )

    # Explicit single-model fallback ranking column (never mixed into dual_panel_rank_50_50)
    m["fallback_rank_score"] = m["dual_panel_rank_50_50"].copy()
    m["score_source"] = np.where(both_ok, "dual_panel_rank_50_50", "none")
    b2_only_mask = m["fusion_status"] == "B2_ONLY"
    c1_only_mask = m["fusion_status"] == "C1_ONLY"
    if b2_only_mask.any():
        b2_valid = m.loc[b2_ok]
        b2_ranks = pd.Series(_panel_rank_exact(b2_valid, b2_best), index=b2_valid.index)
        m.loc[b2_only_mask, "fallback_rank_score"] = np.round(b2_ranks.loc[b2_only_mask], 8)
        m.loc[b2_only_mask, "score_source"] = "b2_only_panel_rank"
    if c1_only_mask.any():
        c1_valid = m.loc[c1_ok]
        c1_ranks = pd.Series(_panel_rank_exact(c1_valid, "c1_iptm_best"), index=c1_valid.index)
        m.loc[c1_only_mask, "fallback_rank_score"] = np.round(c1_ranks.loc[c1_only_mask], 8)
        m.loc[c1_only_mask, "score_source"] = "c1_only_panel_rank"

    ag_flags = []
    for st, b, c in zip(m["fusion_status"], m[b2_best], m["c1_iptm_best"]):
        if st == "B2_ONLY":
            ag_flags.append("SINGLE_MODEL_B2")
        elif st == "C1_ONLY":
            ag_flags.append("SINGLE_MODEL_C1")
        elif st == "BOTH_FAILED":
            ag_flags.append("FAILED")
        elif b >= b2_high_thr and c >= c1_high_thr:
            ag_flags.append("BOTH_HIGH")
        elif b >= b2_high_thr:
            ag_flags.append("B2_ONLY_CHECK")
        elif c >= c1_high_thr:
            ag_flags.append("C1_ONLY_CHECK")
        else:
            ag_flags.append("BOTH_LOW")
    m["agreement_flag"] = ag_flags

    scol, asc = _resolve_sort_col(m, sort_by, default_col="dual_panel_rank_50_50")
    m = m.sort_values(scol, ascending=asc, na_position="last").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out_csv, index=False)

    n_tot = len(m)
    n_both = int((m["fusion_status"] == "BOTH_OK").sum())
    n_b2 = int((m["fusion_status"] == "B2_ONLY").sum())
    n_c1 = int((m["fusion_status"] == "C1_ONLY").sum())
    n_fail = int((m["fusion_status"] == "BOTH_FAILED").sum())
    cov = 100.0 * n_both / max(1, n_tot)
    print(
        f"Dual-model fusion -> {out_csv} (sorted by {scol} {'asc' if asc else 'desc'}) | "
        f"total={n_tot}, BOTH_OK={n_both} ({cov:.1f}%), B2_ONLY={n_b2}, C1_ONLY={n_c1}, BOTH_FAILED={n_fail}"
    )
    show = [
        c for c in [
            "panel", "ab_key", "parse_status", "pae_status", "fusion_status", b2_best, "c1_iptm_best",
            "dual_panel_rank_50_50", "fallback_rank_score", "score_source", "agreement_flag", "sticky_ab_flag",
        ] if c in m.columns
    ]
    print(m[show].head(20).to_string(index=False))
    return m


def main():
    ap = argparse.ArgumentParser(description="AbAgScreen two-stage antibody-antigen screening CLI")
    ap.add_argument("--list_targets", action="store_true", help="List built-in reference antigen keys and exit")
    ap.add_argument("--ref_json", default="auto",
                    help="Reference antigen JSON path (default: auto -> CWD data/processed/ or packaged resource)")
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--input", default=None, help="CSV with columns: name (optional), vh, vl")
    ap.add_argument("--targets", nargs="*", default=["EBV_gB", "EBV_gH_gL_gp42", "EBV_EBNA1_DBD", "CHIKV_E2_AB_trimer"])
    ap.add_argument("--custom_ag", default=None, help="Custom antigen sequence (use '|' between chains)")
    ap.add_argument("--use_prod", action="store_true",
                    help="Use replay-adapted v3_prod_dual_seed*.pt (prefer default zero-shot for EBNA1/gB)")
    ap.add_argument("--custom_dual_dir", default=None,
                    help="Directory containing custom few-shot CDRDualEncoderV3 .pt checkpoints from finetune_fewshot.py")
    ap.add_argument("--custom_probe_pkl", default=None,
                    help="Path to a few-shot probe .pkl (l2_linear_probe or adaptive_dual_proto) exported by finetune_fewshot.py")
    ap.add_argument("--force_probe_target", action="store_true",
                    help="Explicitly allow a legacy custom_ag probe lacking target_seq_sha256 to override target ranking")
    ap.add_argument("--local_msa_dir", default=None,
                    help="Directory of precomputed local Boltz .csv or .a3m MSA files matched by chain sequence (offline mode)")
    ap.add_argument("--single_sequence_msa", action="store_true",
                    help="Emit explicit `msa: empty` in Boltz-2 YAMLs for offline single-sequence mode (or as fallback for chains missing from --local_msa_dir)")
    ap.add_argument("--repair_fr4", action="store_true",
                    help="Opt-in conservative repair of canonical 1-bp VL J-C junction FR4 frameshifts (strict no-op on intact VL)")
    ap.add_argument("--skip_stage1", action="store_true",
                    help="Skip Stage-1 sequence scoring (e.g., for known binders) and directly emit Stage-2 inputs")
    ap.add_argument("--dedup_clonotypes", action="store_true",
                    help="Cluster input antibodies into clonotypes (CDR-H3 + VH identity) and run Stage 1/2 on one representative per cluster")
    ap.add_argument("--clonotype_h3_id", type=float, default=0.85,
                    help="Minimum CDR-H3 sequence identity for --dedup_clonotypes (default 0.85)")
    ap.add_argument("--clonotype_vh_id", type=float, default=0.80,
                    help="Minimum full VH sequence identity for --dedup_clonotypes (default 0.80)")
    ap.add_argument("--clonotype_allow_len_diff", action="store_true",
                    help="Allow CDR-H3 length differences during --dedup_clonotypes clustering")
    ap.add_argument("--clonotype_count_col", default=None,
                    help="Optional numeric abundance column used to pick the most expanded representative per clonotype")
    ap.add_argument("--no_bg_margin", action="store_true",
                    help="Disable fixed cross-family background panel baseline debiasing (bg_rel_margin_*) in Stage 1")
    ap.add_argument("--bg_panel_json", default=None,
                    help="Optional JSON mapping custom background antigen names to sequences for bg_rel_margin_*")
    ap.add_argument("--idr_window_scan", action="store_true",
                    help="Enable sliding-window Stage-1 scan for intrinsically disordered regions (e.g., EBV_EBNA1_1_120)")
    ap.add_argument("--idr_win_size", type=int, default=60,
                    help="Sliding window length (aa) for --idr_window_scan (default 60)")
    ap.add_argument("--idr_win_stride", type=int, default=20,
                    help="Sliding window stride (aa) for --idr_window_scan (default 20)")
    ap.add_argument("--rank_by", default="hybrid", choices=STAGE1_RANK_CHOICES,
                    help="Stage-1 column used for --top_k selection (default: hybrid; alternatives: rel_margin, bg_rel_margin, idr_win_dual_bg_margin, idr_win_dual_max)")
    ap.add_argument("--w_msmc", type=float, default=0.45)
    ap.add_argument("--out", default="results/stage1_v3_scores.csv")
    ap.add_argument("--emit_boltz_dir", default=None, help="Emit Boltz-2 YAMLs for top-K Stage-1 hits per target")
    ap.add_argument("--emit_chai1_dir", default=None, help="Emit Chai-1 FASTAs for top-K Stage-1 hits per target")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--template_dir", default="auto", help="Apo template directory (default: auto -> templates/)")
    ap.add_argument("--template_cif", default=None, help="Custom apo template .cif (used with --custom_ag)")
    ap.add_argument("--template_chains", nargs="*", default=None)
    ap.add_argument("--template_force", action="store_true", help="Set force: true on attached templates")
    ap.add_argument("--template_threshold", type=float, default=2.5)
    ap.add_argument("--dual_template_mode", "--dual_template", dest="dual_template_mode", action="store_true",
                    help="Emit both un-templated and force:true apo-templated YAMLs when an apo template exists")
    ap.add_argument("--no_templates", action="store_true", help="Emit un-templated Boltz-2 YAMLs")
    ap.add_argument("--add_nglycans", action="store_true",
                    help="Attach covalent NAG (Asn ND2 -> NAG C1) at N-X-S/T sequons (recommended for epitope mapping on hyper-glycosylated antigens, not binary ranking)")
    ap.add_argument("--emit_decoy_gfp", action="store_true",
                    help="Emit DECOY_GFP (1EMA, 221 aa) YAML per unique candidate Ab for multi-sample stickiness flag")
    ap.add_argument("--clean_emit_dir", action="store_true",
                    help="Remove existing .yaml/.fasta files in emit dirs before writing the new batch")
    ap.add_argument("--parse_boltz_dir", default=None,
                    help="Parse Boltz-2 output directory into strict Ab<->Ag ipTM + pAE + contact CSV")
    ap.add_argument("--prepare_boltz_dir", default=None,
                    help="Quarantine stale/mismatched Boltz-2 job directories against --manifest_csv before running boltz predict")
    ap.add_argument("--stamp_boltz_dir", default=None,
                    help="Stamp _abagscreen_provenance.json sidecars into Boltz-2 job directories matching --manifest_csv")
    ap.add_argument("--score_ag_chains", default=None,
                    help="Optional comma-separated antigen chain IDs (e.g., 'C' or 'C,D') for target-chain-scoped columns alongside all-antigen metrics")
    ap.add_argument("--strict_provenance", action="store_true",
                    help="Require matching provenance sidecars and sequence/config digests during Boltz-2 parse and dual-model fusion")
    ap.add_argument("--boltz_samples", type=int, default=None,
                    help="Optional Boltz-2 diffusion sample count recorded in stage2_manifest.csv for config provenance")
    ap.add_argument("--boltz_steps", type=int, default=None,
                    help="Optional Boltz-2 sampling steps recorded in stage2_manifest.csv for config provenance")
    ap.add_argument("--boltz_recycles", type=int, default=None,
                    help="Optional Boltz-2 recycling steps recorded in stage2_manifest.csv for config provenance")
    ap.add_argument("--boltz_seed", type=int, default=None,
                    help="Optional Boltz-2 random seed recorded in stage2_manifest.csv for config provenance")
    ap.add_argument("--fuse_boltz_csv", default=None, help="Boltz-2 parsed CSV for dual-model 50/50 rank fusion")
    ap.add_argument("--fuse_chai1_csv", default=None, help="Chai-1 CSV (from run_chai1.py) for dual-model rank fusion")
    ap.add_argument("--manifest_csv", default=None,
                    help="Optional Stage-2 manifest CSV to preserve BOTH_FAILED candidates during dual-model fusion")
    ap.add_argument("--b2_high_thr", type=float, default=0.60)
    ap.add_argument("--c1_high_thr", type=float, default=0.25)
    ap.add_argument("--sort_by", default="auto",
                    help="Sort column (auto -> ab_ag_iptm_best for --parse_boltz_dir, dual_panel_rank_50_50 for --fuse_boltz_csv; Boltz-2 parse alternatives: b2_rank_mean_pae, b2_rank_iptm_pae_nac, b2_rank_iptm_nac, ab_nac_plddt_median, ab_ag_iptm_mean, ab_ag_iptm_top2, min_sym_pae_best, target_ag_iptm_best, phys_rank_eq3, delta_iptm_gfp_mean; dual-model fusion alternatives: dual_raw_mean_50_50, dual_panel_rank_nac_50_50)")
    ap.add_argument("--sticky_mean_thr", type=float, default=0.55,
                    help="Multi-sample GFP mean ipTM threshold for HIGH_STICKY flag (default 0.55)")
    ap.add_argument("--sticky_frac_thr", type=float, default=0.50,
                    help="Multi-sample GFP fraction >=0.60 threshold for HIGH_STICKY flag (default 0.50)")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    args = ap.parse_args()

    if args.list_targets:
        list_reference_targets(resolve_ref_json(args.ref_json))
        return
    if args.prepare_boltz_dir:
        if not args.manifest_csv:
            raise ValueError("--prepare_boltz_dir requires --manifest_csv.")
        rec = reconcile_boltz_out_dir(Path(args.prepare_boltz_dir), Path(args.manifest_csv))
        print(
            f"Prepared Boltz-2 output dir '{args.prepare_boltz_dir}': "
            f"reused={len(rec['reused'])}, quarantined={len(rec['quarantined'])}"
            + (f" -> {rec['quarantine_dir']}" if rec["quarantine_dir"] else "")
        )
        return
    if args.stamp_boltz_dir:
        if not args.manifest_csv:
            raise ValueError("--stamp_boltz_dir requires --manifest_csv.")
        st = stamp_boltz_provenance(Path(args.stamp_boltz_dir), Path(args.manifest_csv))
        print(
            f"Stamped Boltz-2 provenance in '{args.stamp_boltz_dir}': "
            f"stamped={len(st['stamped'])}, kept_existing={len(st['skipped_existing'])}, missing={len(st['missing'])}"
        )
        return
    if args.fuse_boltz_csv or args.fuse_chai1_csv:
        if not (args.fuse_boltz_csv and args.fuse_chai1_csv):
            raise ValueError("Provide BOTH --fuse_boltz_csv and --fuse_chai1_csv.")
        fuse_dual_model_scores(
            Path(args.fuse_boltz_csv), Path(args.fuse_chai1_csv), Path(args.out),
            sort_by=args.sort_by, b2_high_thr=args.b2_high_thr, c1_high_thr=args.c1_high_thr,
            manifest_csv=Path(args.manifest_csv) if args.manifest_csv else None,
            strict_provenance=args.strict_provenance,
        )
        return
    if args.parse_boltz_dir:
        parse_boltz_outputs(
            Path(args.parse_boltz_dir), Path(args.out), sort_by=args.sort_by,
            sticky_mean_thr=args.sticky_mean_thr, sticky_frac_thr=args.sticky_frac_thr,
            manifest_csv=Path(args.manifest_csv) if args.manifest_csv else None,
            score_ag_chains=args.score_ag_chains,
            strict_provenance=args.strict_provenance,
            fail_on_all_failed=True,
        )
        return
    if not args.input:
        raise ValueError("Provide --input CSV or --parse_boltz_dir DIR.")
    if args.use_prod and args.custom_dual_dir:
        raise ValueError("Specify either --use_prod or --custom_dual_dir, not both.")

    df = validate_antibody_dataframe(_read_csv_preserve_ids(Path(args.input)), source=str(args.input))
    if args.repair_fr4:
        df, fr4_counts = apply_optional_fr4_repair(df)
        print(f"Optional VL FR4 QC (--repair_fr4): {fr4_counts}")
    name_to_slug = validate_unique_job_names(df["name"].tolist(), source=str(args.input))
    ref_d: dict[str, str] = {}
    try:
        ref_d = json.loads(resolve_ref_json(args.ref_json).read_text(encoding="utf-8"))
    except FileNotFoundError:
        if not args.custom_ag:
            raise
    if args.custom_ag:
        tmap = {"custom_ag": "|".join(clean_seq(c) for c in args.custom_ag.split("|") if str(c).strip())}
    else:
        missing_t = [k for k in args.targets if k not in ref_d]
        if missing_t:
            raise KeyError(f"Unknown target key(s): {missing_t}. Run --list_targets to see built-in keys.")
        tmap = {k: ref_d[k] for k in args.targets}

    if args.dedup_clonotypes:
        n_before = len(df)
        reps_df, clono_map = deduplicate_clonotypes(
            df,
            cdrh3_identity=args.clonotype_h3_id,
            vh_identity=args.clonotype_vh_id,
            same_h3_len=(not args.clonotype_allow_len_diff),
            count_col=args.clonotype_count_col,
        )
        if args.skip_stage1 and args.out == "results/stage1_v3_scores.csv" and (args.emit_boltz_dir or args.emit_chai1_dir):
            base_dir = Path(args.emit_boltz_dir or args.emit_chai1_dir).parent
            clono_out = base_dir / "clonotypes.csv"
        else:
            out_p = Path(args.out)
            clono_out = out_p.with_name(out_p.stem + "_clonotypes.csv")
        clono_out.parent.mkdir(parents=True, exist_ok=True)
        clono_map.to_csv(clono_out, index=False)
        df = reps_df
        name_to_slug = validate_unique_job_names(df["name"].tolist(), source=str(args.input))
        print(
            f"Clonotype deduplication (--dedup_clonotypes, h3_id>={args.clonotype_h3_id:.2f}, "
            f"vh_id>={args.clonotype_vh_id:.2f}): {n_before} -> {len(df)} representatives | map -> {clono_out}"
        )

    has_clono = "clonotype_cluster_id" in df.columns and "clonotype_size" in df.columns
    if args.skip_stage1:
        if not (args.emit_boltz_dir or args.emit_chai1_dir):
            raise ValueError("--skip_stage1 requires --emit_boltz_dir and/or --emit_chai1_dir.")
        out_cols = {"name": df["name"], "vh": df["vh_c"], "vl": df["vl_c"]}
        if has_clono:
            out_cols["clonotype_cluster_id"] = df["clonotype_cluster_id"]
            out_cols["clonotype_size"] = df["clonotype_size"]
        out_df = pd.DataFrame(out_cols)
        rank_cols = {tk: None for tk in tmap}
        print(f"Skipping Stage-1 sequence scoring (--skip_stage1); preparing Stage-2 inputs for {len(out_df)} candidate(s).")
    else:
        import torch
        try:
            from .models_v3 import MultiSAAIMCv3, CDRDualEncoderV3
        except ImportError:
            from models_v3 import MultiSAAIMCv3, CDRDualEncoderV3
        torch.set_grad_enabled(False)
        if args.device == "auto":
            args.device = "cuda" if torch.cuda.is_available() else "cpu"

        probe_bundle = load_custom_probe_pkl(Path(args.custom_probe_pkl)) if args.custom_probe_pkl else None
        pairs = list(zip(df["vh_c"], df["vl_c"]))

        # Select fixed cross-family background panel (for single-target & multi-target debiasing)
        bg_map: dict[str, str] = {}
        if not args.no_bg_margin:
            gfp_seq = None
            try:
                tdir_bg = _resolve_template_dir(args.template_dir)
                gfp_cif = tdir_bg / "decoy_gfp_1ema_apo.cif"
                if gfp_cif.exists():
                    gfp_seq = _extract_gfp_seq(gfp_cif)
            except Exception:
                gfp_seq = None
            bg_map = select_background_antigens(
                list(tmap.keys()),
                tmap,
                ref_d,
                gfp_seq=gfp_seq,
                bg_panel_json=Path(args.bg_panel_json) if args.bg_panel_json else None,
            )

        # Optional sliding-window sequences for disordered-region (IDR) Stage-1 scanning
        idr_win_map: dict[str, list[tuple[str, str]]] = {}
        if args.idr_window_scan:
            for tk, astr in tmap.items():
                idr_win_map[tk] = build_idr_windows(astr, win_size=args.idr_win_size, stride=args.idr_win_stride)

        ag_chains = [c for s in tmap.values() for c in s.split("|")]
        bg_chains = [c for s in bg_map.values() for c in s.split("|")]
        win_chains = [wseq for wins in idr_win_map.values() for _, wseq in wins]
        all_ag_chains = list(dict.fromkeys(ag_chains + bg_chains + win_chains))
        print(
            f"Stage-1 embedding {len(df)} antibodies (paired IgBert + ESM-2 650M) & "
            f"{len(all_ag_chains)} unique antigen/background/window chains..."
        )
        esm = embed_esm2(df["vh_c"].tolist() + df["vl_c"].tolist() + all_ag_chains, args.device)
        igb = embed_paired_igbert(pairs, args.device)

        ms_ckpts = sorted(Path(args.checkpoint_dir).glob("v3_msmc_fam_full_seed*.pt"))
        if not ms_ckpts:
            raise FileNotFoundError(f"Missing MultiSAAI-MC checkpoints in {args.checkpoint_dir}")
        ms_models = []
        for p in ms_ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ck["config"]
            m = MultiSAAIMCv3(cfg["d_ab_in"], cfg["d_ag_in"], cfg["d_model"], cfg["d_k"], cfg["n_glimpses"], cfg["dropout"]).to(args.device)
            m.load_state_dict(ck["state_dict"])
            ms_models.append(m.eval())

        if args.custom_dual_dir:
            du_models = load_custom_dual_checkpoints(Path(args.custom_dual_dir), device=args.device)
            mode_tag = f"CUSTOM_DUAL({Path(args.custom_dual_dir).name})"
        else:
            du_glob = "v3_prod_dual_seed*.pt" if args.use_prod else "v3_dual_cdr_exp_seed*.pt"
            du_ckpts = sorted(Path(args.checkpoint_dir).glob(du_glob))
            if not du_ckpts:
                raise FileNotFoundError(f"Missing checkpoints matching {du_glob} in {args.checkpoint_dir}")
            du_models = []
            for p in du_ckpts:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=ck.get("hidden", 320), dropout=0.45).to(args.device)
                m.load_state_dict(ck["state_dict"])
                du_models.append(m.eval())
            mode_tag = "PROD_REPLAY(+46 EBV/CHIKV)" if args.use_prod else "ZERO_SHOT_STRICT"

        if args.use_prod and any(t.startswith(("EBV_EBNA1", "EBV_gB")) for t in tmap):
            print("  [NOTE] For small-N targets (EBNA1, gB), also compare zero-shot (omit --use_prod).")
        print(f"Loaded Stage-1 ensemble [{mode_tag}]: {len(ms_models)}x MultiSAAI-MC v3 (w={args.w_msmc}) + {len(du_models)}x CDR-DualEncoder v3 (w={1-args.w_msmc:.2f})")
        if bg_map:
            print(f"  Background debiasing panel ({len(bg_map)} antigens): {', '.join(bg_map.keys())}")

        def cdr_mean(arr, seq, is_h):
            c = annotate_cdr_approx(seq, is_h)
            w = 1.5*c[:,0] + 1.5*c[:,1] + 3.0*c[:,2]
            af = arr.astype(np.float32)
            return (af * w[:,None]).sum(0)/w.sum() if w.sum() > 0 else af.mean(0)

        def _pack_ag(astr: str):
            chs_raw = astr.split("|")
            chs = [chs_raw[0]] if (len(chs_raw) > 1 and len(set(chs_raw)) == 1) else chs_raw
            tot = sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)
            at = np.zeros((1, tot, 1280 + 30), np.float32)
            am = np.zeros((1, tot), bool)
            asub = np.zeros((1, tot), np.int64)
            cur = 0
            for ci, cs in enumerate(chs):
                L = len(cs)
                at[0, cur:cur+L, :1280] = esm[cs]
                at[0, cur:cur+L, 1280:] = compute_antigen_chain_bio(cs)
                am[0, cur:cur+L] = True
                asub[0, cur:cur+L] = 0 if len(chs) == 1 else min(ci + 1, 3)
                cur += L + CHAIN_GAP
            ws = np.array([len(c) for c in chs], np.float32)
            ag_m = (np.stack([esm[c].astype(np.float32).mean(0) for c in chs]) * ws[:,None]).sum(0) / ws.sum()
            return (
                torch.from_numpy(at).to(args.device),
                torch.from_numpy(am).to(args.device),
                torch.from_numpy(asub).to(args.device),
                torch.from_numpy(ag_m[None]).to(args.device),
            )

        ag_pack = {tk: _pack_ag(astr) for tk, astr in tmap.items()}
        bg_pack = {bk: _pack_ag(bstr) for bk, bstr in bg_map.items()}
        win_pack = {
            tk: [(wname, wseq, _pack_ag(wseq)) for wname, wseq in wins]
            for tk, wins in idr_win_map.items()
        }

        def _score_one(vht, vhm, vhct, vlt, vlm, vlct, ab_vt, packed_ag):
            agt, agm, ags, ag_vt = packed_ag
            pm_l = []
            for m in ms_models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
                    lg = m(vht, vhm, vhct, vlt, vlm, vlct, agt, agm, ags)[0]
                pm_l.append(float(torch.sigmoid(lg.float()).item()))
            pd_l = [float(torch.sigmoid(m(ab_vt, ag_vt)[0]).item()) for m in du_models]
            pm, pd_ = float(np.mean(pm_l)), float(np.mean(pd_l))
            hv = args.w_msmc * pm + (1 - args.w_msmc) * pd_
            return hv, pm, pd_

        rows, ab_vec_list = [], []
        for r in df.itertuples():
            vh, vl = r.vh_c, r.vl_c
            ih, il = igb[(vh, vl)]
            hb, lb = compute_antibody_bio(vh, True), compute_antibody_bio(vl, False)
            hcw = (1.2*hb[:,29] + 1.2*hb[:,30] + 2.5*hb[:,31]).astype(np.float32)
            lcw = (1.2*lb[:,29] + 1.2*lb[:,30] + 2.2*lb[:,31]).astype(np.float32)
            vht = torch.from_numpy(np.concatenate([esm[vh], ih, hb], -1)[None].astype(np.float32)).to(args.device)
            vlt = torch.from_numpy(np.concatenate([esm[vl], il, lb], -1)[None].astype(np.float32)).to(args.device)
            vhm = torch.ones((1, len(vh)), dtype=torch.bool, device=args.device)
            vlm = torch.ones((1, len(vl)), dtype=torch.bool, device=args.device)
            vhct = torch.from_numpy(hcw[None]).to(args.device)
            vlct = torch.from_numpy(lcw[None]).to(args.device)

            ab_vec = np.concatenate([
                esm[vh].astype(np.float32).mean(0), esm[vl].astype(np.float32).mean(0),
                cdr_mean(esm[vh], vh, True), cdr_mean(esm[vl], vl, False),
                ih.astype(np.float32).mean(0), il.astype(np.float32).mean(0),
                cdr_mean(ih, vh, True), cdr_mean(il, vl, False),
            ]).astype(np.float32)
            ab_vec_list.append(ab_vec)
            ab_vt = torch.from_numpy(ab_vec[None]).to(args.device)

            physchem = compute_cdr_physchem(vh, vl)
            rec = {"name": r.name, "vh": vh, "vl": vl}
            if has_clono:
                rec["clonotype_cluster_id"] = str(r.clonotype_cluster_id)
                rec["clonotype_size"] = int(r.clonotype_size)
            rec.update({
                "cdrh3_len": physchem["cdrh3_len"],
                "cdrh3_net_charge": physchem["cdrh3_net_charge"],
                "cdrh3_arom_frac": physchem["cdrh3_arom_frac"],
                "cdrh3_hydro_frac": physchem["cdrh3_hydro_frac"],
                "polyreactivity_flags": physchem["polyreactivity_flags"],
            })

            hybs, duals = {}, {}
            for tk, pack_t in ag_pack.items():
                hv, pm, pd_ = _score_one(vht, vhm, vhct, vlt, vlm, vlct, ab_vt, pack_t)
                hybs[tk] = hv
                duals[tk] = pd_
                rec[f"hybrid_{tk}"] = round(hv, 4)
                rec[f"msmc_{tk}"] = round(pm, 4)
                rec[f"dual_{tk}"] = round(pd_, 4)
            if len(hybs) >= 2:
                rec["ab_global_mean_prob"] = round(float(np.mean(list(hybs.values()))), 4)
                for tk, hv in hybs.items():
                    others = [v for k2, v in hybs.items() if k2 != tk]
                    rec[f"rel_margin_{tk}"] = round(hv - float(np.mean(others)), 4)

            bg_hyb_mean, bg_dual_mean = None, None
            if bg_pack:
                bg_hs, bg_ds = [], []
                for pack_b in bg_pack.values():
                    bh, _, bd_ = _score_one(vht, vhm, vhct, vlt, vlm, vlct, ab_vt, pack_b)
                    bg_hs.append(bh)
                    bg_ds.append(bd_)
                bg_hyb_mean = float(np.mean(bg_hs))
                bg_dual_mean = float(np.mean(bg_ds))
                rec["bg_baseline_hyb"] = round(bg_hyb_mean, 4)
                rec["bg_baseline_dual"] = round(bg_dual_mean, 4)
                for tk in tmap:
                    rec[f"bg_rel_margin_{tk}"] = round(hybs[tk] - bg_hyb_mean, 4)
                    rec[f"bg_dual_rel_margin_{tk}"] = round(duals[tk] - bg_dual_mean, 4)

            if win_pack:
                for tk, w_entries in win_pack.items():
                    best_wname, best_wseq = "", ""
                    best_du, best_hy = -1e9, -1e9
                    for wname, wseq, pack_w in w_entries:
                        wh, _, wd = _score_one(vht, vhm, vhct, vlt, vlm, vlct, ab_vt, pack_w)
                        if wd > best_du:
                            best_du = wd
                            best_wname = wname
                            best_wseq = wseq
                        if wh > best_hy:
                            best_hy = wh
                    rec[f"idr_best_win_{tk}"] = best_wname
                    rec[f"idr_win_dual_max_{tk}"] = round(float(best_du), 4)
                    rec[f"idr_win_hyb_max_{tk}"] = round(float(best_hy), 4)
                    if bg_dual_mean is not None:
                        rec[f"idr_win_dual_bg_margin_{tk}"] = round(float(best_du - bg_dual_mean), 4)
                    rec[f"idr_win_charge_comp_{tk}"] = compute_charge_complementarity(
                        physchem["cdrh3_net_charge"], best_wseq
                    )
            rows.append(rec)

        out_df = pd.DataFrame(rows)
        probe_col_by_target: dict[str, str] = {}
        if probe_bundle is not None:
            p_scores = score_custom_probe(probe_bundle, np.stack(ab_vec_list))
            p_tgt = str(probe_bundle.get("target", "custom"))
            p_col = f"probe_{p_tgt}"
            out_df[p_col] = np.round(p_scores, 4)
            probe_col_by_target, p_warns = resolve_probe_target_override(
                probe_bundle, tmap, force_probe_target=bool(args.force_probe_target)
            )
            for w in p_warns:
                print(w)
            for tk_ov, col_ov in probe_col_by_target.items():
                print(f"Applied custom probe '{args.custom_probe_pkl}' -> ranking target '{tk_ov}' by {col_ov}.")

        if len(out_df) >= 5 and len(tmap) >= 2:
            tks = list(tmap.keys())
            zmat = np.column_stack([
                (out_df[f"hybrid_{tk}"].values - out_df[f"hybrid_{tk}"].mean()) / max(1e-6, out_df[f"hybrid_{tk}"].std())
                for tk in tks
            ])
            for j, tk in enumerate(tks):
                other_z = np.delete(zmat, j, axis=1).mean(axis=1)
                out_df[f"rel_z_{tk}"] = np.round(zmat[:, j] - other_z, 3)

        rank_cols = {
            tk: resolve_stage1_rank_col(
                args.rank_by, tk, list(out_df.columns), probe_col=probe_col_by_target.get(tk)
            )
            for tk in tmap
        }
        for tk, rc in rank_cols.items():
            out_df[f"active_rank_col_{tk}"] = rc

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_df.drop(columns=["vh", "vl"]).to_csv(args.out, index=False)
        print(f"Saved Stage-1 predictions -> {args.out} (rank_cols={rank_cols})")

    def _select_top(tk: str) -> pd.DataFrame:
        rcol = rank_cols.get(tk)
        if rcol and rcol in out_df.columns:
            return out_df.sort_values(rcol, ascending=False).head(args.top_k)
        return out_df.head(args.top_k) if (args.top_k and args.top_k > 0 and not args.skip_stage1) else out_df

    manifest_rows = []
    score_chains_norm = _parse_score_ag_chains(args.score_ag_chains)
    score_chains_str = ",".join(score_chains_norm) if score_chains_norm else "ALL"
    boltz_run_cfg = {
        "samples": args.boltz_samples,
        "steps": args.boltz_steps,
        "recycles": args.boltz_recycles,
        "seed": args.boltz_seed,
    }
    if args.emit_boltz_dir:
        # Validate all slugs before creating or modifying any output files
        validate_unique_job_names(out_df["name"].tolist(), source=str(args.input))
        bd = Path(args.emit_boltz_dir)
        bd.mkdir(parents=True, exist_ok=True)
        if args.clean_emit_dir:
            for old_y in bd.glob("*.yaml"):
                old_y.unlink()
            stale_dec_mf = bd.parent / "stage2_decoys_manifest.csv"
            if stale_dec_mf.exists():
                stale_dec_mf.unlink()
        local_msa_index: dict[str, tuple[Path, str]] = (
            index_local_msa_dir(Path(args.local_msa_dir)) if args.local_msa_dir else {}
        )
        msa_path_map = {seq: str(p) for seq, (p, _) in local_msa_index.items()}
        if args.local_msa_dir:
            msa_mode = "local"
            allow_empty_fb = bool(args.single_sequence_msa)
        elif args.single_sequence_msa:
            msa_mode = "empty"
            allow_empty_fb = True
        else:
            msa_mode = "server"
            allow_empty_fb = False

        def _chain_msa_digests(vh_s: str, vl_s: str, ag_s: str) -> dict[str, str]:
            if msa_mode == "server":
                return {"mode": "server"}
            if msa_mode == "empty":
                return {"mode": "empty"}
            seqs = [vh_s, vl_s] + ag_s.split("|")
            digs = {"mode": "local+empty" if allow_empty_fb else "local"}
            for ci, sq in enumerate(seqs):
                hit = local_msa_index.get(sq)
                digs[str(ci)] = hit[1] if hit is not None else "empty"
            return digs

        tdir = _resolve_template_dir(args.template_dir)
        n_em, emitted_abs = 0, {}
        gfp_enabled_effective = False
        gfp_cif = tdir / "decoy_gfp_1ema_apo.cif"
        if args.emit_decoy_gfp:
            if not gfp_cif.exists():
                print(f"[WARN] --emit_decoy_gfp skipped: missing {gfp_cif}")
            else:
                gfp_enabled_effective = True
        for tk, astr in tmap.items():
            tpl_cif, tpl_ids = None, None
            if not args.no_templates:
                if tk == "custom_ag" and args.template_cif and Path(args.template_cif).exists():
                    tpl_cif = str(Path(args.template_cif).resolve())
                    n_c = len(astr.split("|"))
                    tpl_ids = args.template_chains if args.template_chains else [chr(ord("A") + i) for i in range(n_c)]
                elif tk in DEFAULT_APO_TEMPLATES:
                    fn, cids = DEFAULT_APO_TEMPLATES[tk]
                    cand = tdir / fn
                    if cand.exists():
                        tpl_cif, tpl_ids = str(cand.resolve()), cids
            tpl_sha = compute_file_sha256(tpl_cif)
            top = _select_top(tk)
            active_rcol = rank_cols.get(tk) or ("skip_stage1" if args.skip_stage1 else "")
            for r in top.itertuples():
                raw_name = str(r.name)
                safe = name_to_slug[raw_name]
                seq_dig = compute_sequence_digest(r.vh, r.vl, astr)
                msa_digs = _chain_msa_digests(r.vh, r.vl, astr)
                clono_extra = (
                    {"clonotype_cluster_id": str(r.clonotype_cluster_id), "clonotype_size": int(r.clonotype_size)}
                    if has_clono else {}
                )
                common_extra = {
                    "sequence_digest": seq_dig,
                    "expected_n_samples": str(args.boltz_samples) if args.boltz_samples is not None else "",
                    "gfp_decoy_enabled": "true" if gfp_enabled_effective else "false",
                    "score_ag_chains": score_chains_str,
                    "stage1_rank_col": active_rcol,
                    "msa_mode": msa_digs["mode"],
                    "abagscreen_version": PACKAGE_VERSION,
                    **clono_extra,
                }
                if args.dual_template_mode and tpl_cif:
                    write_boltz_yaml(
                        bd / f"{tk}_notpl__{safe}.yaml", r.vh, r.vl, astr,
                        add_nglycans=args.add_nglycans,
                        msa_map=msa_path_map, msa_mode=msa_mode, allow_empty_fallback=allow_empty_fb,
                    )
                    write_boltz_yaml(
                        bd / f"{tk}_tpl__{safe}.yaml", r.vh, r.vl, astr,
                        tpl_cif=tpl_cif, tpl_chain_ids=tpl_ids, tpl_force=True, tpl_threshold=args.template_threshold,
                        add_nglycans=args.add_nglycans,
                        msa_map=msa_path_map, msa_mode=msa_mode, allow_empty_fallback=allow_empty_fb,
                    )
                    cfg_notpl = _compute_job_digest({
                        "version": PACKAGE_VERSION, "panel": f"{tk}_notpl",
                        "tpl_sha256": None, "tpl_chains": None, "tpl_force": False, "tpl_threshold": None,
                        "add_nglycans": bool(args.add_nglycans), "msa": msa_digs, "run_cfg": boltz_run_cfg,
                    })
                    cfg_tpl = _compute_job_digest({
                        "version": PACKAGE_VERSION, "panel": f"{tk}_tpl",
                        "tpl_sha256": tpl_sha, "tpl_chains": tpl_ids, "tpl_force": True,
                        "tpl_threshold": float(args.template_threshold),
                        "add_nglycans": bool(args.add_nglycans), "msa": msa_digs, "run_cfg": boltz_run_cfg,
                    })
                    d_notpl = _compute_job_digest({"sequence_digest": seq_dig, "boltz_config_digest": cfg_notpl})
                    d_tpl = _compute_job_digest({"sequence_digest": seq_dig, "boltz_config_digest": cfg_tpl})
                    manifest_rows.append({
                        "job_id": f"{tk}_notpl__{safe}", "panel": f"{tk}_notpl", "base_panel": tk,
                        "template_mode": "notpl", "ab_key": safe, "input_name": raw_name,
                        "boltz_config_digest": cfg_notpl, "input_digest": d_notpl, **common_extra,
                    })
                    manifest_rows.append({
                        "job_id": f"{tk}_tpl__{safe}", "panel": f"{tk}_tpl", "base_panel": tk,
                        "template_mode": "tpl", "ab_key": safe, "input_name": raw_name,
                        "boltz_config_digest": cfg_tpl, "input_digest": d_tpl, **common_extra,
                    })
                    n_em += 2
                else:
                    write_boltz_yaml(
                        bd / f"{tk}__{safe}.yaml", r.vh, r.vl, astr,
                        tpl_cif=tpl_cif, tpl_chain_ids=tpl_ids,
                        tpl_force=args.template_force, tpl_threshold=args.template_threshold,
                        add_nglycans=args.add_nglycans,
                        msa_map=msa_path_map, msa_mode=msa_mode, allow_empty_fallback=allow_empty_fb,
                    )
                    cfg_def = _compute_job_digest({
                        "version": PACKAGE_VERSION, "panel": tk,
                        "tpl_sha256": tpl_sha, "tpl_chains": tpl_ids if tpl_cif else None,
                        "tpl_force": bool(args.template_force) if tpl_cif else False,
                        "tpl_threshold": float(args.template_threshold) if tpl_cif else None,
                        "add_nglycans": bool(args.add_nglycans), "msa": msa_digs, "run_cfg": boltz_run_cfg,
                    })
                    d_def = _compute_job_digest({"sequence_digest": seq_dig, "boltz_config_digest": cfg_def})
                    manifest_rows.append({
                        "job_id": f"{tk}__{safe}", "panel": tk, "base_panel": tk,
                        "template_mode": "default", "ab_key": safe, "input_name": raw_name,
                        "boltz_config_digest": cfg_def, "input_digest": d_def, **common_extra,
                    })
                    n_em += 1
                emitted_abs[safe] = (r.vh, r.vl)
        n_dec = 0
        decoy_manifest_rows = []
        if gfp_enabled_effective:
            gfp_seq = _extract_gfp_seq(gfp_cif)
            gfp_tpl_sha = compute_file_sha256(gfp_cif)
            for safe, (vh, vl) in emitted_abs.items():
                d_msa_digs = _chain_msa_digests(vh, vl, gfp_seq)
                gfp_cfg_dig = _compute_job_digest({
                    "version": PACKAGE_VERSION, "panel": "DECOY_GFP",
                    "tpl_sha256": gfp_tpl_sha, "tpl_chains": ["A"], "tpl_force": True,
                    "tpl_threshold": 2.0, "add_nglycans": False, "msa": d_msa_digs, "run_cfg": boltz_run_cfg,
                })
                write_boltz_yaml(
                    bd / f"DECOY_GFP__decoy_{safe}.yaml", vh, vl, gfp_seq,
                    tpl_cif=str(gfp_cif.resolve()), tpl_chain_ids=["A"],
                    tpl_force=True, tpl_threshold=2.0,
                    msa_map=msa_path_map, msa_mode=msa_mode, allow_empty_fallback=allow_empty_fb,
                )
                d_seq = compute_sequence_digest(vh, vl, gfp_seq)
                decoy_manifest_rows.append({
                    "job_id": f"DECOY_GFP__decoy_{safe}",
                    "panel": "DECOY_GFP",
                    "ab_key": safe,
                    "sequence_digest": d_seq,
                    "boltz_config_digest": gfp_cfg_dig,
                    "input_digest": _compute_job_digest({"sequence_digest": d_seq, "boltz_config_digest": gfp_cfg_dig}),
                    "expected_n_samples": str(args.boltz_samples) if args.boltz_samples is not None else "",
                    "abagscreen_version": PACKAGE_VERSION,
                })
                n_dec += 1
        if manifest_rows:
            mf_df = pd.DataFrame(manifest_rows)
            _check_unique_keys(mf_df, ["panel", "ab_key"], "emitted stage2_manifest")
            _check_unique_keys(mf_df, ["job_id"], "emitted stage2_manifest")
            mf_out = bd.parent / "stage2_manifest.csv"
            mf_df.to_csv(mf_out, index=False)
        if decoy_manifest_rows:
            dec_mf_out = bd.parent / "stage2_decoys_manifest.csv"
            pd.DataFrame(decoy_manifest_rows).to_csv(dec_mf_out, index=False)
        tmode = "DUAL(notpl+force)" if args.dual_template_mode else ("OFF" if args.no_templates else ("FORCE" if args.template_force else "SOFT"))
        print(f"Emitted {n_em} target + {n_dec} GFP decoy Boltz-2 YAMLs -> {bd}/ (templates={tmode})")
    if args.emit_chai1_dir:
        validate_unique_job_names(out_df["name"].tolist(), source=str(args.input))
        cd = Path(args.emit_chai1_dir)
        cd.mkdir(parents=True, exist_ok=True)
        if args.clean_emit_dir:
            for old_f in cd.glob("*.fasta"):
                old_f.unlink()
        n_c1, c1_manifest = 0, []
        for tk, astr in tmap.items():
            for r in _select_top(tk).itertuples():
                raw_name = str(r.name)
                safe = name_to_slug[raw_name]
                seq_dig = compute_sequence_digest(r.vh, r.vl, astr)
                clono_extra = (
                    {"clonotype_cluster_id": str(r.clonotype_cluster_id), "clonotype_size": int(r.clonotype_size)}
                    if has_clono else {}
                )
                write_chai1_fasta(cd / f"{tk}__{safe}.fasta", r.vh, r.vl, astr)
                d_c1 = _compute_job_digest({
                    "version": PACKAGE_VERSION, "panel": tk, "sequence_digest": seq_dig,
                })
                c1_manifest.append({
                    "job_id": f"{tk}__{safe}", "panel": tk, "base_panel": tk,
                    "template_mode": "default", "ab_key": safe, "input_name": raw_name,
                    "sequence_digest": seq_dig, "input_digest": d_c1,
                    "gfp_decoy_enabled": "false", "score_ag_chains": score_chains_str,
                    "abagscreen_version": PACKAGE_VERSION, **clono_extra,
                })
                n_c1 += 1
        if c1_manifest and not manifest_rows:
            c1_mf = pd.DataFrame(c1_manifest)
            _check_unique_keys(c1_mf, ["panel", "ab_key"], "emitted chai1 stage2_manifest")
            mf_out = cd.parent / "stage2_manifest.csv"
            c1_mf.to_csv(mf_out, index=False)
        print(f"Emitted {n_c1} Chai-1 FASTAs -> {cd}/")


if __name__ == "__main__":
    main()
