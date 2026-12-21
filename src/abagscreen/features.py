from difflib import SequenceMatcher
import re
import numpy as np
import pandas as pd

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}

# Standard NCBI BLOSUM62 (20x20), divided by 4.0 for roughly unit variance
_BLOSUM62 = np.array([
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0], # A
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3], # R
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3], # N
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3], # D
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1], # C
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2], # Q
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2], # E
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3], # G
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3], # H
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3], # I
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1], # L
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2], # K
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1], # M
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1], # F
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2], # P
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2], # S
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0], # T
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3], # W
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1], # Y
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4], # V
], dtype=np.float32) / 4.0

# 7 standardized physicochemical descriptors per residue:
# [hydrophobicity(KD), volume, polarity, pI, charge_pH7.4, aromatic, hbond_capable]
_RAW_PHY = np.array([
    [ 1.8,  88.6,  8.1,  6.00,  0.0, 0.0, 0.0], # A
    [-4.5, 173.4, 10.5, 10.76,  1.0, 0.0, 1.0], # R
    [-3.5, 114.1, 11.6,  5.41,  0.0, 0.0, 1.0], # N
    [-3.5, 111.1, 13.0,  2.77, -1.0, 0.0, 1.0], # D
    [ 2.5, 108.5,  5.5,  5.07,  0.0, 0.0, 0.0], # C
    [-3.5, 143.8, 10.5,  5.65,  0.0, 0.0, 1.0], # Q
    [-3.5, 138.4, 12.3,  3.22, -1.0, 0.0, 1.0], # E
    [-0.4,  60.1,  9.0,  5.97,  0.0, 0.0, 0.0], # G
    [-3.2, 153.2, 10.4,  7.59,  0.1, 1.0, 1.0], # H
    [ 4.5, 166.7,  5.2,  6.02,  0.0, 0.0, 0.0], # I
    [ 3.8, 166.7,  4.9,  5.98,  0.0, 0.0, 0.0], # L
    [-3.9, 168.6, 11.3,  9.74,  1.0, 0.0, 1.0], # K
    [ 1.9, 162.9,  5.7,  5.74,  0.0, 0.0, 0.0], # M
    [ 2.8, 189.9,  5.2,  5.48,  0.0, 1.0, 0.0], # F
    [-1.6, 112.7,  8.0,  6.30,  0.0, 0.0, 0.0], # P
    [-0.8,  89.0,  9.2,  5.68,  0.0, 0.0, 1.0], # S
    [-0.7, 116.1,  8.6,  5.60,  0.0, 0.0, 1.0], # T
    [-0.9, 227.8,  5.4,  5.89,  0.0, 1.0, 0.5], # W
    [-1.3, 193.6,  6.2,  5.66,  0.0, 1.0, 1.0], # Y
    [ 4.2, 140.0,  5.9,  5.96,  0.0, 0.0, 0.0], # V
], dtype=np.float32)

_PHY_NORM = _RAW_PHY.copy()
for c in range(4):
    _PHY_NORM[:, c] = (_RAW_PHY[:, c] - _RAW_PHY[:, c].mean()) / (_RAW_PHY[:, c].std() + 1e-6)

# Combined 29-d per-residue table (+ 20 unknown 'X' row = zeros)
# [20 BLOSUM62, 7 physchem, is_Cys, is_Pro]
_AA_TABLE = np.zeros((21, 29), dtype=np.float32)
_AA_TABLE[:20, :20] = _BLOSUM62
_AA_TABLE[:20, 20:27] = _PHY_NORM
_AA_TABLE[AA_TO_IDX["C"], 27] = 1.0
_AA_TABLE[AA_TO_IDX["P"], 28] = 1.0

AG_BIO_DIM = 30  # 29 + N-glycosylation sequon flag (N-X-S/T, X!=P)
AB_BIO_DIM = 33  # 29 + [is_CDR1, is_CDR2, is_CDR3, rel_pos]


def seq_to_indices(seq: str) -> np.ndarray:
    return np.fromiter((AA_TO_IDX.get(c, 20) for c in seq), dtype=np.int32, count=len(seq))


def compute_antigen_chain_bio(seq: str) -> np.ndarray:
    """Return [L, 30] float32 biophysical + BLOSUM62 + N-glycosylation sequon features."""
    L = len(seq)
    idx = seq_to_indices(seq)
    out = np.zeros((L, AG_BIO_DIM), dtype=np.float32)
    out[:, :29] = _AA_TABLE[idx]
    # Mark N-linked glycosylation sequon (N-X-S/T, X != P) — crucial for viral glycoproteins (EBV gB/gH-gL, CHIKV E3-E2-E1)
    for i in range(L - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in ("S", "T"):
            out[i, 29] = 1.0
            out[i + 1, 29] = 0.5
            out[i + 2, 29] = 0.5
    return out


def annotate_cdr_approx_with_meta(seq: str, is_heavy: bool = True) -> tuple[np.ndarray, dict]:
    """
    Heuristic anchor-based CDR1/CDR2/CDR3 loop mask [L, 3] plus diagnostic metadata.
    Uses conserved Cys23, Trp41, Cys104 ([YF][YFH]C preferred), and [WF]G.G J-motif anchors.
    """
    L = len(seq)
    cdr = np.zeros((L, 3), dtype=np.float32)
    meta = {
        "length": L,
        "used_fallback": False,
        "fallback_reasons": [],
        "c23": None,
        "w41": None,
        "c104": None,
        "j_start": None,
    }
    if L < 75:
        meta["used_fallback"] = True
        meta["fallback_reasons"].append("short_seq_lt_75")
        return cdr, meta
    # Conserved C23 (around idx 18..27)
    c1 = next((i for i in range(17, min(30, L)) if seq[i] == "C"), None)
    if c1 is None:
        c1 = 22
        meta["used_fallback"] = True
        meta["fallback_reasons"].append("missing_c23")
    # Conserved W41 (around c1+10 .. c1+22)
    w1 = next((i for i in range(c1 + 9, min(c1 + 24, L)) if seq[i] == "W"), None)
    if w1 is None:
        w1 = min(c1 + 14, L - 1)
        meta["used_fallback"] = True
        meta["fallback_reasons"].append("missing_w41")
    # CDR1: between c1+4 and w1-2
    s1, e1 = min(c1 + 4, L), min(max(c1 + 5, w1 - 2), L)
    cdr[s1:e1, 0] = 1.0
    # CDR2: approx w1+13 .. w1+23 (H) or w1+14 .. w1+20 (L)
    if is_heavy:
        s2, e2 = min(w1 + 13, L), min(w1 + 23, L)
    else:
        s2, e2 = min(w1 + 14, L), min(w1 + 20, L)
    cdr[s2:e2, 1] = 1.0
    # Conserved C104 (Chothia C92) near FR3/CDR3 boundary (~75 .. L-10).
    # Prefer the canonical [YF][YFH]C FR3 motif so intra-CDR-H3 disulfide cysteines
    # (e.g., IGHD2 loops) do not truncate CDR-H3.
    lo = max(w1 + 35, 75)
    hi = max(L - 10, lo + 1)
    motif_hits = [
        m.end() - 1
        for m in re.finditer(r"[YF][YFH]C", seq)
        if lo <= m.end() - 1 < min(hi, L)
    ]
    if motif_hits:
        c2 = motif_hits[0]
    else:
        c2_candidates = [i for i in range(lo, min(hi, L)) if seq[i] == "C"]
        if c2_candidates:
            c2 = next((i for i in c2_candidates if i >= 84), c2_candidates[-1])
            meta["used_fallback"] = True
            meta["fallback_reasons"].append("noncanonical_c104_motif")
        else:
            c2 = max(e2 + 25, L - 22)
            meta["used_fallback"] = True
            meta["fallback_reasons"].append("missing_c104")
    # Conserved WG.G (H) or FG.G (L) J-motif after c2 (prefer match near C-terminus)
    j_matches = list(re.finditer(r"[WF]G.G", seq[c2 + 3:]))
    if j_matches:
        j_start = c2 + 3 + j_matches[-1].start()
    else:
        j_start = min(c2 + 14, L)
        meta["used_fallback"] = True
        meta["fallback_reasons"].append("missing_j_motif")
    cdr[min(c2 + 1, L):min(j_start, L), 2] = 1.0
    meta["c23"], meta["w41"], meta["c104"], meta["j_start"] = c1, w1, c2, j_start
    return cdr, meta


def annotate_cdr_approx(seq: str, is_heavy: bool = True) -> np.ndarray:
    """
    Fast heuristic anchor-based CDR1/CDR2/CDR3 loop mask [L, 3].
    Uses conserved Cys23, Trp41, Cys104, and [WF]G.G J-motif anchors.
    """
    cdr, _ = annotate_cdr_approx_with_meta(seq, is_heavy=is_heavy)
    return cdr


def compute_ab_nac_plddt(
    res_plddt: np.ndarray | list[float],
    ab_cdr_mask: np.ndarray | list[bool],
    chain_lengths: tuple[int, ...] | list[int] | None = None,
) -> tuple[float, float]:
    """Compute approximate `(ab_nac_plddt, ab_plddt)` on `[0, 1]` from per-residue antibody pLDDT.

    Uses AbAgScreen's anchor-based approximate CDR mask (`annotate_cdr_approx`, ~95–97% non-CDR
    Jaccard vs IMGT on public paired/VHH benchmarks) rather than external IMGT numbering.

    - Auto-detects `[0, 1]` vs `[0, 100]` scale (divides by 100 when `max > 1.0 + 1e-6`).
    - Rejects unpopulated zero B-factors (`max <= 0`), negative values, non-finite arrays,
      length mismatches, or crystallographic B-factors (`max > 100.01`) by returning `(nan, nan)`.
    - When `chain_lengths` is provided (e.g., `(len_vh, len_vl)`), verifies EACH chain separately
      has at least one annotated CDR residue and at least one non-CDR framework residue so a
      truncated/unannotated single chain is never silently folded into the framework average.
    """
    vals = np.asarray(res_plddt, dtype=np.float64).ravel()
    mask = np.asarray(ab_cdr_mask, dtype=bool).ravel()
    if vals.size == 0 or vals.size != mask.size:
        return float("nan"), float("nan")
    if not np.isfinite(vals).all():
        return float("nan"), float("nan")
    vmin = float(vals.min())
    vmax = float(vals.max())
    if vmin < -1e-6 or vmax <= 0.0 or vmax > 100.01:
        return float("nan"), float("nan")
    norm = vals / 100.0 if vmax > 1.0 + 1e-6 else vals
    ab_plddt = float(np.mean(norm))

    if chain_lengths is not None:
        lens = [int(x) for x in chain_lengths]
        if not lens or any(L <= 0 for L in lens) or sum(lens) != vals.size:
            return float("nan"), float("nan")
        nac_valid = True
        off = 0
        for L in lens:
            sub_m = mask[off : off + L]
            if not (bool(sub_m.any()) and bool((~sub_m).any())):
                nac_valid = False
                break
            off += L
    else:
        nac_valid = bool(mask.any()) and bool((~mask).any())

    non_cdr = norm[~mask]
    ab_nac = float(np.mean(non_cdr)) if (nac_valid and non_cdr.size > 0) else float("nan")
    return ab_nac, ab_plddt


def compute_antibody_bio(seq: str, is_heavy: bool = True) -> np.ndarray:
    """Return [L, 33] float32 BLOSUM62 + physchem + Cys/Pro + CDR1/2/3 + rel_pos."""
    L = len(seq)
    idx = seq_to_indices(seq)
    out = np.zeros((L, AB_BIO_DIM), dtype=np.float32)
    out[:, :29] = _AA_TABLE[idx]
    out[:, 29:32] = annotate_cdr_approx(seq, is_heavy=is_heavy)
    out[:, 32] = np.linspace(0.0, 1.0, L, dtype=np.float32)
    return out


def extract_cdr3_seq(seq: str, is_heavy: bool = True) -> str:
    """Extract approximate CDR3 loop sequence using canonical anchor heuristics."""
    cdr = annotate_cdr_approx(seq, is_heavy=is_heavy)
    idx = np.where(cdr[:, 2] > 0.5)[0]
    if len(idx) > 0:
        return "".join(seq[i] for i in idx)
    # Fallback tail window for very short/truncated sequences
    tail = 14 if is_heavy else 10
    return seq[-tail:] if len(seq) >= tail else seq


def compute_cdr_physchem(vh: str, vl: str) -> dict:
    """Compute zero-GPU CDR physicochemical descriptors and advisory polyreactivity flags.

    Flags are informational only (never hard-filter binders on their own):
      - LONG_AROM_H3: CDR-H3 length >= 20 and aromatic (W/Y/F) fraction >= 0.25
      - HIGH_POS_CHARGE: CDR-H3 net charge >= +4.0 or combined CDR net charge >= +7.0
      - HIGH_HYDRO_H3: CDR-H3 length >= 14 and hydrophobic (I/L/V/F/W/Y/M) fraction >= 0.50
    """
    ch = annotate_cdr_approx(vh, is_heavy=True)
    cl = annotate_cdr_approx(vl, is_heavy=False)
    h3 = extract_cdr3_seq(vh, is_heavy=True)
    all_cdr = (
        "".join(vh[i] for i in range(len(vh)) if ch[i].sum() > 0)
        + "".join(vl[i] for i in range(len(vl)) if cl[i].sum() > 0)
    )
    if not all_cdr:
        all_cdr = h3

    def _stats(s: str) -> dict:
        n = max(1, len(s))
        pos = sum(c in "KR" for c in s) + 0.1 * sum(c == "H" for c in s)
        neg = sum(c in "DE" for c in s)
        arom = sum(c in "WYF" for c in s)
        hydro = sum(c in "ILVFWYM" for c in s)
        return {
            "len": len(s),
            "net_q": round(float(pos - neg), 2),
            "acid_f": round(float(neg / n), 3),
            "basic_f": round(float(pos / n), 3),
            "arom_f": round(float(arom / n), 3),
            "hydro_f": round(float(hydro / n), 3),
        }

    sh3 = _stats(h3)
    sall = _stats(all_cdr)
    flags = []
    if sh3["len"] >= 20 and sh3["arom_f"] >= 0.25:
        flags.append("LONG_AROM_H3")
    if sh3["net_q"] >= 4.0 or sall["net_q"] >= 7.0:
        flags.append("HIGH_POS_CHARGE")
    if sh3["hydro_f"] >= 0.50 and sh3["len"] >= 14:
        flags.append("HIGH_HYDRO_H3")

    return {
        "cdrh3_len": int(sh3["len"]),
        "cdrh3_net_charge": sh3["net_q"],
        "cdrh3_acidic_frac": sh3["acid_f"],
        "cdrh3_basic_frac": sh3["basic_f"],
        "cdrh3_arom_frac": sh3["arom_f"],
        "cdrh3_hydro_frac": sh3["hydro_f"],
        "cdr_total_net_charge": sall["net_q"],
        "polyreactivity_flags": "|".join(flags) if flags else "OK",
    }


def compute_charge_complementarity(h3_net_charge: float, ag_seq: str) -> float:
    """Electrostatic complementarity (-h3_net_charge * ag_net_charge_per_residue).

    Positive values indicate opposite net charges (e.g., acidic CDR-H3 against an
    Arg/Lys-rich intrinsically disordered region such as EBNA1 1-120).
    """
    clean = str(ag_seq).replace("|", "")
    n = max(1, len(clean))
    pos = sum(c in "KR" for c in clean)
    neg = sum(c in "DE" for c in clean)
    ag_q_density = (pos - neg) / n
    return round(float(-h3_net_charge * ag_q_density), 4)


def _seq_identity(a: str, b: str, exact_len_only: bool = False) -> float:
    if not a or not b:
        return 0.0
    if len(a) == len(b):
        return sum(x == y for x, y in zip(a, b)) / len(a)
    if exact_len_only:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def deduplicate_clonotypes(
    df: pd.DataFrame,
    cdrh3_identity: float = 0.85,
    vh_identity: float = 0.80,
    same_h3_len: bool = True,
    count_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic greedy clonotype clustering on validated antibody rows (`name`, `vh_c`, `vl_c`).

    Two clones are grouped into the same clonotype cluster when BOTH:
      1. CDR-H3 sequence identity >= `cdrh3_identity` (exact length required if `same_h3_len=True`), and
      2. Full VH identity >= `vh_identity` (prevents merging unrelated germlines sharing a short H3).

    If `count_col` is provided (or one of `clone_count`, `cell_count`, `abundance`, `reads` is
    present with valid numeric values), the highest-abundance clone seeds each cluster; otherwise
    original input order is preserved.

    Returns:
      - `reps_df`: deduplicated representative rows with `clonotype_cluster_id`, `clonotype_size`,
        and `cdrh3_len`.
      - `full_map_df`: 1-to-1 cluster assignment table for all input clones (excludes raw VH/VL).
    """
    if not (0.0 <= cdrh3_identity <= 1.0):
        raise ValueError(f"cdrh3_identity must be in [0, 1], got {cdrh3_identity}")
    if not (0.0 <= vh_identity <= 1.0):
        raise ValueError(f"vh_identity must be in [0, 1], got {vh_identity}")
    for col in ("name", "vh_c", "vl_c"):
        if col not in df.columns:
            raise ValueError(f"deduplicate_clonotypes requires column '{col}'.")

    work = df.reset_index(drop=True).copy()
    if len(work) == 0:
        empty_reps = work.copy()
        empty_reps["clonotype_cluster_id"] = pd.Series(dtype=str)
        empty_reps["clonotype_size"] = pd.Series(dtype=int)
        empty_reps["cdrh3_len"] = pd.Series(dtype=int)
        empty_map = pd.DataFrame(
            columns=["name", "clonotype_cluster_id", "clonotype_rep", "clonotype_size", "is_clonotype_rep", "cdrh3_len", "polyreactivity_flags"]
        )
        return empty_reps, empty_map

    active_count_col = None
    if count_col is not None:
        if count_col not in work.columns:
            raise ValueError(f"Specified --clonotype_count_col '{count_col}' not found in input CSV.")
        vals = pd.to_numeric(work[count_col], errors="coerce")
        if vals.isna().any():
            raise ValueError(f"Column '{count_col}' contains non-numeric or missing values.")
        active_count_col = count_col
    else:
        for cand in ("clone_count", "cell_count", "abundance", "reads"):
            if cand in work.columns:
                vals = pd.to_numeric(work[cand], errors="coerce")
                if not vals.isna().any():
                    active_count_col = cand
                    break

    n = len(work)
    if active_count_col is not None:
        counts = pd.to_numeric(work[active_count_col]).to_numpy(dtype=float)
        # Stable sort: descending count, tie-break by original input order
        order = sorted(range(n), key=lambda i: (-counts[i], i))
    else:
        order = list(range(n))

    h3_seqs = [extract_cdr3_seq(s, is_heavy=True) for s in work["vh_c"].tolist()]
    vh_seqs = work["vh_c"].tolist()
    vl_seqs = work["vl_c"].tolist()
    names = work["name"].astype(str).tolist()
    physchems = [compute_cdr_physchem(h, l) for h, l in zip(vh_seqs, vl_seqs)]

    clusters: list[dict] = []  # {"rep_idx": int, "members": list[int]}
    row_to_cid = [""] * n
    row_to_rep = [""] * n
    row_is_rep = [False] * n

    for idx in order:
        h3 = h3_seqs[idx]
        vh = vh_seqs[idx]
        matched_ci = None
        for ci, cl in enumerate(clusters):
            ridx = cl["rep_idx"]
            if _seq_identity(h3, h3_seqs[ridx], exact_len_only=same_h3_len) >= cdrh3_identity:
                if _seq_identity(vh, vh_seqs[ridx], exact_len_only=False) >= vh_identity:
                    matched_ci = ci
                    break
        if matched_ci is None:
            matched_ci = len(clusters)
            clusters.append({"rep_idx": idx, "members": [idx]})
            row_is_rep[idx] = True
        else:
            clusters[matched_ci]["members"].append(idx)
        cid = f"CL{matched_ci + 1:04d}"
        row_to_cid[idx] = cid
        row_to_rep[idx] = names[clusters[matched_ci]["rep_idx"]]

    cid_to_size = {f"CL{ci + 1:04d}": len(cl["members"]) for ci, cl in enumerate(clusters)}
    row_sizes = [cid_to_size[c] for c in row_to_cid]

    full_map_df = pd.DataFrame({
        "name": names,
        "clonotype_cluster_id": row_to_cid,
        "clonotype_rep": row_to_rep,
        "clonotype_size": row_sizes,
        "is_clonotype_rep": row_is_rep,
        "cdrh3_len": [p["cdrh3_len"] for p in physchems],
        "polyreactivity_flags": [p["polyreactivity_flags"] for p in physchems],
    })
    if active_count_col is not None:
        full_map_df[active_count_col] = work[active_count_col].values

    rep_indices = [cl["rep_idx"] for cl in clusters]
    # Restore original relative order among selected representatives (unless abundance-sorted)
    if active_count_col is None:
        rep_indices = sorted(rep_indices)
    reps_df = work.iloc[rep_indices].copy().reset_index(drop=True)
    reps_df["clonotype_cluster_id"] = [row_to_cid[i] for i in rep_indices]
    reps_df["clonotype_size"] = [row_sizes[i] for i in rep_indices]
    reps_df["cdrh3_len"] = [physchems[i]["cdrh3_len"] for i in rep_indices]
    return reps_df, full_map_df


_VALID_AA_SET = set("ACDEFGHIKLMNPQRSTVWY")
_IGK_INTACT_RE = re.compile(r"FG[A-Z]GT[KRQNG][VLMI][EDGL][IVLM][KR]")
_IGK_JC_RE = re.compile(r"FG[A-Z]GT[KRQNG][VLMI]")
_IGL_INTACT_RE = re.compile(r"FG[A-Z]GT[KRQNEG][VLIM][TS][VIAM][LR]")
_IGL_JC_RE = re.compile(r"FG[A-Z]GT[KRQNEG][VLIM]")


def repair_vl_fr4_frameshift(
    vl_seq: str,
    locus: str = "",
    j_call: str = "",
) -> tuple[str, str]:
    """Repair canonical 1-bp J-C junction frameshifts at the C-terminal FR4 of human VL chains.

    Strictly a no-op (`"OK"`) on intact VL variable domains (matching canonical IGK/IGL FR4 motifs).
    If a J-C sequencing deletion truncates/frameshifts the last 3 residues right after
    `FGxGT[K/R/Q/N][V/L/M/I]`, restores the canonical germline FR4 terminus (`DIK` for `IGKJ3`,
    `EIK` for other `IGK`, `TVL` for `IGL`) and returns status `"REPAIRED_JC"`.
    Unrecognized or truncated sequences are returned untouched with status `"UNREPAIRED"`.
    """
    seq = str(vl_seq or "").strip().upper()
    if len(seq) < 80:
        return seq, "UNREPAIRED"

    loc = str(locus or "").strip().upper()
    jc = str(j_call or "").strip().upper()
    if not loc:
        if "IGLJ" in jc or "IGLV" in jc:
            loc = "IGL"
        elif "IGKJ" in jc or "IGKV" in jc:
            loc = "IGK"

    tail_region = seq[70:]

    # 1) Intact check first (strict no-op on already-clean sequences)
    if loc == "IGK":
        m = _IGK_INTACT_RE.search(tail_region)
        if m:
            fv = seq[:70 + m.end()]
            if set(fv).issubset(_VALID_AA_SET):
                return seq, "OK"
    elif loc == "IGL":
        m = _IGL_INTACT_RE.search(tail_region)
        if m:
            fv = seq[:70 + m.end()]
            if set(fv).issubset(_VALID_AA_SET):
                return seq, "OK"
    else:
        for rx in (_IGK_INTACT_RE, _IGL_INTACT_RE):
            m = rx.search(tail_region)
            if m:
                fv = seq[:70 + m.end()]
                if set(fv).issubset(_VALID_AA_SET):
                    return seq, "OK"

    # 2) Attempt conservative J-C junction 1-bp frameshift repair
    # Infer locus from N-terminal germline hallmarks if not explicitly supplied
    if not loc:
        if seq.startswith(("QS", "SY", "QP", "QA", "NF", "LP", "SS")):
            loc = "IGL"
        else:
            loc = "IGK"

    if loc == "IGL":
        m2 = _IGL_JC_RE.search(tail_region)
        if m2:
            prefix = seq[:70 + m2.end()]
            if set(prefix).issubset(_VALID_AA_SET):
                return prefix + "TVL", "REPAIRED_JC"
    else:
        m2 = _IGK_JC_RE.search(tail_region)
        if m2:
            prefix = seq[:70 + m2.end()]
            if set(prefix).issubset(_VALID_AA_SET):
                tail = "DIK" if "IGKJ3" in jc else "EIK"
                return prefix + tail, "REPAIRED_JC"

    return seq, "UNREPAIRED"


def apply_optional_fr4_repair(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply `repair_vl_fr4_frameshift` to `vl_c` (or `vl`) column of an antibody DataFrame."""
    work = df.copy()
    vl_col = "vl_c" if "vl_c" in work.columns else "vl"
    locus_col = next((c for c in ("l_locus", "vl_locus", "light_locus", "locus") if c in work.columns), None)
    j_col = next((c for c in ("vl_j", "j_call_vl", "j_call", "light_j") if c in work.columns), None)

    repaired_seqs: list[str] = []
    statuses: list[str] = []
    counts = {"OK": 0, "REPAIRED_JC": 0, "UNREPAIRED": 0}
    for idx, row in work.iterrows():
        loc_v = str(row[locus_col]) if locus_col and pd.notna(row[locus_col]) else ""
        j_v = str(row[j_col]) if j_col and pd.notna(row[j_col]) else ""
        new_vl, st = repair_vl_fr4_frameshift(str(row[vl_col]), locus=loc_v, j_call=j_v)
        repaired_seqs.append(new_vl)
        statuses.append(st)
        counts[st] = counts.get(st, 0) + 1

    work[vl_col] = repaired_seqs
    work["vl_fr4_status"] = statuses
    return work, counts
