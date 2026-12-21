"""
Chai-1 v2 co-folding runner (`chai_lab==0.6.1`).
  - Cross-interface `per_chain_pair_iptm` (Ab [0,1] <-> Ag [2..]) and symmetric PAE/PDE.
  - `--boltz_msa_dir`: converts Boltz-2 `.csv` MSAs to Chai-1 `.aligned.pqt`.
  - In-process `pandas >= 3.0` groupby compatibility patch for `chai_lab`.
  - TorchScript cache, longest-first ordering, per-module CPU offload fallback, and resume-safe CSV output.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, re, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

try:
    from .features import annotate_cdr_approx, compute_ab_nac_plddt
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from features import annotate_cdr_approx, compute_ab_nac_plddt

CHAI1_RUNNER_VERSION = "0.2.4"
ID_STR_COLUMNS = (
    "job_id", "panel", "ab_key", "sequence_digest", "chai1_config_digest",
    "input_digest", "runner_version", "c1_best_pair_chains", "c1_score_ag_chains",
    "c1_target_best_pair_chains",
)


def compute_chai1_sequence_digest(records: list[tuple[str, str]]) -> str:
    """Compute canonical SHA-256 over (VH, VL, Ag chains), matching predict_v3.compute_sequence_digest."""
    if len(records) < 3:
        raise ValueError(f"Chai-1 FASTA must have >=3 protein records (VH, VL, Ag...), got {len(records)}.")
    payload = {
        "vh": str(records[0][1]).strip().upper(),
        "vl": str(records[1][1]).strip().upper(),
        "ag_chains": [str(s).strip().upper() for _, s in records[2:]],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _parse_score_ag_chains(raw) -> list[str] | None:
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
            raise ValueError(f"--score_ag_chains must contain antigen chain IDs (not antibody chain {cid!r}).")
        if cid not in out:
            out.append(cid)
    return out or None


def score_chai1_sample_metrics(
    pcm: np.ndarray,
    pae: np.ndarray,
    pde: np.ndarray,
    chain_lens: list[int],
    score_ag_chains: list[str] | str | None = None,
) -> dict:
    """Compute full-complex (all Ag chains) and optional target-chain-scoped Chai-1 interface metrics."""
    pcm_a = np.asarray(pcm, dtype=np.float64)
    pae_a = np.asarray(pae, dtype=np.float64)
    pde_a = np.asarray(pde, dtype=np.float64)
    if len(chain_lens) < 3:
        raise ValueError(f"Expected >=3 chain lengths (VH, VL, Ag...), got {len(chain_lens)}.")
    nag = len(chain_lens) - 2
    nab = int(chain_lens[0] + chain_lens[1])
    ag_cids = [chr(ord("C") + i) for i in range(nag)]
    ab_cids = ("A", "B")

    # Residue spans for each antigen chain
    ag_spans: dict[str, tuple[int, int]] = {}
    cur = nab
    for cid, clen in zip(ag_cids, chain_lens[2:]):
        ag_spans[cid] = (cur, cur + int(clen))
        cur += int(clen)

    # Full-complex cross-interface ipTM across all antigen protein chains
    best_ip, best_pair = -np.inf, ""
    for a in (0, 1):
        for gi, cid in enumerate(ag_cids):
            g = 2 + gi
            v = 0.5 * (float(pcm_a[a, g]) + float(pcm_a[g, a]))
            if np.isfinite(v) and v > best_ip:
                best_ip = v
                best_pair = f"{ab_cids[a]}-{cid}"
    if not np.isfinite(best_ip):
        best_ip = float("nan")

    def _pae_pde_for_indices(ag_idx: np.ndarray) -> tuple[float, float, float]:
        if len(ag_idx) == 0 or nab <= 0:
            return float("nan"), float("nan"), float("nan")
        sub_pae = 0.5 * (pae_a[:nab, ag_idx] + pae_a[ag_idx, :nab].T)
        sub_pde = 0.5 * (pde_a[:nab, ag_idx] + pde_a[ag_idx, :nab].T)
        fl = np.sort(sub_pae.ravel())
        return float(fl[0]), float(fl[:min(10, len(fl))].mean()), float(sub_pde.min())

    all_ag_idx = np.arange(nab, cur, dtype=np.int64)
    min_pae, t10_pae, min_pde = _pae_pde_for_indices(all_ag_idx)

    out = {
        "ip": float(best_ip),
        "best_pair": best_pair,
        "ag_chain_ids": ",".join(ag_cids),
        "pae": min_pae,
        "t10": t10_pae,
        "pde": min_pde,
    }

    target_cids = _parse_score_ag_chains(score_ag_chains)
    if target_cids is not None:
        missing = [c for c in target_cids if c not in ag_spans]
        if missing:
            raise ValueError(f"Requested --score_ag_chains {missing} not present in complex antigen chains {ag_cids}.")
        t_ip, t_pair = -np.inf, ""
        for a in (0, 1):
            for cid in target_cids:
                g = 2 + ag_cids.index(cid)
                v = 0.5 * (float(pcm_a[a, g]) + float(pcm_a[g, a]))
                if np.isfinite(v) and v > t_ip:
                    t_ip = v
                    t_pair = f"{ab_cids[a]}-{cid}"
        if not np.isfinite(t_ip):
            t_ip = float("nan")
        t_idx = np.concatenate([np.arange(ag_spans[c][0], ag_spans[c][1], dtype=np.int64) for c in target_cids])
        t_pae, t_t10, t_pde = _pae_pde_for_indices(t_idx)
        out.update({
            "target_ip": float(t_ip),
            "target_best_pair": t_pair,
            "target_pae": t_pae,
            "target_t10": t_t10,
            "target_pde": t_pde,
        })
    return out


def compute_chai1_config_digest(
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    use_esm_embeddings: bool,
    use_msa_server: bool,
    max_unpaired: int = 8192,
    score_ag_chains: list[str] | str | None = None,
    msa_digests: dict[str, str] | None = None,
    runner_version: str = CHAI1_RUNNER_VERSION,
) -> str:
    """Compute SHA-256 over Chai-1 inference config, MSA conversion parameters, and source MSA digests."""
    payload = {
        "runner_version": str(runner_version),
        "recycles": int(recycles),
        "steps": int(steps),
        "samples": int(samples),
        "seed": int(seed),
        "use_esm_embeddings": bool(use_esm_embeddings),
        "use_msa_server": bool(use_msa_server),
        "max_unpaired": int(max_unpaired),
        "score_ag_chains": _parse_score_ag_chains(score_ag_chains) or "ALL",
        "msa_digests": msa_digests or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_chai1_job_digest(
    records: list[tuple[str, str]],
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    use_esm_embeddings: bool,
    use_msa_server: bool,
    runner_version: str = CHAI1_RUNNER_VERSION,
    max_unpaired: int = 8192,
    score_ag_chains: list[str] | str | None = None,
    msa_digests: dict[str, str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over FASTA sequences, inference config, MSA provenance, and runner version."""
    payload = {
        "runner_version": str(runner_version),
        "records": [[str(h), str(s).strip().upper()] for h, s in records],
        "recycles": int(recycles),
        "steps": int(steps),
        "samples": int(samples),
        "seed": int(seed),
        "use_esm_embeddings": bool(use_esm_embeddings),
        "use_msa_server": bool(use_msa_server),
    }
    if max_unpaired != 8192 or score_ag_chains is not None or msa_digests:
        payload["max_unpaired"] = int(max_unpaired)
        payload["score_ag_chains"] = _parse_score_ag_chains(score_ag_chains) or "ALL"
        payload["msa_digests"] = msa_digests or {}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def split_chai1_job_id(jid: str) -> tuple[str, str]:
    """Split `<panel>__<ab_key>` without stripping user `pos_`/`neg_`/`decoy_` prefixes."""
    if "__" not in jid:
        return "default", jid
    panel, tag = jid.split("__", 1)
    if panel.upper() == "DECOY_GFP" and tag.startswith("decoy_"):
        return panel, tag[len("decoy_"):]
    return panel, tag


def plan_chai1_resume(
    existing_df: pd.DataFrame | None,
    current_digests: dict[str, str],
) -> tuple[dict[str, dict], list[dict], list[str]]:
    """Classify previous `chai1_scores.csv` rows against the current batch's job digests.

    Returns:
      - `reusable`: `{job_id: row_dict}` where `job_id`, `input_digest`, and `runner_version` all match.
      - `stale_rows`: historical rows whose `job_id` is NOT in the current batch (isolated out of current CSV).
      - `invalidated_ids`: current-batch `job_id`s whose prior row had a missing or mismatched digest/version.
    """
    reusable: dict[str, dict] = {}
    stale_rows: list[dict] = []
    invalidated_ids: list[str] = []
    if existing_df is None or len(existing_df) == 0:
        return reusable, stale_rows, invalidated_ids
    for rec in existing_df.to_dict("records"):
        jid = str(rec.get("job_id", ""))
        if jid not in current_digests:
            stale_rows.append(rec)
            continue
        prev_dig = "" if pd.isna(rec.get("input_digest")) else str(rec.get("input_digest", "")).strip()
        prev_ver = "" if pd.isna(rec.get("runner_version")) else str(rec.get("runner_version", "")).strip()
        if prev_dig and prev_dig == current_digests[jid] and prev_ver == CHAI1_RUNNER_VERSION:
            reusable[jid] = rec
        else:
            invalidated_ids.append(jid)
    return reusable, stale_rows, invalidated_ids

AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}
POS_AT = {"LYS":{"NZ"}, "ARG":{"NH1","NH2","NE"}}
NEG_AT = {"ASP":{"OD1","OD2"}, "GLU":{"OE1","OE2"}}

def seq_sha256_basename(seq: str) -> str:
    return f"{hashlib.sha256(seq.strip().upper().encode()).hexdigest()}.aligned.pqt"

def read_fasta_records(fp: Path) -> list[tuple[str, str]]:
    recs, hdr, buf = [], None, []
    for raw in fp.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln: continue
        if ln.startswith(">"):
            if hdr is not None: recs.append((hdr, "".join(buf).upper()))
            hdr, buf = ln[1:], []
        else: buf.append(ln)
    if hdr is not None: recs.append((hdr, "".join(buf).upper()))
    return recs

def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert_boltz_csv_to_aligned_pqt(
    csv_p: Path,
    out_dir: Path,
    pair_prefix: str | None = None,
    max_unpaired: int = 8192,
    overwrite: bool = False,
    out_path: Path | None = None,
) -> Path:
    csv_path = Path(csv_p)
    src_sha = _file_sha256(csv_path)
    df = pd.read_csv(csv_path)
    if not {"key", "sequence"}.issubset(df.columns):
        raise ValueError(f"Expected (key, sequence) columns in {csv_path}")
    qseq = str(df.iloc[0]["sequence"]).strip().upper()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(out_path) if out_path is not None else (out_dir / seq_sha256_basename(qseq))
    meta_p = out_p.with_name(out_p.name + ".meta.json")
    expected_meta = {
        "source_sha256": src_sha,
        "pair_prefix": pair_prefix or "",
        "max_unpaired": int(max_unpaired),
        "query_sha256": hashlib.sha256(qseq.encode("utf-8")).hexdigest(),
    }
    if out_p.exists() and not overwrite and meta_p.exists():
        try:
            prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if prev_meta == expected_meta:
                return out_p
        except Exception:
            pass
    seqs, srcs, pkeys, comms, n_unp = [qseq], ["query"], [""], ["query"], 0
    for row in df.iloc[1:].itertuples(index=False):
        k, s = int(row.key), str(row.sequence).strip()
        if not s:
            continue
        if k > 0 and pair_prefix is not None:
            seqs.append(s); srcs.append("uniprot"); pkeys.append(f"{pair_prefix}_{k}"); comms.append("")
        elif n_unp < max_unpaired:
            n_unp += 1; seqs.append(s); srcs.append("uniref90" if n_unp <= 4096 else "bfd_uniclust")
            pkeys.append(""); comms.append("")
    pd.DataFrame({
        "sequence": pd.Series(seqs, dtype="string"),
        "source_database": pd.Series(srcs, dtype="string"),
        "pairing_key": pd.Series(pkeys, dtype="string"),
        "comment": pd.Series(comms, dtype="string"),
    }).to_parquet(out_p, index=False)
    meta_p.write_text(json.dumps(expected_meta, sort_keys=True) + "\n", encoding="utf-8")
    return out_p


def prepare_chai1_job_msas(
    boltz_msa_dir: Path,
    msa_out_dir: Path,
    fastas: list[Path],
    max_unpaired: int = 8192,
) -> dict[str, dict]:
    """Build order-independent, context-isolated per-job Chai-1 MSA directories from Boltz-2 `.csv` MSAs.

    Pairing keys are derived deterministically from sequence content (`sha256(vh|vl)` / `sha256(ag0|ag1|...)`)
    rather than task iteration order, and each job receives its own isolated `by_job/<job_id>/` directory
    populated from a content-addressed `_blobs/` cache keyed by `(seq, source_sha256, pair_prefix, max_unpaired)`.
    """
    msa_root = Path(msa_out_dir).resolve()
    blob_dir = msa_root / "_blobs"
    by_job_root = msa_root / "by_job"
    blob_dir.mkdir(parents=True, exist_ok=True)
    by_job_root.mkdir(parents=True, exist_ok=True)

    seq_to_csv: dict[str, tuple[Path, str]] = {}
    for cp in sorted(Path(boltz_msa_dir).rglob("*.csv")):
        try:
            with open(cp, encoding="utf-8") as fh:
                if not fh.readline().strip().lower().startswith("key,sequence"):
                    continue
                parts = fh.readline().strip().split(",", 1)
                if len(parts) == 2 and len(parts[1]) >= 20:
                    qseq = parts[1].strip().upper()
                    if qseq not in seq_to_csv:
                        seq_to_csv[qseq] = (cp, _file_sha256(cp))
        except Exception:
            continue

    job_msas: dict[str, dict] = {}
    for fp in fastas:
        recs = read_fasta_records(fp)
        if len(recs) < 3:
            continue
        jid = fp.stem
        vh, vl, ags = recs[0][1], recs[1][1], [s for _, s in recs[2:]]
        apref = f"ab_{hashlib.sha256(f'{vh}|{vl}'.encode('utf-8')).hexdigest()[:12]}"
        gpref = f"ag_{hashlib.sha256('|'.join(ags).encode('utf-8')).hexdigest()[:12]}" if len(ags) > 1 else None

        job_dir = by_job_root / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        for stale in job_dir.glob("*.aligned.pqt"):
            stale.unlink()

        chain_specs: list[tuple[str, str, str | None]] = [("0", vh, apref), ("1", vl, apref)] + [
            (str(2 + gi), s, gpref) for gi, s in enumerate(ags)
        ]
        msa_digests: dict[str, str] = {}
        matched_any = False
        for cidx, seq, pref in chain_specs:
            hit = seq_to_csv.get(seq)
            if hit is None:
                continue
            csv_p, src_sha = hit
            cache_key = hashlib.sha256(
                f"{hashlib.sha256(seq.encode('utf-8')).hexdigest()}|{src_sha}|{pref or ''}|{int(max_unpaired)}".encode("utf-8")
            ).hexdigest()[:24]
            blob_p = blob_dir / f"{cache_key}.aligned.pqt"
            convert_boltz_csv_to_aligned_pqt(
                csv_p, blob_dir, pair_prefix=pref, max_unpaired=max_unpaired, out_path=blob_p
            )
            dst_p = job_dir / seq_sha256_basename(seq)
            if dst_p.exists():
                dst_p.unlink()
            shutil.copy2(blob_p, dst_p)
            msa_digests[cidx] = cache_key
            matched_any = True

        job_msas[jid] = {
            "msa_dir": job_dir if matched_any else None,
            "msa_digests": msa_digests,
        }
    return job_msas


def index_and_convert_boltz_msas(boltz_msa_dir: Path, msa_out_dir: Path, fastas: list[Path], max_unpaired: int = 8192) -> int:
    job_msas = prepare_chai1_job_msas(boltz_msa_dir, msa_out_dir, fastas, max_unpaired=max_unpaired)
    uniq_blobs = {dig for info in job_msas.values() for dig in info["msa_digests"].values()}
    return len(uniq_blobs)

def build_chai1_offload_wrapper(base_wrapper_cls, mod, dev, empty_cache_fn=None):
    """Wrap a Chai-1 TorchScript component so it moves to GPU only during forward().

    Stores an explicit reference (`self._wrapped_mod`) rather than assuming the upstream
    `ModuleWrapper` attribute name (`jit_module` in `chai_lab==0.6.1`).
    """
    class _OffloadWrapper(base_wrapper_cls):
        def __init__(self, m, target_dev):
            super().__init__(m)
            self._wrapped_mod = m
            self._target_device = target_dev

        def forward(self, *f_args, **f_kwargs):
            target_dev = f_kwargs.get("move_to_device") or self._target_device
            self._wrapped_mod.to(target_dev)
            try:
                return super().forward(*f_args, **f_kwargs)
            finally:
                self._wrapped_mod.to("cpu")
                if empty_cache_fn is not None:
                    empty_cache_fn()

    return _OffloadWrapper(mod, dev)


def _patch_chai_pandas3_compat() -> None:
    if int(pd.__version__.split(".", 1)[0]) < 3:
        return
    import torch, chai_lab.data.parsing.msas.aligned_pqt as apqt
    from einops import repeat
    from chai_lab.data.dataset.msas.msa_context import MSAContext, NO_PAIRING_KEY
    from chai_lab.data.parsing.msas.a3m import tokenize_sequences_to_arrays
    from chai_lab.data.parsing.msas.data_source import (
        MSADataSource, msa_dataset_source_to_int, msa_dataset_source_to_priority, msa_dataset_source_to_quota,
    )
    def _safe_parse(aligned_pqt_path, quota_sizes=msa_dataset_source_to_quota):
        raw = pd.read_parquet(aligned_pqt_path)
        apqt.AlignedParquetModel.validate(raw, inplace=True)
        assert raw.iloc[0]["source_database"] == "query"
        if quota_sizes is not None:
            raw = pd.concat([t.head(quota_sizes.get(MSADataSource(nm), 1_000_000) - 1)
                             for nm, t in raw.groupby("source_database", sort=False)], ignore_index=True)
        raw = raw.sort_values("source_database", key=lambda s: pd.Series([msa_dataset_source_to_priority[MSADataSource(x)] for x in s]))
        seqs, dels = tokenize_sequences_to_arrays(raw["sequence"].tolist())
        nt = seqs.shape[1]
        ph = torch.asarray([apqt.stable_hash_for_pairkey(k) if k else NO_PAIRING_KEY for k in raw["pairing_key"]], dtype=torch.int32)
        sd = torch.asarray([msa_dataset_source_to_int[MSADataSource(x)] for x in raw["source_database"]], dtype=torch.uint8)
        tok = torch.from_numpy(seqs)
        return MSAContext(tokens=tok, pairing_key_hash=repeat(ph, "s -> s t", t=nt),
                          deletion_matrix=torch.from_numpy(dels), sequence_source=repeat(sd, "s -> s t", t=nt),
                          mask=torch.ones_like(tok, dtype=torch.bool))
    apqt.parse_aligned_pqt_to_msa_context = _safe_parse

def _cif_salt_gly(cif_p: Path, check_gly: bool = True) -> tuple[float, float]:
    import gemmi
    if not cif_p.exists(): return np.nan, np.nan
    chs = [c for c in gemmi.read_structure(str(cif_p))[0] if len(list(c.get_polymer())) > 0]
    if len(chs) < 3: return np.nan, np.nan
    ab_p, ab_n, ab_a = [], [], []
    for c in chs[:2]:
        for r in c.get_polymer():
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z); ab_a.append(pt)
                if rn in POS_AT and a.name in POS_AT[rn]: ab_p.append(pt)
                elif rn in NEG_AT and a.name in NEG_AT[rn]: ab_n.append(pt)
    aba = np.asarray(ab_a, np.float32); ag_p, ag_n, g85 = [], [], 0
    for c in chs[2:]:
        poly = list(c.get_polymer())
        sidx = {m.start() for m in re.finditer(r"N(?=[^P][ST])", "".join(AA3.get(r.name.upper(),"X") for r in poly))} if check_gly else set()
        for i, r in enumerate(poly):
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z)
                if rn in POS_AT and a.name in POS_AT[rn]: ag_p.append(pt)
                elif rn in NEG_AT and a.name in NEG_AT[rn]: ag_n.append(pt)
            if i in sidx:
                nd = [a for a in r if a.name in ("ND2","CG","CA")]
                if nd and float(((aba - np.array([nd[0].pos.x, nd[0].pos.y, nd[0].pos.z], np.float32))**2).sum(-1).min()) <= 72.25:
                    g85 += 1
    sb = sum(int((((np.asarray(x, np.float32)[:,None,:] - np.asarray(y, np.float32)[None,:,:])**2).sum(-1) <= 16.0).sum())
             for x, y in ((ab_p, ag_n), (ab_n, ag_p)) if x and y)
    return sb, g85


def _cif_ab_nac_plddt(cif_p: Path) -> tuple[float, float]:
    """Extract approximate `(ab_nac_plddt, ab_plddt)` on `[0, 1]` from VH/VL (first two polymer chains) of a Chai-1 `.cif`."""
    import gemmi

    if not cif_p.exists():
        return float("nan"), float("nan")
    try:
        st = gemmi.read_structure(str(cif_p))
        if len(st) == 0:
            return float("nan"), float("nan")
        chs = [c for c in st[0] if len(list(c.get_polymer())) > 0]
        if len(chs) < 2:
            return float("nan"), float("nan")
        ab_biso: list[float] = []
        ab_cdr: list[bool] = []
        ab_chain_lens: list[int] = []
        for idx, ch in enumerate(chs[:2]):
            rs = list(ch.get_polymer())
            seq = "".join(AA3.get(r.name.upper(), "X") for r in rs)
            cm = annotate_cdr_approx(seq, is_heavy=(idx == 0))
            n_ch_res = 0
            for i, r in enumerate(rs):
                heavy = [a for a in r if a.element.name != "H"]
                if not heavy:
                    continue
                ca_b = [float(a.b_iso) for a in heavy if a.name == "CA"]
                ab_biso.append(ca_b[0] if ca_b else float(np.mean([a.b_iso for a in heavy])))
                ab_cdr.append(bool(cm[i].sum() > 0))
                n_ch_res += 1
            ab_chain_lens.append(n_ch_res)
        return compute_ab_nac_plddt(ab_biso, ab_cdr, chain_lengths=ab_chain_lens)
    except Exception:
        return float("nan"), float("nan")


def _find_chai1_job_cifs(job_out_dir: Path) -> list[Path]:
    """Locate predicted `.cif` files for one Chai-1 job, including OOM-split `s0/` and `s1/` subdirectories."""
    if not job_out_dir.exists() or not job_out_dir.is_dir():
        return []
    direct = sorted(job_out_dir.glob("pred.model_idx_*.cif"))
    if direct:
        return direct
    split_cifs: list[Path] = []
    for sub_name in ("s0", "s1"):
        sub = job_out_dir / sub_name
        if sub.is_dir():
            split_cifs.extend(sorted(sub.glob("pred.model_idx_*.cif")))
    if split_cifs:
        return split_cifs
    return sorted(p for p in job_out_dir.rglob("*.cif") if p.is_file())


def _is_valid_unit_float(val) -> bool:
    if val is None:
        return False
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(fv) and 0.0 <= fv <= 1.0)


def backfill_chai1_row_nac(row: dict, job_out_dir: Path) -> bool:
    """Offline-backfill missing `c1_ab_nac_plddt_median` / `c1_ab_plddt_median` on a cached Chai-1 row from existing CIFs."""
    need_nac = not _is_valid_unit_float(row.get("c1_ab_nac_plddt_median"))
    need_all = not _is_valid_unit_float(row.get("c1_ab_plddt_median"))
    if not (need_nac or need_all):
        return False
    cifs = _find_chai1_job_cifs(job_out_dir)
    if not cifs:
        return False
    nacs, alls = [], []
    for cp in cifs:
        nv, av = _cif_ab_nac_plddt(cp)
        if not np.isnan(nv):
            nacs.append(nv)
        if not np.isnan(av):
            alls.append(av)
    updated = False
    if need_nac and nacs:
        row["c1_ab_nac_plddt_median"] = round(float(np.median(nacs)), 4)
        updated = True
    if need_all and alls:
        row["c1_ab_plddt_median"] = round(float(np.median(alls)), 4)
        updated = True
    return updated


def backfill_chai1_csv_nac(out_csv: Path, out_dir: Path) -> tuple[pd.DataFrame, int]:
    """Offline-backfill missing approximate NAC/pLDDT columns in an existing `chai1_scores.csv` from `out_dir/<job_id>/` CIFs."""
    csv_p = Path(out_csv)
    if not csv_p.exists() or csv_p.stat().st_size == 0:
        raise FileNotFoundError(f"Chai-1 CSV not found or empty: {csv_p}")
    df = pd.read_csv(csv_p, dtype={c: str for c in ID_STR_COLUMNS})
    if "job_id" not in df.columns:
        raise ValueError(f"Chai-1 CSV {csv_p} must contain a 'job_id' column.")
    rows = df.to_dict("records")
    n_updated = 0
    for rec in rows:
        jid = str(rec.get("job_id", "")).strip()
        if jid and backfill_chai1_row_nac(rec, Path(out_dir) / jid):
            n_updated += 1
    out_df = pd.DataFrame(rows)
    if n_updated > 0:
        out_df.to_csv(csv_p, index=False)
    return out_df, n_updated

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chai-1 v2 Runner (with Boltz MSA reuse & OOM fallback)")
    ap.add_argument("--fasta_dir", default=None); ap.add_argument("--fasta", default=None)
    ap.add_argument("--out_dir", default="chai1_out/preds"); ap.add_argument("--out_csv", default="chai1_out/chai1_scores.csv")
    ap.add_argument("--msa_dir", default=None); ap.add_argument("--boltz_msa_dir", default=None)
    ap.add_argument("--msa_cache_dir", default="chai1_out/msas"); ap.add_argument("--max_unpaired", type=int, default=8192)
    ap.add_argument("--use_msa_server", action="store_true"); ap.add_argument("--use_esm_embeddings", action="store_true")
    ap.add_argument("--recycles", type=int, default=3); ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--samples", type=int, default=4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--convert_msa_only", action="store_true")
    ap.add_argument("--backfill_nac_only", action="store_true",
                    help="Offline-backfill missing c1_ab_nac_plddt_median/c1_ab_plddt_median in --out_csv from existing --out_dir CIFs without running GPU")
    ap.add_argument("--score_ag_chains", default=None,
                    help="Optional comma-separated antigen chain IDs (e.g., 'C' or 'C,D') for target-chain-scoped columns alongside all-antigen metrics")
    ap.add_argument("--offload_modules", action="store_true",
                    help="Move TorchScript modules back to CPU after each forward call to reduce peak VRAM")
    args = ap.parse_args(argv)
    if args.backfill_nac_only:
        out_df, n_upd = backfill_chai1_csv_nac(Path(args.out_csv), Path(args.out_dir))
        print(f"Backfilled Chai-1 approximate NAC/pLDDT on {n_upd}/{len(out_df)} row(s) -> {args.out_csv}")
        return
    target_ag_chains = _parse_score_ag_chains(args.score_ag_chains)

    fastas = ([Path(args.fasta)] if args.fasta else []) + (sorted(Path(args.fasta_dir).glob("*.fasta")) if args.fasta_dir else [])
    if not fastas: raise ValueError("Provide --fasta or --fasta_dir with .fasta files.")
    msa_dir = Path(args.msa_dir).resolve() if args.msa_dir else None
    job_msa_map: dict[str, dict] = {}
    if args.boltz_msa_dir:
        cd = Path(args.msa_cache_dir).resolve()
        job_msa_map = prepare_chai1_job_msas(Path(args.boltz_msa_dir), cd, fastas, args.max_unpaired)
        n_uniq = len({dig for info in job_msa_map.values() for dig in info["msa_digests"].values()})
        print(f"Prepared {n_uniq} context-isolated .aligned.pqt MSA blob(s) across {len(job_msa_map)} job(s) -> {cd}")
    elif msa_dir is not None and msa_dir.exists():
        # Include existing static msa_dir file hashes per job for resume provenance
        for fp in fastas:
            recs = read_fasta_records(fp)
            if len(recs) < 3:
                continue
            digs = {}
            for ci, (_, seq) in enumerate(recs):
                cand = msa_dir / seq_sha256_basename(seq)
                if cand.exists():
                    digs[str(ci)] = _file_sha256(cand)[:24]
            job_msa_map[fp.stem] = {"msa_dir": msa_dir, "msa_digests": digs}
    if args.convert_msa_only: return

    import torch, chai_lab.chai1 as c1
    _patch_chai_pandas3_compat()
    offload_state = {"enabled": bool(args.offload_modules)}
    cache: dict[str, torch.jit.ScriptModule] = {}

    def _empty_cuda_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _cached_load(k: str, dev: torch.device):
        if k not in cache:
            torch.jit.set_fusion_strategy([("STATIC", 0), ("DYNAMIC", 0)])
            cache[k] = torch.jit.load(c1.chai1_component(k), map_location="cpu")
        if offload_state["enabled"]:
            return build_chai1_offload_wrapper(c1.ModuleWrapper, cache[k], dev, empty_cache_fn=_empty_cuda_cache)
        return c1.ModuleWrapper(cache[k].to(dev))

    c1.load_exported = _cached_load
    def _offload():
        for m in cache.values(): m.to("cpu")
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    out_root, out_csv = Path(args.out_dir), Path(args.out_csv)
    out_root.mkdir(parents=True, exist_ok=True); out_csv.parent.mkdir(parents=True, exist_ok=True)
    meta = sorted(
        [
            (
                sum(len(s) for _, s in rc),
                fp,
                [len(s) for _, s in rc],
                compute_chai1_sequence_digest(rc),
                compute_chai1_config_digest(
                    args.recycles, args.steps, args.samples, args.seed,
                    args.use_esm_embeddings, args.use_msa_server,
                    max_unpaired=args.max_unpaired, score_ag_chains=target_ag_chains,
                    msa_digests=job_msa_map.get(fp.stem, {}).get("msa_digests"),
                ),
                compute_chai1_job_digest(
                    rc, args.recycles, args.steps, args.samples, args.seed,
                    args.use_esm_embeddings, args.use_msa_server,
                    max_unpaired=args.max_unpaired, score_ag_chains=target_ag_chains,
                    msa_digests=job_msa_map.get(fp.stem, {}).get("msa_digests"),
                ),
            )
            for fp in fastas
            for rc in [read_fasta_records(fp)]
            if len(rc) >= 3
        ],
        key=lambda x: (-x[0], x[1].name),
    )
    current_digests = {fp.stem: dig for _, fp, _, _, _, dig in meta}
    existing_df = (
        pd.read_csv(out_csv, dtype={c: str for c in ID_STR_COLUMNS})
        if out_csv.exists() and out_csv.stat().st_size > 0
        else None
    )
    reusable, stale_rows, invalidated_ids = plan_chai1_resume(existing_df, current_digests)
    if stale_rows:
        stale_csv = out_csv.with_name(out_csv.stem + "_stale_unlisted.csv")
        pd.DataFrame(stale_rows).to_csv(stale_csv, index=False)
        print(f"[WARN] Isolated {len(stale_rows)} out-of-batch Chai-1 row(s) -> {stale_csv}", flush=True)
    if invalidated_ids:
        print(
            f"[INFO] Re-running {len(invalidated_ids)} Chai-1 job(s) whose input/config/version changed: "
            f"{invalidated_ids[:5]}",
            flush=True,
        )
    rows = list(reusable.values())
    n_backfilled = 0
    for rec in rows:
        jid = str(rec.get("job_id", "")).strip()
        if jid and backfill_chai1_row_nac(rec, out_root / jid):
            n_backfilled += 1
    if n_backfilled > 0:
        print(f"[INFO] Backfilled approximate NAC/pLDDT from existing CIFs for {n_backfilled} cached Chai-1 row(s).", flush=True)
    done = set(reusable.keys())
    if rows or (existing_df is not None and len(rows) != len(existing_df)):
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    def _batch(fp, sd, ns, seed, chain_lens, job_msa_dir):
        if sd.exists(): shutil.rmtree(sd)
        sd.mkdir(parents=True, exist_ok=True)
        cand = c1.run_inference(fasta_file=fp, output_dir=sd, use_esm_embeddings=args.use_esm_embeddings,
                                use_msa_server=args.use_msa_server, msa_directory=job_msa_dir,
                                num_trunk_recycles=args.recycles, num_diffn_timesteps=args.steps,
                                num_diffn_samples=ns, seed=seed, device=args.device, low_memory=True)
        res = []
        for i, rd in enumerate(cand.ranking_data):
            pcm = rd.ptm_scores.per_chain_pair_iptm[0].detach().cpu().numpy()
            pae, pde = cand.pae[i].detach().cpu().numpy(), cand.pde[i].detach().cpu().numpy()
            met = score_chai1_sample_metrics(pcm, pae, pde, chain_lens, score_ag_chains=target_ag_chains)
            met.update({
                "gip": float(rd.ptm_scores.interface_ptm[0]),
                "agg": float(rd.aggregate_score[0]),
                "clash": bool(rd.clash_scores.has_clash[0].item()) if hasattr(rd.clash_scores, "has_clash") else False,
                "cif": cand.cif_paths[i],
            })
            res.append(met)
        del cand; _offload(); return res

    t0 = time.time()
    for tot, fp, chain_lens, seq_digest, cfg_digest, digest in meta:
        jid = fp.stem
        if jid in done: continue
        jt0 = time.time()
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        if tot > 1024 and not offload_state["enabled"]:
            print(f"[WARN] {jid}: total length {tot} aa > 1024 enters Chai-1's 1536-token bucket; enabling module offload.", flush=True)
            offload_state["enabled"] = True
        job_msa_dir = job_msa_map.get(jid, {}).get("msa_dir", msa_dir)
        try:
            res, mode = _batch(fp, out_root/jid, args.samples, args.seed, chain_lens, job_msa_dir), f"{args.samples}x1"
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            _offload()
            offload_state["enabled"] = True
            h = max(1, args.samples//2)
            res = _batch(fp, out_root/jid/"s0", h, args.seed, chain_lens, job_msa_dir) + (
                  _batch(fp, out_root/jid/"s1", args.samples-h, args.seed+1, chain_lens, job_msa_dir) if args.samples > h else [])
            mode = f"{h}+{args.samples-h}"
        vram = torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else 0.0
        ips = [x["ip"] for x in res]; bi = int(np.argmax(ips))
        pnl, abk = split_chai1_job_id(jid)
        sb, g85 = _cif_salt_gly(Path(res[bi]["cif"]), not any(k in pnl.upper() for k in ("EBNA1","DECOY_GFP")))
        c1_nacs, c1_plddts = [], []
        for x in res:
            nv, av = _cif_ab_nac_plddt(Path(x["cif"]))
            if not np.isnan(nv):
                c1_nacs.append(nv)
            if not np.isnan(av):
                c1_plddts.append(av)
        row = {
            "job_id": jid, "panel": pnl, "ab_key": abk,
            "sequence_digest": seq_digest, "chai1_config_digest": cfg_digest, "input_digest": digest,
            "runner_version": CHAI1_RUNNER_VERSION, "tot_len": tot, "mode": mode, "sec": round(time.time()-jt0,1),
            "vram_gb": round(vram,2), "c1_ag_chain_ids": res[bi]["ag_chain_ids"],
            "c1_best_pair_chains": res[bi]["best_pair"], "c1_score_ag_chains": ",".join(target_ag_chains) if target_ag_chains else "ALL",
            "c1_iptm_best": round(ips[bi],4),
            "c1_iptm_top2": round(float(np.mean(sorted(ips, reverse=True)[:min(2,len(ips))])),4),
            "c1_iptm_mean": round(float(np.mean(ips)),4), "c1_n_ge_060": int(sum(v>=0.60 for v in ips)),
            "c1_global_iptm_best": round(res[bi]["gip"],4), "c1_agg_best": round(max(x["agg"] for x in res),4),
            "c1_min_pae_best": round(min(x["pae"] for x in res),3), "c1_top10_pae_best": round(min(x["t10"] for x in res),3),
            "c1_min_pde_best": round(min(x["pde"] for x in res),3),
            "c1_ab_nac_plddt_median": round(float(np.median(c1_nacs)), 4) if c1_nacs else np.nan,
            "c1_ab_plddt_median": round(float(np.median(c1_plddts)), 4) if c1_plddts else np.nan,
            "c1_salt_bridges_best": int(sb) if not np.isnan(sb) else np.nan,
            "c1_gly_hit_85A_best": int(g85) if not np.isnan(g85) else np.nan,
            "c1_any_clash": int(any(x["clash"] for x in res)), "c1_iptm_all": ",".join(f"{v:.4f}" for v in ips),
        }
        if target_ag_chains is not None:
            tips = [x["target_ip"] for x in res]
            tbi = int(np.argmax(tips))
            row.update({
                "c1_target_iptm_best": round(tips[tbi], 4),
                "c1_target_iptm_top2": round(float(np.mean(sorted(tips, reverse=True)[:min(2, len(tips))])), 4),
                "c1_target_iptm_mean": round(float(np.mean(tips)), 4),
                "c1_target_best_pair_chains": res[tbi]["target_best_pair"],
                "c1_target_min_pae_best": round(min(x["target_pae"] for x in res), 3),
                "c1_target_top10_pae_best": round(min(x["target_t10"] for x in res), 3),
            })
        rows.append(row)
        done.add(jid); pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[{len(done):02d}/{len(meta)}] {jid:34s} L={tot:4d} c1={ips[bi]:.4f} {mode} {time.time()-jt0:5.1f}s {vram:.1f}GB", flush=True)
    print(f"Done {len(done)}/{len(meta)} Chai-1 runs in {(time.time()-t0)/60:.1f} min -> {out_csv}")

if __name__ == "__main__":
    main()
