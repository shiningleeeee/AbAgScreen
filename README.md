# AbAgScreen

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/shiningleeeee/AbAgScreen/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

**AbAgScreen** is a two-stage antibody–antigen screening and 3D epitope mapping pipeline combining sequence pre-screening (paired IgBert and ESM-2 650M) with structure co-folding (Boltz-2.2.1 and optional Chai-1 v2). It includes curated reference constructs and antibody-free apo templates for Epstein–Barr virus (EBV: `gB`, `gH/gL[/gp42]`, `gp42`, `gp350`, `EBNA1`) and Chikungunya virus (CHIKV: `E3-E2-E1`), and accepts arbitrary single- or multi-chain antigens via `--custom_ag`.

For experimentally confirmed binders where the goal is **conditional epitope localization** rather than binding classification, Stage 1 can be bypassed directly via `--skip_stage1`.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Candidate CSV<br/>(name, vh, vl)"] --> B["Stage 1: Sequence Filter<br/>Paired IgBert + ESM-2 650M<br/>(or --skip_stage1)"]
    B -->|"Top-K YAMLs + manifest<br/>(homooligomers, apo templates,<br/>optional GFP decoy)"| C["Stage 2a: Boltz-2.2.1<br/>4 samples x 75 steps"]
    B -->|"Optional FASTAs"| D["Stage 2b: Chai-1 v2<br/>Reuses Boltz-2 MSAs<br/>(.csv -> .aligned.pqt)"]
    C -->|"Cached MSAs"| D
    C --> E["Strict Protein-Only Parser<br/>cross-chain ipTM, sym PAE,<br/>contacts, parse_status"]
    D --> F["Chai-1 Parser<br/>cross-chain ipTM & PAE/PDE"]
    E --> G["Outer-Join Output CSV<br/>(BOTH_OK / B2_ONLY / C1_ONLY /<br/>BOTH_FAILED tracked)"]
    F --> G
```

1. **Stage 1 (Sequence screening, optional via `--skip_stage1`)**: Embeds paired heavy/light chains with `Exscientia/IgBert` and `facebook/esm2_t33_650M_UR50D`, scoring candidates with an ensemble of `MultiSAAI-MC v3` and `CDR-DualEncoder v3`. When scoring two or more targets, cross-target relative margins (`rel_margin_<target>`) are reported to flag antibodies with broadly elevated baseline scores.
2. **Stage 2a (Boltz-2.2.1 co-folding)**: Emits Boltz-2 YAMLs (and a `stage2_manifest.csv`) with shared-entity syntax for homooligomers (`id: [C, D, E]`), optional antibody-free apo templates, optional GFP (`1EMA`) stickiness decoys, and optional covalent `NAG` glycans at `N-X-S/T` sequons. The parser computes strict cross-interface `Ab <-> Ag` `ipTM` (maximum over verified `(VH/VL, Ag_protein)` pairs; `ab_ag_pair_mean` also reported) and symmetric `PAE` strictly over verified protein chains—missing or mismatched interface metrics stay `NaN` with explicit `parse_status` / `parse_error` (global `iptm` is reported separately in `global_iptm_best` and never mixed into `ab_ag_iptm_best`).
3. **Stage 2b (Optional Chai-1 v2 & rank fusion)**: Converts Boltz-2 `.csv` MSAs into Chai-1 `.aligned.pqt` files so MSAs are reused, runs Chai-1 v2 with per-module CPU offload fallback for long complexes (`>1,024 aa`) or OOM, and merges Boltz-2 and Chai-1 via outer join (`BOTH_OK`, `B2_ONLY`, `C1_ONLY`, `BOTH_FAILED`). Strict dual-model rank columns are populated only for `BOTH_OK` candidates; single-model fallback ranks are isolated in `fallback_rank_score` / `score_source`.

---

## Installation

### 1. Clone and download Stage-1 checkpoints

```bash
git clone https://github.com/shiningleeeee/AbAgScreen.git
cd AbAgScreen

# Download Stage-1 checkpoints (13 .pt files, 152 MB archive) from GitHub Releases
# (Use `curl -fSL` directly on fresh cloud servers without `gh` CLI)
curl -fSL https://github.com/shiningleeeee/AbAgScreen/releases/download/v0.1.0/abagscreen-checkpoints-v3.tar.gz -o abagscreen-checkpoints-v3.tar.gz
# Or: gh release download v0.1.0 -p abagscreen-checkpoints-v3.tar.gz
tar -xzf abagscreen-checkpoints-v3.tar.gz && rm abagscreen-checkpoints-v3.tar.gz
cd checkpoints && sha256sum -c SHA256SUMS.txt && cd ..
```

### 2. Set up environments

Stage 1 (Python 3.12) and Stage 2 (Python 3.11) are kept in separate environments:

```bash
bash scripts/setup_envs.sh              # Stage 1 + Boltz-2.2.1
WITH_CHAI1=1 bash scripts/setup_envs.sh # Also create isolated Chai-1 v2 venv
```

Bundled reference antigen sequences (`reference_viral_antigens.json`) and the 4 apo mmCIF templates are packaged inside `abagscreen.resources`, so the `abagscreen-predict` / `abagscreen-finetune` entry points can run from outside the repository root (Stage-1 `.pt` checkpoints are external and passed via `--checkpoint_dir`). Upstream weights (`facebook/esm2_t33_650M_UR50D`, `Exscientia/IgBert`, `Boltz-2`, and optionally `Chai-1 v2`) download automatically on first run. A CUDA container build (with `.dockerignore` excluding run outputs, weights, and local files) is provided in [Dockerfile](Dockerfile).

> **Checkpoint integrity & trust**: Always verify downloaded Stage-1 weights with `sha256sum -c checkpoints/SHA256SUMS.txt` (or `python scripts/check_release.py`) before inference. Loading custom `.pt` checkpoints (`torch.load(..., weights_only=False)`) or `.pkl` probes (`pickle.load`) should only be performed on trusted, integrity-verified files.

---

## Quick Start

List built-in reference targets (CPU only, no `torch` required):

```bash
python src/predict_v3.py --list_targets
```

Prepare an input CSV with columns `name,vh,vl` (see [examples/sample_antibodies.csv](examples/sample_antibodies.csv)) and run the pipeline:

```bash
export STAGE1_PY=/path/to/envs/abagscreen_s1/bin/python
export BOLTZ_BIN=/path/to/envs/abagscreen_boltz/bin/boltz
export CHAI1_PY=/path/to/.venv_chai1/bin/python   # needed only with --with_chai1

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo --top_k 10 --gfp_decoy --with_chai1 --use_msa_server
```

**External MSA notice**: `scripts/run_pipeline.sh` keeps remote MSA **OFF by default** so unpublished sequences are never transmitted externally without opt-in. Pass `--use_msa_server` to let Boltz-2.2.1 submit query antibody/antigen sequences to its default remote ColabFold MSA endpoint (`https://api.colabfold.com`), or omit it for offline/local-MSA runs. Custom antigen strings passed to `--custom_ag` are redacted in wrapper command logs. Pass `--dry_run` to inspect commands without running them, or `--skip_stage1` to route experimentally confirmed binders straight to Stage-2 structure prediction and epitope mapping. See [examples/expected_workflow.md](examples/expected_workflow.md) for manual step-by-step CLI commands, custom antigens (`--custom_ag`), and experimental few-shot adaptation (`src/finetune_fewshot.py` -> `--custom_dual_dir` / `--custom_probe_pkl`).

---

## Recommended Options by Scenario

| Scenario | Recommended flags | Primary outputs |
|---|---|---|
| Standard binder screening (folded domains) | Default protein-only Boltz-2 (`3` recycles, `75` steps, `4` samples) + `--emit_decoy_gfp` | `ab_ag_iptm_best`, `ab_ag_iptm_mean`, `b2_rank_mean_pae`, `n_ge_060`, `min_sym_pae_best` |
| Heteromeric viral glycoproteins (`CHIKV E3-E2-E1`, `EBV gH/gL/gp42`) | Co-fold the native physiological chaperone complex (not bare sub-complexes), scoring strictly `Ab <-> target` chains | `ab_ag_iptm_mean`, `b2_rank_mean_pae`, `dual_raw_mean_50_50` |
| Medium-scale libraries (100–500 BCRs) | `--dedup_clonotypes` (`--clonotype_h3_id 0.85`) (+ optional `--repair_fr4` for 1-bp VL J–C frameshifts) -> full-quality Stage-2 on representatives | `*_clonotypes.csv`, `clonotype_cluster_id`, `clonotype_size` |
| Same-target few-shot adaptation (`n_pos >= 5`) | `src/finetune_fewshot.py --save_best --strategy adaptive_dual_proto` -> `--custom_probe_pkl` | `adaptive_dual_proto` (`.pkl`), `cv_oof_predictions.csv` |
| Conditional epitope mapping (known binders) | `--skip_stage1` (+ `--with_chai1` / `--add_nglycans` as needed) | 3D `<5 Å` contacts, `pose_jaccard`, `cdr_frac_best` |
| Dual-model cross-checking | `--with_chai1` (`scripts/run_pipeline.sh`) | `fusion_status`, `dual_panel_rank_50_50`, `dual_raw_mean_50_50`, `agreement_flag` |
| Flexible quaternary complexes (`EBV_gH_gL_gp42`) | `--dual_template_mode` (`--dual_template` in wrapper) | Un-templated and apo-templated poses side by side |
| Heavily glycosylated epitope mapping (`EBV_gp350`) | `--add_nglycans` and/or Chai-1 v2 | 3D `<5 Å` contacts (use protein-only runs for binary ranking) |
| Oligomeric crown / inter-protomer epitopes | `CHIKV_E2_AB_trimer`, `EBV_gB_D34_trimer`, `EBV_gB_D1_trimer` | Contacts across symmetric chains `C/D/E` |
| Intrinsically disordered segments (`EBV_EBNA1_1_120`) | Stage 1 on truncated IDR + `--idr_window_scan` (`--rank_by idr_win_dual_bg_margin`) | `idr_best_win_*`, `idr_win_dual_bg_margin_*`, `bg_rel_margin_*`, `polyreactivity_flags`, `n_polar_35_mean` |

---

## Benchmarks

Detailed experimental provenance, per-panel tables, and the `v0.2.0` cluster-bootstrap addendum are recorded in [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md).

### Stage 1 (Sequence models)

Stage-1 splits control sequence identity (`C3`: `<40%` antigen, `<85%` antibody) with balanced node degrees (`ab_only = ag_only = 0.5000`). Note that pretraining corpora of upstream foundation models (`ESM-2`, `IgBert`, `Boltz-2`, `Chai-1`) cannot be exhaustively audited for indirect overlap.

- **Split sensitivity**: Naive random split AUROC is `0.7929` vs `0.5767` under `C3`, illustrating strong dependence on homology and split construction.
- **Default released vs historical v3 configurations** (`TestC3 n = 1,166`, `SAbC3 n = 402`, `AbSci n = 469`; checkpoint SHA-256 verified in `results/tables/v3_default_hybrid_audit.json` alongside archival `results/tables/v3_results.json`):

| Configuration | Checkpoint / Branch | `ValC3` (`n=1,158`) | `TestC3` (`n=1,166`) | `SAbC3` (`n=402`) | `AbSci` (`azgp1-a` / `chi3l2` / `il36ra`; mean) | Source table |
|---|---|---:|---:|---:|---|---|
| `MultiSAAI-MC v3` (3-seed, released) | `v3_msmc_fam_full_seed*.pt` | `0.6004` | **`0.6202`** | `0.6506` | `0.5331` / `0.7150` / `0.3916` (mean `0.5466`) | `v3_default_hybrid_audit.json` |
| `CDR-DualEncoder v3` (5-seed, released) | `v3_dual_cdr_exp_seed*.pt` | `0.6099` | `0.5920` | `0.6568` | `0.4167` / `0.9308` / `0.8588` (mean `0.7354`) | `v3_default_hybrid_audit.json` |
| **Default released hybrid (`0.45 / 0.55`)** | `v3_msmc_fam_full` + `v3_dual_cdr_exp` | `0.6148` | `0.6075` | **`0.6596`** | `0.4769` / `0.8698` / `0.8439` (mean `0.7302`) | `v3_default_hybrid_audit.json` |
| Historical hybrid (`0.45 / 0.55`, archival) | `v3_msmc_fam_full` + `v3_dual_paired_igb_cdr` (non-`_exp`) | `0.6158` | `0.6035` | `0.6568` | `0.4759` / `0.8489` / `0.8363` (mean `0.7204`) | `v3_results.json` |

  *AbSci denominators & MMseqs2 (`-s 7.5, qcov ≥ 0.3`) antigen homology vs `train_pos_strict`: `azgp1-a` (`n = 95`, `83/12`, max id `0.397`), `chi3l2` (`n = 187`, `66/121`, no MMseqs2 hit — previously stored as `0.0`), `il36ra` (`n = 187`, `73/114`, max id `1.000`, seen antigen). Neither hybrid exceeds standalone `MultiSAAI-MC v3` on `TestC3`.*
- **Sequence-only antibody-conditioned epitope check**: Across 230 unseen structures, tested sequence models showed `Δ ≈ 0.000` between matched and mismatched antibodies on the same antigen (`0.6650 vs 0.6662` SAbDab C3; `0.6269 vs 0.6267` EBV/CHIKV), motivating Stage-2 3D co-folding.
- **Few-shot probe & Stage-2 consensus (`v0.2.3`)**: `src/finetune_fewshot.py` adds `adaptive_dual_proto` (`AdaptiveDualProtoProbe` in `src/abagscreen/fewshot_probes.py`), combining variance-floored dual-view linear probes (`Full-9216 + CDR-4608` `SoftStandardScaler`) with centered multi-epitope smooth cosine prototypes (`SafeLSEProto`) via Bayesian sample-size shrinkage (`w_disc = n_pos / (n_pos + 20)`) in logit space—requiring zero extra foundation models and passing cross-target Pareto non-regression across diverse viral (`EBV`, `CHIKV`, `CMV gB`, `Flu`, `HIV`) and non-viral (`Dsg3`, `TPO`, `RhD`, `Cobratoxin`, `AbBD 4fqi`) cohorts (`--strategy adaptive_dual_proto` avoids noisy inner-CV winner-take-all variance). An opt-in `--repair_fr4` QC helper repairs canonical 1-bp VL J–C FR4 frameshifts (strict no-op on intact sequences). Stage-2 adds zero-parameter `b2_rank_mean_pae` (within-panel Boltz-2 mean `ipTM` + min `PAE` rank blend) and `dual_raw_mean_50_50` (`0.5 * (b2_mean + c1_mean)`, single-antibody consensus) alongside existing default columns.
- **Stage-1 inference diagnostics (`v0.2.2`)**: Every Stage-1 run emits zero-GPU CDR physicochemical descriptors and advisory `polyreactivity_flags` (`LONG_AROM_H3`, `HIGH_POS_CHARGE`, `HIGH_HYDRO_H3`; informational only, never hard-filtered) plus fixed cross-family background margins (`bg_rel_margin_*`, computed even for single-target queries; opt out via `--no_bg_margin`). Raw `hybrid_*` ranking remains the default because background subtraction is target-dependent (e.g., lifting `AbBD/1n8z` `0.681 -> 0.903` and `AbSci/azgp1-a` `0.480 -> 0.560`, while lowering `AbSci/chi3l2` `0.870 -> 0.757` and `SAbC3` `0.659 -> 0.629`). Use `--rank_by bg_rel_margin` or `--idr_window_scan` explicitly when screening disordered regions or checking broadly sticky CDR-H3 baselines.

### Stage 2 (Boltz-2.2.1 vs Chai-1 v2 on `GRAND_52`)

Evaluated on 52 complexes (`26` positive / `26` negative; all 7 viral panels are individually pos/neg balanced, while the `26` unique `ab_key` clusters contribute `1–4` rows each: `7` with `1+ / 0−`, `14` with `1+ / 1−` [all in `NEW_28`], `3` with `1+ / 2−`, and `2` with `1+ / 3−`) using identical cached paired MSAs, `3` recycles, `75` steps, `4` samples, `seed = 42`, `0 / 52` failures (peak `16.35 GB` VRAM at `1,024 aa`; Chai-1 pure-MSA mode `use_esm_embeddings=False`). Confidence intervals and `p` values below use **10,000× antibody-cluster paired bootstrap (`cluster = ab_key`)** from `experiments/27_cluster_bootstrap_audit.py`:

| Subset | `n` (`pos/neg`, Ab clusters) | Boltz-2 `ipTM` | Chai-1 `ipTM` | 50/50 Dual Panel-Rank `[cluster 95% CI]` | `Δ` vs Boltz-2 `[95% CI]` (`p`) |
|---|---:|---:|---:|---:|---:|
| `C1_24` (initial cohort) | 24 (12/12, 12) | `0.5556` | `0.5972` | `0.6701` `[0.469, 0.844]` | `+0.1146` `[-0.164, +0.402]` (`0.390`) |
| `NEW_28` (independent, 0 Ab overlap) | 28 (14/14, 14) | `0.7449` | `0.5510` | `0.6990` `[0.490, 0.916]` | `-0.0459` `[-0.306, +0.219]` (`0.740`) |
| `GRAND_52` (all 7 panels) | 52 (26/26, 26) | `0.6509` | `0.5680` | `0.6820` `[0.551, 0.811]` | `+0.0311` `[-0.140, +0.202]` (`0.695`) |
| `GRAND_POST_45` (post-cutoff + non-PDB)* | 45 (19/26, 24) | `0.6842` | `0.6518` | `0.7206` `[0.582, 0.861]` | `+0.0364` `[-0.121, +0.205]` (`0.633`) |
| `NEW_POST_23` (indep. post + non-PDB)* | 23 (9/14, 14) | `0.7460` | `0.6587` | `0.7738` `[0.559, 1.000]` | `+0.0278` `[-0.237, +0.318]` (`0.909`) |

*Subsets overlap and are not five independent tests. Pooled dual-model deltas are not statistically significant (`p ≥ 0.39`). \*For post-cutoff subsets, `0.7206` (`GRAND_POST_45`) evaluates fixed full-panel ranks on the retained subset; recomputing within-panel ranks strictly inside the 45 retained rows gives `0.7136` `[0.572, 0.858]` (`p = 0.680`; `NEW_POST_23` stays `0.7738`). Leave-one-panel-out sensitivity on `GRAND_52` spans `0.621–0.681` (Boltz-2) and `0.631–0.731` (dual panel-rank).*

- **Model complementarity**: `Boltz-2` and `Chai-1` correlate more on positives (`r = 0.421`) than on hard negatives (`r = 0.137`), with distinct raw `ipTM` scales (`Boltz-2` mean `0.670 / 0.577` vs `Chai-1` `0.231 / 0.204`). `Chai-1` ranked higher on 4/5 EBV panels, while `Boltz-2` led on CHIKV `E2|E1` monomers and `EBV_gp42`.
- **Oligomer and apo-template modeling (`Boltz-2`)**: Modeling `CHIKV (E2[0:265])₃` as a homotrimer raised post-cutoff CHIKV AUROC from `0.444 / 0.333` to `0.7778`; adding the apo `5T1D` template to `EBV_gH|gL|gp42` recovered post-cutoff `9ivj` (`0/9 -> 13/23`, `F1 = 0.634`); adding `3FVC` to `EBV_gB` lifted AUROC from `0.500` to `0.688` (`0.875` post-cutoff), and domain trimers recovered `7fbi_3A3` (`F1 = 0.476`), `7fbi_3A5` (`0.522`), and `8yy6_Fab5` (`0.842`).
- **3D `<5 Å` epitope recovery (`19` PDB positives; `12` post-cutoff `2024–2026`, protein-only)**:
  - **Top-1 (`F1 ≥ 0.40`)**: Boltz-2 `3/19 (15.8%)`, Chai-1 `4/19 (21.1%)`, Top-1 union `6/19 (31.6%)` (`2/12`, `3/12`, `4/12 [33.3%]` post-cutoff). At `Top-1 F1 ≥ 0.30`: Boltz-2 `4/19`, Chai-1 `8/19`, union `10/19 (52.6%)` (`6/12 [50.0%]` post-cutoff).
  - **Oracle-4 (`F1 ≥ 0.40`, candidate generation upper bound across 4 samples)**: Boltz-2 `6/19 (31.6%)`, Chai-1 `8/19 (42.1%)`, dual union `12/19 (63.2%)` (`8/12 [66.7%]` post-cutoff). Across additional apo-template and trimer runs, multi-condition oracle coverage reaches `15/19 (78.9%)`; oracle coverage reflects pose generation capacity rather than blind Top-1 accuracy.

<details>
<summary>Benchmark figures (12 vector SVG files in <code>results/figures/</code>)</summary>

1. [fig1_benchmark_ablation.svg](results/figures/fig1_benchmark_ablation.svg) — Random vs strict C3 split ablation
2. [fig2_ebv_chik_targets_and_epitopes.svg](results/figures/fig2_ebv_chik_targets_and_epitopes.svg) — EBV and CHIKV target coverage and native epitopes
3. [fig3_epitope_hotspot_profiles.svg](results/figures/fig3_epitope_hotspot_profiles.svg) — Residue-level epitope hotspot profiles
4. [fig4_v2_vs_v3_progression.svg](results/figures/fig4_v2_vs_v3_progression.svg) — Stage-1 v2 to v3 progression and sequence-only specificity check
5. [fig5_stage1_vs_stage2_boltz2.svg](results/figures/fig5_stage1_vs_stage2_boltz2.svg) — Stage 1 vs Stage 2 Boltz-2 comparison on C1
6. [fig6_loco_fewshot_overfitting.svg](results/figures/fig6_loco_fewshot_overfitting.svg) — 5-fold `ab_clu85` LOCO few-shot and forgetting audit
7. [fig7_boltz2_c1_vs_c2_templates.svg](results/figures/fig7_boltz2_c1_vs_c2_templates.svg) — Un-templated (C1) vs apo-templated (C2) and GFP decoys
8. [fig8_c3_ablation_and_trimer.svg](results/figures/fig8_c3_ablation_and_trimer.svg) — `gH/gL/gp42` decoupling, BSA decoy control, and CHIKV trimer
9. [fig9_grand52_bootstrap_audit.svg](results/figures/fig9_grand52_bootstrap_audit.svg) — `NEW_28` and `GRAND_52` 10,000× paired bootstrap
10. [fig10_ebv_gb_domain_trimers.svg](results/figures/fig10_ebv_gb_domain_trimers.svg) — `EBV_gB` `(D-III/IV)₃` and `(D-I)₃` homotrimer benchmarks
11. [fig11_glycan_and_physics.svg](results/figures/fig11_glycan_and_physics.svg) — Interface descriptors and covalent `+NAG` shielding
12. [fig12_boltz2_vs_chai1_ensemble.svg](results/figures/fig12_boltz2_vs_chai1_ensemble.svg) — Boltz-2.2.1 vs Chai-1 v2 comparison and epitope union

</details>

---

## Known Limitations and Negative Results

- **GFP decoy subtraction**: Subtracting `1.0 × GFP ipTM` degraded ranking on non-sticky antibodies (`NEW_POST_23`: `0.746 -> 0.627`, row-level bootstrap `p = 0.042`). Default sort remains `ab_ag_iptm_best`, with GFP used as a multi-sample extreme-outlier flag (`HIGH_STICKY`).
- **BSA (`3V03`) decoy**: No positive correlation with GFP (`r = -0.147`) and lowered AUROC on C1 and C2; not included.
- **Covalent N-glycans (`--add_nglycans`)**: Improved `<5 Å` epitope recovery on `EBV_gp350` (`3/4` structures rescued, including `9pf9`: `0.00 -> 0.39`), but reduced binary binder AUROC (`gp350`: `0.680 -> 0.480`, `gH/gL`: `0.889 -> 0.667`).
- **Auxiliary interface features**: `+salt_bridges` and `-gly_hit_85A` improved un-templated Boltz-2 panels, but degraded on trimers and did not replicate on Chai-1 coordinates (`macro 0.491 / 0.479`); `dSASA`, clashes, and apolar fraction failed on `NEW_28`. Exported as auxiliary columns only.
- **Disordered regions and short peptides**: Boltz-2 `ipTM` is unreliable on intrinsically disordered segments (e.g., `EBV_EBNA1_1_120`) and saturates on naked 20-mers (`0.89–0.97`). Match the experimental construct length.
- **Heuristic CDR annotation**: `features.py` uses anchor-based regex heuristics (`C23`, `W41`, `[YF][YFH]C`, `[WF]G.G`) to match Stage-1 training features; diagnostic fallback flags are exposed via `annotate_cdr_approx_with_meta`, and users needing formal IMGT/Chothia numbering should run ANARCI externally.
- **Experimental few-shot adaptation (`src/finetune_fewshot.py`)**: Uses strict head-only L2-SP (`ab_net.6 + scale + bias`, without historical sample replay) or frozen L2 linear probes. Naive target-only fine-tuning causes forgetting (`TestC3 -0.0341`). Pass an independent general validation set via `--val_csv` (never final `TestC3`) with `--max_forgetting` and `--require_forgetting_guard` when exporting neural weights.
- **External validation**: The public benchmarks in `results/tables/` served as development/historical evaluation sets; prospective validation on newly generated independent antibody–antigen cohorts remains user-specific.

---

## Repository Structure

```text
├── src/
│   ├── abagscreen/              # Python package
│   │   ├── predict_v3.py        # CLI: Stage 1, --skip_stage1, Boltz-2 emit/parse, Chai-1 emit, outer fusion
│   │   ├── run_chai1.py         # Chai-1 v2 runner (Boltz MSA reuse, pandas 3 patch, VRAM offload)
│   │   ├── finetune_fewshot.py  # Clonotype-grouped few-shot CLI (AdaptiveDualProtoProbe, L2 probe & head-only L2-SP)
│   │   ├── fewshot_probes.py    # Pure NumPy/sklearn AdaptiveDualProtoProbe, SafeLSEProto & SoftStandardScaler
│   │   ├── features.py          # Sequence descriptors, heuristic CDR annotation & optional --repair_fr4 QC
│   │   └── models_v3.py         # MultiSAAI-MC v3 and CDR-DualEncoder v3 architectures
│   └── {predict_v3,run_chai1,finetune_fewshot}.py  # CLI entry shims
├── experiments/                 # 30 numbered benchmark, bootstrap, and plotting scripts (01..27)
├── scripts/                     # setup_envs.sh, run_pipeline.sh, check_release.py
├── templates/                   # 4 antibody-free apo mmCIF templates (3FVC, 5T1D, 3N42, 1EMA)
├── data/processed/              # Frozen C3 benchmark splits (v2/v3) & reference_viral_antigens.json
├── checkpoints/                 # SHA256SUMS.txt & download notes (weights hosted on Releases)
├── results/
│   ├── figures/                 # 12 benchmark SVG figures
│   └── tables/                  # Benchmark CSVs & JSON audits (incl. cluster bootstrap)
├── examples/                    # Sample public PDB CSV and walkthrough
├── requirements/                # Portable specs and RTX 4090 pip freeze snapshots
├── tests/                       # Unit and regression tests (pytest -v -rs)
├── docs/EXPERIMENT_LOGBOOK.md   # Archival benchmark logbook + v0.2.0/v0.2.1 audit addenda
├── Dockerfile                   # CUDA container build (+ .dockerignore)
└── .github/workflows/ci.yml     # CI workflow (tests, wheel install outside repo root, integrity check)
```

---

## Testing

```bash
pytest -v -rs
python scripts/check_release.py --allow-missing-checkpoints
```

## License and Upstream Credits

Code in this repository is licensed under the [MIT License](LICENSE). Please follow the licenses and citation requirements of the upstream models and datasets:

- **ESM-2** (`facebook/esm2_t33_650M_UR50D`) — MIT License
- **IgBert** (`Exscientia/IgBert`) — Apache-2.0 License
- **Boltz-2** (`boltz==2.2.1`) — MIT License
- **Chai-1** (`chai_lab==0.6.1`, optional) — Apache-2.0 License
- **Public datasets**: SAbDab, AbSci, AbBD, UniProt, RCSB PDB.

*This software is intended for computational candidate prioritization and structural hypothesis generation; probability and confidence thresholds should be calibrated against experimental assays (e.g., ELISA, SPR, BLI).*
