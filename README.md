# AbAgScreen

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/shiningleeeee/AbAgScreen/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

**AbAgScreen** is a two-stage antibody–antigen screening and 3D epitope mapping pipeline that combines sequence-based pre-screening (paired IgBert and ESM-2 650M) with structure co-folding (Boltz-2.2.1 and optional Chai-1 v2). It ships with curated reference constructs and antibody-free apo templates for Epstein–Barr virus (EBV: `gB`, `gH/gL[/gp42]`, `gp42`, `gp350`, `EBNA1`) and Chikungunya virus (CHIKV: `E3-E2-E1`), and supports arbitrary single- or multi-chain antigens via `--custom_ag`.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Candidate CSV<br/>(name, vh, vl)"] --> B["Stage 1: Sequence Filter<br/>Paired IgBert + ESM-2 650M<br/>+ cross-target rel_margin"]
    B -->|"Top-K YAMLs<br/>(homooligomers, apo templates,<br/>optional GFP decoy)"| C["Stage 2a: Boltz-2.2.1<br/>4 samples x 75 steps"]
    B -->|"Optional FASTAs"| D["Stage 2b: Chai-1 v2<br/>Reuses Boltz-2 MSAs<br/>(.csv -> .aligned.pqt)"]
    C -->|"Cached MSAs"| D
    C --> E["Protein-Only Parser<br/>cross-chain ipTM, sym PAE,<br/>contacts, GFP flag"]
    D --> F["Chai-1 Parser<br/>cross-chain ipTM & PAE/PDE"]
    E --> G["Ranked Output CSV<br/>(ab_ag_iptm_best or<br/>50/50 dual panel-rank)"]
    F --> G
```

1. **Stage 1 (Sequence screening)**: Embeds paired heavy/light chains with `Exscientia/IgBert` and `facebook/esm2_t33_650M_UR50D`, scoring candidates with an ensemble of `MultiSAAI-MC v3` and `CDR-DualEncoder v3`. When scoring two or more targets, it also reports cross-target relative margins (`rel_margin_<target>`) to detect antibodies with broadly elevated baseline scores.
2. **Stage 2a (Boltz-2.2.1 co-folding)**: Emits Boltz-2 YAMLs with automatic shared-entity handling for homooligomers (`id: [C, D, E]`), optional antibody-free apo templates, optional GFP (`1EMA`) stickiness decoys, and optional covalent `NAG` glycans at `N-X-S/T` sequons. The parser computes cross-interface `Ab <-> Ag` `ipTM` and symmetric `PAE` strictly over protein chains (excluding intra-Fab `VH-VL`, intra-antigen, and ligand blocks).
3. **Stage 2b (Optional Chai-1 v2 & rank fusion)**: Converts Boltz-2 `.csv` MSAs into Chai-1 `.aligned.pqt` files so MSAs are not recomputed, runs Chai-1 v2 with automatic VRAM offload fallback, and combines Boltz-2 and Chai-1 via 50/50 within-panel rank averaging.

---

## Installation

### 1. Clone and download Stage-1 checkpoints

```bash
git clone https://github.com/shiningleeeee/AbAgScreen.git
cd AbAgScreen

# Download Stage-1 checkpoints (13 .pt files, 152 MB archive) from GitHub Releases
gh release download v0.1.0 -p abagscreen-checkpoints-v3.tar.gz
tar -xzf abagscreen-checkpoints-v3.tar.gz && rm abagscreen-checkpoints-v3.tar.gz
cd checkpoints && sha256sum -c SHA256SUMS.txt && cd ..
```

### 2. Set up environments

Stage 1 (Python 3.12) and Stage 2 (Python 3.11) are kept in separate environments to avoid dependency conflicts:

```bash
bash scripts/setup_envs.sh              # Stage 1 + Boltz-2.2.1
WITH_CHAI1=1 bash scripts/setup_envs.sh # Also create isolated Chai-1 v2 venv
```

Upstream pretrained weights (`facebook/esm2_t33_650M_UR50D`, `Exscientia/IgBert`, `Boltz-2`, and optionally `Chai-1 v2`) are downloaded automatically on first run. A CUDA container definition is also provided in [Dockerfile](Dockerfile) (`docker build -t abagscreen .`, or `--build-arg INSTALL_CHAI1=1`).

---

## Quick Start

List built-in reference viral targets (CPU only, no `torch` required):

```bash
python src/predict_v3.py --list_targets
```

Prepare an input CSV with columns `name,vh,vl` (see [examples/sample_antibodies.csv](examples/sample_antibodies.csv) for four public PDB antibodies) and run the pipeline:

```bash
export STAGE1_PY=/path/to/envs/abagscreen_s1/bin/python
export BOLTZ_BIN=/path/to/envs/abagscreen_boltz/bin/boltz
export CHAI1_PY=/path/to/.venv_chai1/bin/python   # needed only with --with_chai1

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo --top_k 10 --gfp_decoy --with_chai1
```

Pass `--dry_run` to print the commands without executing them. For manual step-by-step CLI usage or custom antigens (`--custom_ag "CHAIN1|CHAIN2"`), see [examples/expected_workflow.md](examples/expected_workflow.md). For few-shot adaptation once experimental binding labels are available, run `python src/finetune_fewshot.py --help`.

---

## Recommended Options by Scenario

| Scenario | Recommended flags | Primary outputs |
|---|---|---|
| Standard binder screening (folded domains) | Default protein-only Boltz-2 + `--emit_decoy_gfp` | `ab_ag_iptm_best`, `ab_ag_iptm_mean`, `n_ge_060`, `min_sym_pae_best` |
| Dual-model cross-checking / epitope coverage | Add `--with_chai1` (`scripts/run_pipeline.sh`) | `dual_panel_rank_50_50`, `agreement_flag` |
| Flexible quaternary complexes (`EBV_gH_gL_gp42`) | `--dual_template_mode` (`--dual_template` in wrapper) | Inspect both un-templated and apo-templated poses |
| Epitope mapping on heavily glycosylated antigens (`EBV_gp350`) | `--add_nglycans` and/or Chai-1 v2 | 3D `<5 Å` contacts (use protein-only runs for binary ranking) |
| Oligomeric crown / inter-protomer epitopes | `CHIKV_E2_AB_trimer`, `EBV_gB_D34_trimer`, `EBV_gB_D1_trimer` | Contacts across symmetric chains `C/D/E` |
| Intrinsically disordered segments (`EBV_EBNA1_1_120`) | Match truncated construct in Stage 1 | `hybrid_*`, `rel_margin_*`, `n_polar_35_mean` |

---

## Benchmarks

Detailed protocol descriptions, per-panel breakdowns, and full provenance are recorded in [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md).

### Stage 1 (Sequence models)

All Stage-1 splits enforce `<40%` antigen sequence identity and `<85%` antibody sequence identity (`C3`) with balanced node degrees (`ab_only = ag_only = 0.5000`):

- **Split leakage control**: Naive random split AUROC is `0.7929` vs `0.5767` under strict `C3`.
- **v3 models**: `MultiSAAI-MC v3` (`TestC3 = 0.6202`, `SAbC3 = 0.6505`), `CDR-DualEncoder v3` (`TestC3 = 0.5920`, `SAbC3 = 0.6568`, `Core4 = 0.6258`, external `AbSci chi3l2 [0% train identity] = 0.9308`), and `v3_hybrid (0.45 / 0.55)` (`TestC3 = 0.6035`, `SAbC3 = 0.6568`).
- **Epitope specificity**: On 230 unseen structures, sequence-only models show `Δ ≈ 0.000` between matched and mismatched antibodies on the same antigen, motivating Stage-2 3D co-folding.

### Stage 2 (Boltz-2.2.1 vs Chai-1 v2 on `GRAND_52`)

Evaluated on 52 degree-balanced complexes (`26` positive / `26` negative across 7 viral panels, exact `1+ / 1−` per antibody) using identical cached paired MSAs, `3` recycles, `75` diffusion steps, `4` samples, `seed = 42`, `0 / 52` failures (peak `16.35 GB` VRAM at `1,024 aa`; Chai-1 pure-MSA mode `use_esm_embeddings=False`):

| Subset | `n` (`pos/neg`) | Boltz-2 `ipTM` | Chai-1 `ipTM` | 50/50 Dual Panel-Rank `[95% CI]` | Two-sided `p` vs Boltz-2 |
|---|---:|---:|---:|---:|---:|
| `C1_24` (initial cohort) | 24 (12/12) | `0.5556` | `0.5972` | `0.6701` `[0.430, 0.871]` | `0.299` |
| `NEW_28` (independent, 0 Ab overlap) | 28 (14/14) | `0.7449` | `0.5510` | `0.6964` `[0.462, 0.900]` | `0.658` |
| `GRAND_52` (all 7 panels) | 52 (26/26) | `0.6509` | `0.5680` | `0.6812` `[0.522, 0.824]`* | `0.690` |
| `GRAND_POST_45` (post-cutoff + non-PDB) | 45 (19/26) | `0.6842` | `0.6518` | `0.7206` `[0.549, 0.875]` | `0.577` |
| `NEW_POST_23` (independent post + non-PDB) | 23 (9/14) | `0.7460` | `0.6587` | `0.7738` (pooled rank `0.8095`) | `0.597` |

*\*CLI exact-tie rounding yields `0.6820`. Pooled dual-model deltas are not statistically significant at `n = 23–52` (`p ≥ 0.30`, 10,000× paired bootstrap).*

- **Model complementarity**: `Boltz-2` and `Chai-1` correlate more strongly on true binders (`r = 0.421`) than on hard negatives (`r = 0.137`). Their raw `ipTM` scales differ (`Boltz-2` mean `0.670 / 0.577` vs `Chai-1` `0.231 / 0.204`), so outputs are combined by rank. `Chai-1` ranked higher on 4/5 EBV panels (`n = 38` dual panel-rank `0.7410`), while `Boltz-2` led on CHIKV `E2|E1` monomers and `EBV_gp42`.
- **Oligomer and apo-template modeling (`Boltz-2`)**: Modeling `CHIKV (E2[0:265])₃` as a homotrimer raised post-cutoff CHIKV AUROC from `0.444 / 0.333` to `0.7778`; adding the apo `5T1D` template to `EBV_gH|gL|gp42` recovered post-cutoff `9ivj` (`0/9 -> 13/23`, `F1 = 0.634`); adding `3FVC` to `EBV_gB` lifted AUROC from `0.500` to `0.688` (`0.875` post-cutoff), and domain trimers recovered `7fbi_3A3` (`F1 = 0.476`), `7fbi_3A5` (`0.522`), and `8yy6_Fab5` (`0.842`).
- **3D `<5 Å` epitope recovery (`19` PDB positives, protein-only)**: At `oracle-4 F1 ≥ 0.40`, Boltz-2 recovered `6/19 (31.6%)`, Chai-1 recovered `8/19 (42.1%)`, and their union reached `12/19 (63.2%)` (`8/11 = 72.7%` post-cutoff `2024–2026`). Including apo-template and trimer runs brings total coverage to `15/19 (78.9%)` (`9/11 = 81.8%` post-cutoff).

<details>
<summary>Benchmark figures (12 vector SVG files in <code>results/figures/</code>)</summary>

1. [fig1_benchmark_ablation.svg](results/figures/fig1_benchmark_ablation.svg) — Random vs strict C3 split ablation
2. [fig2_ebv_chik_targets_and_epitopes.svg](results/figures/fig2_ebv_chik_targets_and_epitopes.svg) — EBV and CHIKV target coverage and native epitopes
3. [fig3_epitope_hotspot_profiles.svg](results/figures/fig3_epitope_hotspot_profiles.svg) — Residue-level epitope hotspot profiles
4. [fig4_v2_vs_v3_progression.svg](results/figures/fig4_v2_vs_v3_progression.svg) — Stage-1 v2 to v3 progression and sequence-only specificity ceiling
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

- **GFP decoy subtraction**: Subtracting `1.0 × GFP ipTM` degraded ranking on non-sticky antibodies (`NEW_POST_23`: `0.746 -> 0.627`, `p = 0.042`). The default sort remains `ab_ag_iptm_best`, with GFP used as an extreme-outlier flag (`HIGH_STICKY` when `gfp_mean ≥ 0.55` or `gfp_frac_ge_060 ≥ 0.50`).
- **BSA (`3V03`) decoy**: Showed no positive correlation with GFP (`r = -0.147`) and lowered AUROC on both C1 and C2; not included in the pipeline.
- **Covalent N-glycans (`--add_nglycans`)**: Improved `<5 Å` epitope recovery on `EBV_gp350` (`3/4` structures rescued, including `9pf9`: `0.00 -> 0.39`), but reduced binary binder AUROC (`gp350`: `0.680 -> 0.480`, `gH/gL`: `0.889 -> 0.667`). Use protein-only runs for binary ranking and `--add_nglycans` for epitope localization on heavily glycosylated antigens.
- **Auxiliary interface features**: `+salt_bridges` and `-gly_hit_85A` improved un-templated Boltz-2 panels (`macro 0.649 -> 0.752`), but degraded on `CHIKV` and `EBV_gB` trimers and did not replicate on Chai-1 coordinates (`macro 0.491 / 0.479`). `dSASA`, clash counts, and apolar fraction did not replicate on `NEW_28`. All are exported as auxiliary columns only.
- **Disordered regions and short peptides**: Boltz-2 `ipTM` is unreliable on intrinsically disordered segments (e.g., `EBV_EBNA1_1_120`) and tends to saturate on short naked peptides (`0.89–0.97`). Match the experimental construct length and combine Stage-1 scores with contact inspection.
- **Small-sample fine-tuning**: Naive target-only fine-tuning reduced general `TestC3` AUROC by `-0.0341`. Keep zero-shot weights when `n_pos < 5`, or use `src/finetune_fewshot.py` with clonotype-grouped CV and forgetting checks.

---

## Repository Structure

```text
├── src/
│   ├── abagscreen/              # Python package
│   │   ├── predict_v3.py        # CLI: Stage 1, Boltz-2 emit/parse, Chai-1 emit, rank fusion
│   │   ├── run_chai1.py         # Chai-1 v2 runner (Boltz MSA reuse, pandas 3 patch, VRAM offload)
│   │   ├── finetune_fewshot.py  # Clonotype-grouped (ab_clu85) few-shot adaptation CLI
│   │   ├── features.py          # Sequence descriptors and anchor-based CDR annotation
│   │   └── models_v3.py         # MultiSAAI-MC v3 and CDR-DualEncoder v3 architectures
│   └── {predict_v3,run_chai1,finetune_fewshot}.py  # CLI entry shims
├── experiments/                 # 29 numbered benchmark and plotting scripts (01..26b)
├── scripts/                     # setup_envs.sh, run_pipeline.sh, check_release.py
├── templates/                   # 4 antibody-free apo mmCIF templates (3FVC, 5T1D, 3N42, 1EMA)
├── data/processed/              # Frozen C3 benchmark splits (v2/v3) & reference_viral_antigens.json
├── checkpoints/                 # SHA256SUMS.txt & download notes (weights hosted on Releases)
├── results/
│   ├── figures/                 # 12 benchmark SVG figures
│   └── tables/                  # Benchmark CSV and JSON tables
├── examples/                    # Sample public PDB CSV and step-by-step walkthrough
├── requirements/                # Portable specs and RTX 4090 pip freeze snapshots
├── tests/                       # 16 unit and regression tests (pytest / unittest)
├── docs/EXPERIMENT_LOGBOOK.md   # Detailed benchmark logbook
├── Dockerfile                   # CUDA container build
└── .github/workflows/ci.yml     # CI workflow
```

---

## Testing

```bash
pytest -v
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
