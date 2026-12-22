# AbAgScreen Plain-Language Guide: How It Works & How to Read Results

[English](GUIDE.md) | [简体中文](GUIDE_zh.md) | [Back to README](../README.md)

> **Who is this guide for?**
> If you are a wet-lab biologist, clinician, collaborator, or newcomer to computational immunology, the main README's flags and acronyms (`ipTM`, `PAE`, `NAC`, `MSA`, `apo templates`) can look intimidating. This guide skips the heavy math and explains four practical things in plain English: **what AbAgScreen actually does, why each step exists, what the output spreadsheet columns mean, and how to pick candidates for wet-lab testing.**

---

## 1. The Big Picture: A Two-Round Job Interview

In antibody discovery, you often face one of two bottlenecks:
1. You have dozens to thousands of candidate antibody sequences (heavy chain `VH` + light chain `VL`), and **expressing and testing all of them by ELISA / SPR is expensive and slow**.
2. You already have experimentally confirmed binders, and you want to know **where on the antigen they bind (epitope mapping)**.

`AbAgScreen` approaches this like a **two-round job interview**:

```mermaid
flowchart LR
    A["Your Input<br/>Candidate antibodies (VH, VL)<br/>+ Target antigen sequence"] --> B["Round 1: Stage 1<br/>Sequence-only resume screen<br/>Scores hundreds in seconds"]
    B -->|"Top candidates<br/>(skip if pool is small)"| C["Round 2a: Stage 2<br/>Boltz-2 3D co-folding<br/>4 independent 3D handshakes"]
    C -->|"Optional second judge"| D["Round 2b: Cross-check<br/>Chai-1 3D co-folding<br/>Catches single-model hallucinations"]
    C --> E["Ranked CSV tables<br/>+ 3D complex files (.cif)"]
    D --> E
```

- **Round 1 (Stage 1 — Sequence Screening) = Resume screening**:
  Reads only the amino-acid text sequences using two protein language models (`IgBert` specialized in antibodies, `ESM-2` trained on general proteins). It is **very fast** (seconds for hundreds or thousands of sequences) and is used either to trim large libraries down to a shortlist, or to run target-specific few-shot adaptation once you already have a few confirmed wet-lab hits.
- **Round 2 (Stage 2 — 3D Structure Co-Folding) = Live handshake test**:
  Feeds each antibody together with the antigen into a 3D structure predictor (`Boltz-2`, with optional `Chai-1` cross-checking). The AI folds both proteins together in 3D space to check whether the antibody's binding fingers (**CDR loops**) form a tight, consistent interface with the antigen, producing `.cif` 3D structure files you can open in Mol*, PyMOL, or ChimeraX.

---

## 2. Why Is the Pipeline Built This Way? (The Reasoning)

### 1. Why two stages instead of only Stage 1 or only Stage 2?
- **Why not Stage 1 alone?**
  Reading sequence text alone cannot "see" 3D geometry. In strict benchmarks, sequence-only models cannot tell where on an antigen a specific antibody binds, and zero-shot ranking on completely unseen targets has modest accuracy.
- **Why not run Stage 2 on everything?**
  3D co-folding takes roughly tens of seconds to a few minutes of GPU time per antibody. For large libraries (hundreds to thousands of clones), deduplicating near-identical sister clones (`--dedup_clonotypes`) and/or pre-filtering with Stage 1 saves substantial compute.
- **When should you skip Stage 1 (`--skip_stage1`)?**
  1. **Your candidate pool is already small** (e.g., tens to ~100–200 clones, or fits your GPU budget after clonotype deduplication): go straight to Stage 2 so Stage 1 cannot accidentally discard true binders;
  2. **Your antibodies are already proven binders** and you only want 3D epitope localization: use `--skip_stage1`.

### 2. Why run 4 structure samples and optionally add a second engine (Chai-1)?
- **Guarding against lucky false positives**: 3D diffusion models are stochastic. Running only 1 prediction can occasionally jam a non-binder into a random pocket with a misleadingly high score. Sampling **4 independent poses** lets you compare the single best try (`best`), the 4-sample average (`mean`), and whether all 4 poses actually land on the same patch (`pose_jaccard`).
- **Why cross-check with Chai-1 (`--with_chai1`)?**
  `Boltz-2` and `Chai-1` agree much more closely on true binders than on hard non-binders. Asking two independent AI judges to fold the same complex helps filter out single-model overconfident false poses and substantially increases the odds that at least one top pose recovers the true 3D epitope.

### 3. Why include "stickiness / background controls" (GFP decoy, `bg_rel_margin`, `polyreactivity_flags`)?
Real immune repertoires contain **polyreactive ("sticky") antibodies**—often with long, aromatic, hydrophobic, or strongly positively charged CDR-H3 loops—that adhere nonspecifically to many proteins. AI models can be fooled by them too. `AbAgScreen` adds three **advisory warnings (never silent deletions)**:
1. **Stage-1 sequence flags (`polyreactivity_flags`)**: zero-GPU checks for unusually long/aromatic, positively charged, or hydrophobic CDR-H3 loops;
2. **Stage-1 background margin (`bg_rel_margin_*`)**: compares each antibody's score on your target against a fixed panel of unrelated background proteins to check whether the score is target-specific or universally inflated;
3. **Stage-2 GFP decoy (`--gfp_decoy` / `--emit_decoy_gfp`)**: co-folds the antibody against an unrelated protein (GFP); if it sticks strongly to GFP too, it is flagged `HIGH_STICKY`.

> **Why aren't GFP or background scores subtracted by default?**
> Benchmarking showed that blindly subtracting GFP scores or background baselines can hurt accuracy on clean, non-sticky antibodies and certain targets. Therefore, default sorting stays conservative while exposing these controls side by side for inspection.

### 4. Why do multi-chain complexes, apo templates, and glycans matter?
- **Physiological multi-chain / trimer complexes**: Many viral proteins (such as EBV `gB`, `gH/gL/gp42`, or CHIKV `E3-E2-E1`) naturally assemble as complexes or trimers. Folding a single isolated chain exposes artificial interior surfaces that would normally be buried.
- **Antibody-free apo templates**: An apo template provides a reference fold of the **antigen alone (with zero antibody present)**. It helps keep large or flexible antigens folded properly without leaking any epitope answer.
- **Covalent N-glycans (`--add_nglycans`)**: Many viral surfaces carry dense sugar shields that physically block antibody access. Benchmarks showed adding glycans helps **3D epitope localization** avoid shielded sites, while slightly hurting **binary binder ranking**—so use protein-only mode for ranking, and add glycans when inspecting epitopes on heavily glycosylated targets.

### 5. What if you already have a few wet-lab hits (`n_pos >= 5`)?
Use **few-shot adaptation** (`src/finetune_fewshot.py --strategy adaptive_dual_proto`). Without retraining the large backbone models, it uses your small set of confirmed binders and non-binders to calibrate a lightweight target-specific scorer, then re-ranks the remaining untested candidates.

---

## 3. Plain-English Dictionary of Output Columns

### Table 1: Stage-1 Sequence Output (`stage1_scores.csv`)

| Column | Plain-English meaning | How to read it | Watch-outs |
| :--- | :--- | :--- | :--- |
| `hybrid_<target>` | **Default Stage-1 score** (ensemble of two sequence models) | **Higher is better** (0–1) | Not a literal binding probability; use only to rank candidates against the same target |
| `bg_rel_margin_<target>` | Target score minus average score on unrelated background proteins | Higher means more target-specific | Helpful for spotting universally high-baseline clones; not automatically better than `hybrid_*` on every target |
| `rel_margin_<target>` | Score advantage on this target vs other targets in the same run | Positive = prefers this target | Only present when scoring ≥ 2 targets together |
| `clonotype_cluster_id` / `clonotype_size` | Antibody family ID / number of sister clones in that family | Spread wet-lab picks across different families | Output when `--dedup_clonotypes` is enabled |
| `polyreactivity_flags` | Sequence-based stickiness warning | Empty is best; flags warrant caution | `LONG_AROM_H3`, `HIGH_POS_CHARGE`, `HIGH_HYDRO_H3`; advisory only |

---

### Table 2: Stage-2 3D Co-Folding Output (`boltz2_scores.csv`)

| Column | Plain-English meaning | How to read it | Watch-outs |
| :--- | :--- | :--- | :--- |
| `parse_status` / `pae_status` | Whether the 3D run and error matrix finished cleanly | **Must be `OK`** | Ignore rows marked `FAILED`, `MISSING`, or `STALE_MISMATCH` |
| `ab_ag_iptm_best` | **Default Stage-2 sort score**: highest antibody–antigen interface confidence across the 4 samples | **Higher is better** (0–1) | Measures the single best try; on unfamiliar targets, check stability columns below too |
| `ab_ag_iptm_mean` | **Average** interface confidence across all 4 samples | **Higher = more consistent** (0–1) | High `best` (e.g., `0.75`) with low `mean` (e.g., `0.35`) signals a noisy one-off pose |
| `n_ge_060` / `frac_ge_060` | How many (or what fraction) of the 4 samples hit `ipTM >= 0.60` | Higher = more reproducible (4/4 is strongest) | Quick visual consistency check |
| `min_sym_pae_best` | Best **position error** (in Å) across the antibody–antigen interface | **Lower is better** (tight interfaces are often `< 5–10 Å`) | Measures how confident the model is about the relative docking geometry |
| `best_pair_chains` | Which chain pair drove the top score (e.g., `A-C` = heavy chain A on antigen chain C) | Verify it contacts the chain you care about | For chaperone/multi-chain targets, pass `--score_ag_chains` and inspect `target_ag_iptm_*` |
| `pose_jaccard` | **Epitope overlap** across the 4 predicted poses | **Higher = same binding site** (0–1) | Low values (e.g., `< 0.3`) mean the 4 runs stuck to different spots on the antigen |
| `cdr_frac_best` | Fraction of antibody interface contacts coming from the **CDR loops** | **Higher is more plausible** | Very low values indicate non-specific framework contact rather than CDR engagement |
| `salt_bridges_best` / `n_polar_35_mean` | Count of interface salt bridges / polar contacts (e.g., H-bonds) | Higher = richer polar chemistry | Auxiliary physics descriptor only; varies strongly by target |
| `gly_hit_55A_best` / `gly_hit_85A_best` | Number of potential antigen N-glycosylation sites near the docked pose | **Lower is better** | High values warn that native sugars may sterically block that epitope |
| `ab_plddt_median` / `ab_nac_plddt_median` | Fold confidence of the antibody overall / its non-CDR framework (`NAC`, approximate) | Higher = cleaner predicted antibody fold | Experimental diagnostic; useful for spotting poorly folded sequences |
| `sticky_ab_flag` / `gfp_decoy_iptm_mean` | **GFP stickiness decoy warning** | **`OK` is best**; watch out for `HIGH_STICKY` | Output when `--gfp_decoy` is enabled (`OUTLIER_1SAMPLE` = only one sample spiked) |
| `b2_rank_mean_pae` / `b2_rank_iptm_pae_nac` | Within-target combined percentile rank blending `mean`, `PAE` (and optional `NAC`) | Closer to `1.0` = higher rank | Auxiliary diagnostic columns; default sort stays `ab_ag_iptm_best` |

---

### Table 3: Dual-Model Cross-Check Output (`dual_fusion.csv`, when `--with_chai1` is enabled)

| Column | Plain-English meaning | How to read it | Watch-outs |
| :--- | :--- | :--- | :--- |
| `fusion_status` | Whether both engines completed | **`BOTH_OK` is best** | `B2_ONLY` / `C1_ONLY` means only one engine succeeded |
| `c1_iptm_best` | Interface score from the second judge (`Chai-1`) | Higher is better within the same target | **Important: Chai-1 raw scores sit on a much lower scale than Boltz-2** (e.g., `0.30–0.45` in Chai-1 can correspond to `0.75` in Boltz-2); **never compare raw numbers directly across engines** |
| `dual_panel_rank_50_50` | **Default dual-model rank** (converts each engine to a 0–1 within-target percentile and averages 50/50) | **Closer to `1.0` is better** | Puts Boltz-2 and Chai-1 on the same footing; populated strictly for `BOTH_OK` rows |
| `fallback_rank_score` | Single-model fallback rank for rows where only one engine succeeded | Closer to `1.0` is better | Kept isolated so partial runs never contaminate strict dual ranks |
| `agreement_flag` | **Did both AI judges agree?** | **`BOTH_HIGH` = top priority** | `B2_ONLY_CHECK` / `C1_ONLY_CHECK` indicates disagreement—inspect the 3D `.cif` poses |

---

## 4. Honest Traffic Light: When to Trust It & When to Be Cautious

No computational tool is a magic bullet. Based on our multi-benchmark evaluations, here is a realistic expectation guide:

### 🟢 Green Light (Strongest Performance)
- **Targets with known structural context or established epitopes**: Especially **engineered / AI-designed antibody libraries, lead-antibody affinity maturation/remodeling, conditional 3D epitope mapping (`--skip_stage1`) of confirmed binders**, and the bundled EBV / CHIKV folded-domain constructs.

### 🟡 Yellow Light (Works Best With Extra Setup)
- **Medium-to-large natural repertoires where you already have ≥ 5 confirmed binders to the same target**: Use few-shot adaptation (`adaptive_dual_proto`) rather than relying on zero-shot Stage 1 alone.
- **Flexible multi-subunit complexes, heavily glycosylated proteins, or intrinsically disordered regions (IDRs)**: Follow the scenario table in the main README (physiological complexes, apo templates, glycans for epitope inspection, or Stage-1 IDR window scans).

### 🔴 Red Light (High False-Positive Risk — Do Not Trust One Number Alone)
- **Elongated / multi-domain unfamiliar targets with no antibody–complex structural precedent + completely blind natural immune repertoires**:
  In this hardest regime, zero-shot sequence scoring can sit near random, and even worse, **single-model Boltz-2 can overconfidently dock true non-binders into arbitrary pockets with `ab_ag_iptm_best > 0.7` (or even `> 0.8`)**, typically accompanied by inconsistent poses across the 4 samples (`low pose_jaccard`, much lower `mean` than `best`). For such targets, **never send a big batch to synthesis based solely on one high `ipTM`**: inspect pose consistency, GFP decoys, and Chai-1 agreement, and validate a small pilot batch first.
- **Short naked peptides (e.g., bare 20-mers)**: Boltz-2 `ipTM` tends to saturate near `0.9+`; always match the folded experimental antigen construct where possible.

> **Bottom line**: Every score in `AbAgScreen` is a **prioritization tool to stretch your experimental budget**, not a replacement for wet-lab confirmation. Always calibrate decision cutoffs against ELISA, SPR, or BLI in your own assay system.

---

## 5. Practical 3-Step Checklist: Picking Antibodies for Wet-Lab Validation

Once `boltz2_scores.csv` (or `dual_fusion.csv`) finishes, follow these three steps:

1. **Step 1 — Filter out technical and stickiness red flags**
   - Require `parse_status == OK` and `pae_status == OK`.
   - For multi-chain antigens, check `best_pair_chains` (or `target_*` columns from `--score_ag_chains`) to make sure the antibody actually touches your target subunit rather than a helper/chaperone chain.
   - Check `sticky_ab_flag` and `polyreactivity_flags`; treat `HIGH_STICKY` candidates skeptically.
2. **Step 2 — Check rank *and* pose consistency**
   - With Chai-1 enabled, prioritize top `dual_panel_rank_50_50` rows labeled `agreement_flag == BOTH_HIGH`.
   - With Boltz-2 alone, among the top `ab_ag_iptm_best` candidates, check that **`ab_ag_iptm_mean` stays reasonably high, `min_sym_pae_best` stays low, `pose_jaccard` shows consistent binding**, and **`cdr_frac_best` confirms real CDR engagement**.
3. **Step 3 — Preserve clonal diversity & glance at the 3D structure**
   - Use `clonotype_cluster_id` so you do not spend your entire synthesis budget on 10 near-identical variants from one clonal family.
   - Drag the top candidates' `.cif` files into [Mol*](https://molstar.org/viewer/), PyMOL, or ChimeraX for a 10-second sanity check: verify that the CDR tips contact an accessible exterior surface of the antigen—not a transmembrane stalk, buried oligomer interface, or heavily glycosylated dead zone.

---

## 6. Quick FAQ

**Q1: Does `ab_ag_iptm_best = 0.80` mean an 80% chance of binding?**
No. `ipTM` is a structural confidence score, not a calibrated binding probability. Typical score ranges vary dramatically across antigens (some targets sit near `0.95`, while true binders on harder targets may sit near `0.55`). Always rank candidates **within the same target panel**.

**Q2: Why did Boltz-2 give `0.72` while Chai-1 gave `0.32` for the same antibody?**
The two models naturally sit on different raw numeric scales—Chai-1 raw `ipTM` values are typically much lower than Boltz-2's. That is why `dual_fusion.csv` converts each model into within-panel percentile ranks before computing `dual_panel_rank_50_50`.

**Q3: I only have 20–50 candidate antibodies. Should I still run Stage 1?**
No—pass `--skip_stage1` and go straight to Stage-2 3D co-folding so Stage 1 cannot inadvertently drop true binders. Stage 1 pays off most when trimming hundreds/thousands of sequences or when paired with few-shot adaptation (`n_pos >= 5`).

**Q4: Is a predicted 3D epitope guaranteed to be exact?**
No. Treat predicted 3D poses as **structural hypotheses** that dramatically narrow down which domains or point mutations to test experimentally (combining Boltz-2 and Chai-1 top poses significantly improves epitope recovery over a single model), then confirm with mutagenesis, competition assays, or experimental structural biology.
