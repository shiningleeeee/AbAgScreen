# AbAgScreen methods and interpretation guide

[English](GUIDE.md) · [简体中文](GUIDE_zh.md) · [Project overview](../README.md) · [Workflow examples](../examples/expected_workflow.md)

**What can you infer from `ab_ag_iptm_best` = 0.84?** In at least one predicted structure, the model assigned high confidence to the relative placement of one antibody chain and one antigen chain. The value does not imply an 84% probability of binding or give an estimate of the dissociation constant (K<sub>D</sub>).

This guide assumes familiarity with antibody experiments and introduces the structural prediction concepts needed to read the results. Use the file index below to locate a result. Section 2 explains structural confidence, and Section 3 works through the numbers behind one row of output.

## 1. Define the question

| Research question | Evidence needed | What to report |
| --- | --- | --- |
| Which candidates should have priority for experimental testing? | A ranking for one target under comparable conditions. Evaluating it requires independent experimental labels | The number of experimentally positive candidates among the top K for a fixed testing budget |
| Where might a confirmed binder recognize its antigen? | Antigen residues in contact with the antibody in predicted structures. Assessing accuracy requires a reference structure or independent epitope evidence | Candidate epitopes, overlap across poses and, where possible, localization error against a reference |

A model can recover a plausible epitope for a known binder while also assigning high scores to experimental negatives. **Evaluate epitope localization and binder ranking separately.**

### File index

These names follow the [standard pipeline](../scripts/run_pipeline.sh). Individual command-line tools can write to different paths.

| File | What to look for first |
| --- | --- |
| `stage1_scores.csv` | Sequence scores. `active_rank_col_<target>` names the column used to rank that target. The first rows in the file need not be the highest scoring |
| `stage2_manifest.csv` | The jobs submitted for structural prediction. Check candidate identity using `job_id` or the combination of `panel` and `ab_key` |
| `boltz2_scores.csv` | Boltz-2 parsing status, valid sample count, antibody–antigen chain pair scores and contact summaries |
| `chai1_scores.csv` | Optional Chai-1 results. `c1_iptm_all` lists individual sample scores |
| `dual_model_fused.csv` | Results from the two models. Check `fusion_status` before interpreting the within-panel rank |
| `.cif` coordinate files | Three-dimensional coordinates for each pose. The standard CSV files summarize contacts. Check the corresponding structure for individual residue positions |

A **panel** (`panel`) groups candidates evaluated against the same target definition. For comparisons, also check the antigen construct, chain composition, template conditions and sampling settings. In field names below, `<target>` stands for the target identifier in your table.

## 2. What the models estimate

### Stage 1. Sequence scoring

VH and VL denote the variable domains of the antibody heavy and light chains. Complementarity-determining regions (CDRs) are variable segments that often participate in antigen recognition. AbAgScreen uses IgBert and ESM-2 to extract sequence features. Two predictive models then produce scores. The default `hybrid_<target>` combines MultiSAAI-MC and CDR-DualEncoder with weights of 0.45 and 0.55, respectively.

Sequence screening reduces the number of candidates passed to the structural models. Any positives removed at this stage are lost to subsequent ranking. For example, if screening retains 12 of the original 20 positives, even perfect downstream ranking can recover at most 60% of all positives. When a run bypasses sequence screening (`--skip_stage1`), an absent sequence score should remain missing.

### Stage 2. Predicting complex structures

A co-folding model predicts the structures of multiple chains and their relative positions together. Each sample yields a candidate pose. The default request is 4 poses. They share a model and inputs and do not constitute 4 independent experiments. An **epitope** is the region of an antigen recognized by an antibody. A predicted contact region is a hypothesis about that epitope.

A multiple sequence alignment (MSA) describes variation across homologous sequences. A structural template supplies a reference conformation. Even an antibody-free template can influence the prediction. Chain composition and the representation of glycans affect which surfaces are accessible in the model. Record these conditions when reporting results. For intrinsically disordered regions (IDRs), a single static pose may poorly represent the conformational ensemble. Low confidence alone cannot rule out binding.

### Four measures of structural confidence

The Template Modeling score (TM-score) measures three-dimensional similarity to a reference structure. When the true structure is unknown, the model estimates structural accuracy. Consider three scales when reading the table. How reliable is the local geometry around one residue? How certain is the relative position of two regions? How confident is the model in the overall arrangement of different chains?

| Measure | Interpretation | Limitation |
| --- | --- | --- |
| **pLDDT** (predicted Local Distance Difference Test) | Confidence in the local geometry around a residue. Higher values indicate greater confidence | Both chains may have credible local structures while their relative positions are wrong. pLDDT does not measure thermal stability |
| **PAE** (Predicted Aligned Error) | Expected position error at one residue, in Å, if the predicted and true structures were aligned using the local frame of another residue. Lower values indicate greater confidence in relative placement | PAE measures uncertainty in position. It cannot be read as the distance between the residues or the amplitude of molecular motion |
| **pTM** (predicted TM-score) | Estimated agreement of the overall model with the true structure, derived from predicted alignment error distributions. Range 0–1 | Large domains can dominate the overall score even when a particular interface is uncertain |
| **ipTM** (interface predicted TM-score) | Confidence in the relative placement of different chains. Higher values indicate greater confidence. Range 0–1 | The score provides no direct estimate of binding free energy, affinity or the probability of a positive assay |

**How are PAE and ipTM related?** The PAE matrix retains position-specific information. Swapping the reference and evaluated residues can change the error estimate. Boltz-2 derives TM-based scores from the same predicted error distributions, assigning more weight to small errors. ipTM summarizes cross-chain information. A simple mean or reciprocal of the PAE matrix cannot reproduce it. These measures share information, so they do not provide independent confirmation.

## 3. Reading one Boltz-2 result

### From chain pairs to `best` and `mean`

Consider an antibody heavy chain A, a light chain B and an antigen chain C. Global ipTM can include the A–B relationship. The pairs of interest here are A–C and B–C. For each antibody–antigen chain pair, AbAgScreen averages the available directional scores. It then takes the highest pair score for that pose. For a multichain antigen, the default calculation includes every verified antigen protein chain.

In this **illustrative example**, the chain pair columns already contain the directional averages.

| Pose | A–C | B–C | Highest pair score for this pose |
| --- | ---: | ---: | ---: |
| 1 | 0.84 | 0.32 | 0.84 |
| 2 | 0.35 | 0.42 | 0.42 |
| 3 | 0.36 | 0.33 | 0.36 |
| 4 | 0.27 | 0.38 | 0.38 |

- `ab_ag_iptm_best` is **0.84**, with `best_pair_chains` equal to `A-C`. The Boltz-2 table sorts by this score by default.
- `ab_ag_iptm_mean` is **0.50**, the mean of the last column. `ab_ag_iptm_top2` is **0.63**, the mean of its two highest values.
- `n_ge_060` is **1/4**, and `frac_ge_060` is **0.25**. These fields count valid poses that reach the reporting threshold of 0.60.

Four scores of 0.50 would give the same mean. **The mean alone tells you neither the spread of scores nor whether the poses contact the same site.** Here, only one pose reached 0.60. That observation alone cannot establish a false positive.

### Do the poses contact the same region?

`pose_jaccard` compares sets of antigen residues in contact with the antibody. The parser tracks chain identity and residue position and uses an antibody–antigen heavy-atom distance of at most 5 Å to define a contact. Jaccard similarity is the size of the intersection divided by the size of the union.

For example, {10, 11, 12} and {11, 12, 13} on the same chain share 2 positions out of 4 distinct positions, giving **0.50**. With 4 valid poses there are 6 pairwise comparisons. The reported value is their mean. A pair with two empty sets contributes 0. The field is missing if fewer than two poses are available.

Similar contact regions can still accommodate different antibody orientations. A low overlap can also reflect shifts in the boundaries of a single region.

### Do all the best values in a row describe the same pose?

**They can come from different poses.** `best_model` identifies the pose with the highest antibody–antigen ipTM. For `min_sym_pae_best`, the parser averages the two PAE directions for each antibody–antigen residue pair, then takes the minimum across all available pairs and poses. The calculation includes pairs outside the contact region. One very low value may come from a single residue pair in a different pose. Match the model identifier to its coordinates and error matrix when interpreting an individual structure.

## 4. Field reference

### Check data availability first

| Field | Interpretation |
| --- | --- |
| `parse_status` | `OK` indicates successful parsing. A `PARTIAL` row may still have a usable score. Check `parse_error`, `n_samples` and `n_valid_models`. `FAILED`, `MISSING` and `STALE_MISMATCH` identify failure, absent output and a mismatch with the current job, respectively |
| `pae_status` | Reports the error matrix separately. Values include `OK`, `PARTIAL`, `MISSING`, `TRUNCATED` and `CORRUPT`. ipTM may be available even when the matrix is missing. Document coverage when reporting PAE |
| `fusion_status` | `BOTH_OK` means both primary scores are usable for fusion. `B2_ONLY`, `C1_ONLY` and `BOTH_FAILED` identify rows with one or no usable score. Count each category separately |

Treat computational failures as missing observations. When comparing performance, report the original cohort size, how many records each method scored, the size of the common subset and the number of positives with missing scores.

### Sequence scores and controls

| Field | Definition and limits |
| --- | --- |
| `hybrid_<target>`, `active_rank_col_<target>` | The default combined score and the name of the column actually used for ranking. Check the manifest to see which candidates reached Stage 2 |
| `rel_margin_<target>`, `bg_rel_margin_<target>` | The target's hybrid score minus the mean for the other selected targets or for a fixed background panel, respectively. The first requires multiple targets. A positive margin shows a relative score advantage only |
| `polyreactivity_flags` | Advisory flags based on sequence properties of the third heavy-chain CDR (CDR-H3). An empty field cannot establish experimental specificity |
| `clonotype_cluster_id`, `clonotype_size` | Group identifier and membership count with approximate clonotype deduplication enabled. Sequence similarity alone cannot establish lineage |

For few-shot adaptation, report the number and source of same-target labels used for adaptation. Keep members of each clonal family in the same data split and reserve test data that played no role in adaptation or model selection. Having a few positives does not guarantee better ranking of new candidates.

### Structural scores and diagnostics

| Field | Definition and limits |
| --- | --- |
| `global_iptm_best`, `ab_ag_pair_mean` | The first is the maximum global ipTM. The second averages antibody–antigen pair scores within each pose, then averages across poses. Section 3's `ab_ag_iptm_mean` averages the per-pose maxima |
| `target_ag_iptm_best`, `target_best_pair_chains` | Additional chain-specific results when `--score_ag_chains` is set. The original `ab_ag_iptm_best` still covers all antigen protein chains |
| `top10_pae_best` | Average the 10 lowest symmetrized cross-chain PAE values in each pose, then take the smallest such average across poses. Units are Å |
| `cdr_frac_best` | Fraction of contacting antibody residues in the highest-ipTM pose assigned to CDRs by an approximate annotation. This residue count does not measure contributions to binding energy |
| `n_polar_35_mean`, `salt_bridges_best` | Mean number of cross-interface N/O atom pairs within 3.5 Å, and the number of oppositely charged atom pairs within 4 Å in the highest-scoring pose. Geometric counts alone cannot establish hydrogen bonding or quantify energy |
| `gly_hit_55A_best`, `gly_hit_85A_best` | When assessed, counts of potential N-glycosylation sites near the antibody in the highest-scoring pose at 5.5 and 8.5 Å, respectively. Actual occupancy is unknown |
| `ab_plddt_median`, `ab_nac_plddt_median` | Average pLDDT over all antibody residues or over the approximate non-CDR subset (NAC) in each pose, then take the median across available poses. Both fields use a 0–1 scale and describe local confidence in the antibody |
| `b2_rank_mean_pae`, `b2_rank_iptm_nac`, `b2_rank_iptm_pae_nac` | Equal-weight means of within-panel percentile ranks for the indicated components. The ipTM term uses `ab_ag_iptm_mean`, the PAE term uses negative `min_sym_pae_best` and the NAC term uses `ab_nac_plddt_median`. Eligible rows can differ by score |
| `gfp_decoy_iptm_mean`, `sticky_ab_flag` | Optional GFP control score and flag. `HIGH_STICKY` indicates that a control rule fired. `OUTLIER_1SAMPLE` indicates a high maximum below the criteria for the previous flag. `NO_DECOY` means the control is unavailable. These flags cannot establish polyreactivity |

### Interpreting two models together

Boltz-2 and Chai-1 can have different raw score distributions. Within each panel, the software ranks `ab_ag_iptm_best` and `c1_iptm_best` separately among `BOTH_OK` rows. Ranks start at 1 for the lowest score, with average ranks for ties. Each rank becomes `(rank − 0.5) / number of candidates`. The mean of these two values is `dual_panel_rank_50_50`.

For example, ascending ranks of 10 and 8 among 10 eligible candidates give **(0.95 + 0.75) / 2 = 0.85**. This score depends on the comparison set. Adding or removing candidates can change it even if the raw scores stay fixed.

- `fallback_rank_score` provides a separate ranking that allows a single-model fallback. Check `score_source` to identify the source. Only rows with two usable scores receive a strict dual rank.
- `BOTH_HIGH` in `agreement_flag` indicates that both raw scores reached their respective thresholds. The defaults are Boltz-2 ≥ 0.60 and Chai-1 ≥ 0.25. The flag does not compare the predicted contact sites or establish experimental binding.

## 5. Evaluating performance

### Ranking under a testing budget

AUROC estimates the probability that a randomly selected positive ranks above a randomly selected negative, with half credit for ties. If only K candidates can be tested, also report **Precision@K** (the proportion of positives in the top K) and **Recall@K** (the proportion of all positives recovered in the top K). With P positives among N candidates, random selection of K candidates yields `K × P / N` expected hits.

In the [five-panel IgDesign development benchmark](./IGDESIGN_BENCHMARK.md), the three-way ranking selected 61 positives in 113 slots. Pooled Precision@K was **61/113 = 53.98%**. There were 128 positives across the original panels, so end-to-end Recall@K was **61/128 = 47.66%**. Only 86 positives passed the first screen. Using 86 as the denominator would measure recovery conditional on reaching the reranking step.

The [GRAND_52 ranking evaluation](../results/tables/grand52_cluster_bootstrap_audit.json) covers 7 panels, 52 pairs and 26 antibody clusters. There are 26 positive and 26 negative labels, including constructed mismatched controls. On comparable within-panel ranks, Boltz-2 achieved an AUROC of **0.6598** and the equal-weight ensemble achieved **0.6820**. The difference was **+0.0222**, with a paired antibody-cluster bootstrap 95% confidence interval of **[−0.0985, +0.1545]**. This interval includes zero, so the data do not establish a consistent benefit from combining models.

### Epitope localization for confirmed binders

The [epitope evaluation table](../results/tables/grand52_epitope_head_to_head.csv) compares predicted and reference contact residues for 19 known positive structures. Precision is the fraction of predicted residues in the reference set. Recall is the fraction of reference residues recovered. F1 is their harmonic mean.

| Criterion for recovering the reference site at F1 ≥ 0.40 | Structures meeting the criterion |
| --- | ---: |
| Highest-scoring Boltz-2 pose only | 3/19 |
| Highest-scoring Chai-1 pose only | 4/19 |
| Either model's highest-scoring pose, inspecting two poses | 6/19 |
| Best match in hindsight across four poses per model, accepting either model | 12/19 |

The last row asks whether sampling ever recovered the reference site. Selecting the best match requires knowing the reference, so 12/19 cannot estimate the success rate of picking one pose prospectively. The F1 threshold here applies only to localization.

## 6. Reporting checklist

- State the question, antigen construct, software version, template and MSA conditions, and requested and valid sample counts.
- Distinguish the original pool, shortlisted candidates, technical failures, untested candidates and experimental negatives. Identify the ranking panel, score column and tie rule.
- Include model and chain identifiers with contact assignments. Separate computational inferences, experimental support and unresolved questions.

**Example wording** — “Across four valid poses, the highest antibody–antigen chain pair ipTM was 0.84 and the mean of the four maxima was 0.50. One pose reached 0.60. The highest score came from chains A–C. Binding and epitope location remain unverified.”

### Further reading

- [EMBL-EBI course on structure prediction](https://www.ebi.ac.uk/training/online/courses/alphafold/) and [Boltz output definitions](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md)
- Implementation details for [scoring and fusion](../src/abagscreen/predict_v3.py), [antibody features](../src/abagscreen/features.py) and [Chai-1 result parsing](../src/abagscreen/run_chai1.py)
