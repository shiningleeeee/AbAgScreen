# IgDesign development benchmark for three-way reranking

[简体中文](IGDESIGN_BENCHMARK_zh.md) · [Project overview](../README.md) · [Panel results (CSV)](../results/tables/igdesign_reranking.csv)

**With 113 assay slots, the three-way ranking recovered 61 known positives, six more than sequence + Boltz-2.** Precision rose from 48.67% to 53.98%, a gain of **5.31 percentage points**. Four of five panels improved. FXI lost three hits.

This retrospective analysis uses existing surface plasmon resonance (SPR) measurements. All five panels had been used during development. The ESMFold2 evaluation ran offline. The released workflow still uses Boltz-2 with optional Chai-1. This experiment did not evaluate Chai-1 or change the default ranking or CLI.

## Which selections changed?

**SB** combines the sequence score (S) and Boltz-2 (B). **SBE** adds ESMFold2 (E). Both rankings used the same starting panel size N, shortlist size M and final budget K. Added and removed hits count positives unique to each selection.

| Panel | N | M | K | SB hits | SBE hits | Slots changed | Hits added | Hits removed | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACVR2B | 138 | 69 | 28 | 5 | 6 | 6 | 2 | 1 | +1 |
| C5 | 125 | 63 | 25 | 17 | 19 | 3 | 2 | 0 | +2 |
| TNFRSF9 | 117 | 59 | 24 | 12 | 16 | 4 | 4 | 0 | +4 |
| IL36R | 106 | 53 | 22 | 10 | 12 | 5 | 3 | 1 | +2 |
| FXI | 70 | 35 | 14 | 11 | 8 | 3 | 0 | 3 | −3 |
| **Total** | **556** | **279** | **113** | **55** | **61** | **21** | **11** | **5** | **+6** |

The rankings shared **92 selections**. Of the 21 selections unique to each method, 11 were positive for SBE and five for SB. TNFRSF9 contributed the largest gain. Excluding it leaves two extra hits across the other four panels. On FXI, all three replacements displaced a positive with a negative.

## Seven rankings on the same shortlists

Every method used S for the first screen. Even B and E ranked only the M shortlisted candidates. The difference between BE and SBE (56 → 61) measures the contribution of **using the sequence score again during reranking**. It does not tell us what would happen if the first screen were removed.

| Reranking | Hits / 113 | Pooled Precision@K | Macro AUROC | Hit range at tied cutoffs |
| --- | ---: | ---: | ---: | ---: |
| S | 53 | 46.90% | 0.6916 | 53–53 |
| B | 52 | 46.02% | 0.6814 | 51–52 |
| E | 57 | 50.44% | 0.6999 | 57–57 |
| SB | 55 | 48.67% | 0.7076 | 55–55 |
| SE | 57 | 50.44% | 0.7184 | 57–57 |
| BE | 56 | 49.56% | 0.7115 | 56–57 |
| **SBE** | **61** | **53.98%** | 0.7259 | 61–61 |

- **Primary outcome.** Pooling the five panels gives 113 slots. Of 128 positives among 556 candidates, 86 reached the shortlists. End-to-end recall for SBE was 61/128 (47.66%).
- **Macro AUROC.** Each panel contributes equally. Within each full panel, shortlisted candidates rank above everyone else. The remaining candidates follow in sequence-score order. Ties receive half credit.
- **Tie range.** The bounds give the fewest and most hits attainable by changing only the treatment of ties at the selection cutoff. They do not measure statistical uncertainty.

## Data and methods

We used the `Inverse Folding` subset of the [curated SPR data](https://github.com/Jinx-byebye/Antibody-filtering/tree/main/data/antibody_binding_datasets/igdesign_spr) from [IgDesign](https://github.com/AbSciBio/igdesign). Each candidate had at least two reported measurements. Positives bound in all repeats and negatives in none. The analysis uses binary labels and leaves missing affinity values undefined.

1. Rank each panel by descending Stage 1 v3 FP32 sequence score S (`v3_replay`). Retain `M = ⌈N/2⌉` candidates and select `K = ⌈N/5⌉` from that same shortlist for each method.
2. B uses `ab_ag_iptm_best` over four Boltz-2.2.1 samples. E uses `biohub/ESMFold2` (revision `8f063b19`, `esm 3.5.1`) with two samples per seed and two seeds. Each sample contributes the larger of the two directional antibody-chain-to-antigen pair ipTM values. E takes the median within each seed, then the median of those two values.
3. Convert each score to a descending rank within M, averaging ranks for ties. Sum the ranks with equal weights. The lowest sum wins, with ascending `pair_id` as the final tiebreaker. All 35 selections were fixed before joining assay labels in this replay.

ESMFold2 scored 279/279 candidates, including three reused pilot results. There were no failures, retries or missing-score fallbacks. The per-candidate times sum to about **1.8 GPU hours** on an RTX 4090 for E alone. Sequence screening, Boltz-2, alignment preparation and model loading are outside that figure.

## Limits of the evidence

- **Five panels had new E scores.** Two further shortlists had fixed outcomes. IL17A had no positives among 61 candidates and TSLP had 60 positives among 60 candidates. Adding their fixed 0/25 and 24/24 gives 85/162 by arithmetic. Neither panel received inference with this E configuration.
- **An archived configuration recovered 65/113 on the same development panels.** Sampling and other run settings differed. The four-hit gap cannot be attributed to sample count alone.
- **Independent validation remains open.** Related designs within panels make the 113 slots unsuitable as independent tests of cross-target generalization. A subsequent eligibility audit of the [Neumeier et al. OVA cohort](https://doi.org/10.1073/pnas.2113766119) could not reliably map the assay calls for 174 clones to the exact expressed pairs of full heavy- and light-chain variable regions. The OVA antigen sequence (P01012) also appeared in Stage 1 training data. No scoring took place on that cohort.

## Check the numbers

The [CSV](../results/tables/igdesign_reranking.csv) has one row per panel and ranking. Its final three columns compare each selection with SB. Run the following from the repository root to check the 35 rows, the selection changes and the tables in both languages. This check requires no model or GPU. Aggregate data alone cannot reconstruct candidate rankings.

```bash
python -m unittest discover -s tests -p "test_igdesign_benchmark.py"
```
