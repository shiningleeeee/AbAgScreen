# Stage-1 v3 Checkpoints (13 files, 165 MB extracted)

Pretrained Stage-1 ensemble weights are distributed via GitHub Releases to keep the Git repository lightweight.

| File pattern | Count | Role | Default in `predict_v3.py` |
|---|---:|---|---|
| `v3_msmc_fam_full_seed{42,102,202}.pt` | 3 | `MultiSAAI-MC v3` residue cross-attention (`TestC3 = 0.6202`, `SAbC3 = 0.6506`) | Yes (`w_msmc = 0.45`) |
| `v3_dual_cdr_exp_seed{42..402}.pt` | 5 | `CDR-DualEncoder v3` zero-shot paired IgBert + ESM-2 (`TestC3 = 0.5920`, `SAbC3 = 0.6568`) | Yes (`w = 0.55`) |
| `v3_prod_dual_seed{42..402}.pt` | 5 | Replay-adapted head-only (`TestC3 = 0.5890`; prefer zero-shot for tiny-N targets such as `EBNA1`/`gB`) | Opt-in (`--use_prod`) |

The default released `0.45 / 0.55` hybrid (`v3_msmc_fam_full + v3_dual_cdr_exp`) achieves `TestC3 = 0.6075` and `SAbC3 = 0.6596` (all 8 SHA-256 hashes audited in `results/tables/v3_default_hybrid_audit.json`). Always verify checksums before loading checkpoints.

## Download and Verify

```bash
# Option A: via GitHub CLI
gh release download v0.1.0 -p abagscreen-checkpoints-v3.tar.gz

# Option B: direct curl (no gh CLI required — recommended on fresh cloud GPU instances)
curl -fSL https://github.com/shiningleeeee/AbAgScreen/releases/download/v0.1.0/abagscreen-checkpoints-v3.tar.gz -o abagscreen-checkpoints-v3.tar.gz

tar -xzf abagscreen-checkpoints-v3.tar.gz && rm abagscreen-checkpoints-v3.tar.gz
cd checkpoints && sha256sum -c SHA256SUMS.txt
```
