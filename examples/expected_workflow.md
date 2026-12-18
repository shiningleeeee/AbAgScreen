# Example Workflow

`examples/sample_antibodies.csv` contains four public RCSB PDB antibodies (`8TNT`, `8YY6`, `9BBN`, `9PF9`).

1. **List built-in reference targets** (CPU only, no `torch` required):
   ```bash
   python src/predict_v3.py --list_targets
   ```

2. **Run Stage-1 sequence scoring and emit Stage-2 inputs** (writes `runs/demo/stage2_manifest.csv` beside `boltz_yamls/`):
   ```bash
   python src/predict_v3.py \
     --input examples/sample_antibodies.csv \
     --targets EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer \
     --out runs/demo/stage1_scores.csv \
     --emit_boltz_dir runs/demo/boltz_yamls \
     --emit_chai1_dir runs/demo/chai1_fastas \
     --top_k 4 --emit_decoy_gfp
   ```
   - For **known binders** (conditional epitope localization without Stage-1 filtering), add `--skip_stage1`.
   - For a **custom antigen**, replace `--targets ...` with `--custom_ag "CHAIN1_SEQ|CHAIN2_SEQ"` (optionally `--template_cif path/to/apo.cif`).
   - To use few-shot models exported by `src/finetune_fewshot.py` (e.g., `v0.2.3` Pareto-validated `--strategy adaptive_dual_proto`), pass `--custom_probe_pkl path/to/target_adaptive_dual_proto.pkl` (or `--custom_dual_dir path/to/custom_ckpts`). For libraries with canonical 1-bp VL J–C FR4 sequencing frameshifts, add opt-in `--repair_fr4`.

3. **Run Boltz-2.2.1** (24 GB VRAM settings; `--use_msa_server` sends query sequences to Boltz-2's remote ColabFold MSA endpoint — omit for offline/local-MSA runs):
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   boltz predict runs/demo/boltz_yamls --out_dir runs/demo/boltz_out \
     --model boltz2 --use_msa_server --no_kernels \
     --recycling_steps 3 --sampling_steps 75 --diffusion_samples 4 \
     --max_parallel_samples 1 --num_subsampled_msa 256 --seed 42
   ```

4. **Parse Boltz-2 outputs** (CPU; strict cross-interface protein-only metrics with `parse_status` and manifest alignment):
   ```bash
   python src/predict_v3.py \
     --parse_boltz_dir runs/demo/boltz_out \
     --manifest_csv runs/demo/stage2_manifest.csv \
     --out runs/demo/boltz2_scores.csv
   ```

   Outputs include strict cross-interface `ab_ag_iptm_best`, `ab_ag_iptm_mean`, `min_sym_pae_best`, `b2_rank_mean_pae` (within-panel Boltz-2 mean `ipTM` + min `PAE` rank blend), and `parse_status`.

5. **(Optional) Run Chai-1 v2 reusing Boltz-2 MSAs and outer-join fuse 50/50 ranks** (outputs both `dual_panel_rank_50_50` and single-antibody `dual_raw_mean_50_50`):
   ```bash
   python src/run_chai1.py \
     --fasta_dir runs/demo/chai1_fastas \
     --boltz_msa_dir runs/demo/boltz_out \
     --out_dir runs/demo/chai1_out --out_csv runs/demo/chai1_scores.csv

   python src/predict_v3.py \
     --fuse_boltz_csv runs/demo/boltz2_scores.csv \
     --fuse_chai1_csv runs/demo/chai1_scores.csv \
     --manifest_csv runs/demo/stage2_manifest.csv \
     --out runs/demo/dual_model_fused.csv
   ```

6. **(Optional) Same-target few-shot adaptation (`n_pos >= 5`, `v0.2.3`)**:
   ```bash
   python src/finetune_fewshot.py \
     --input my_target_elisa.csv --target EBV_gH_gL_gp42 \
     --strategy adaptive_dual_proto --repair_fr4 \
     --out_dir runs/fewshot_probe --save_best
   ```
   Then pass `--custom_probe_pkl runs/fewshot_probe/EBV_gH_gL_gp42_adaptive_dual_proto.pkl` directly into `src/predict_v3.py` or `scripts/run_pipeline.sh`.

Steps 2–5 can also be run via `bash scripts/run_pipeline.sh --input examples/sample_antibodies.csv --targets "EBV_gB EBV_gp350" --out_dir runs/demo --top_k 4 --gfp_decoy --with_chai1 --use_msa_server` (add `--skip_stage1` for known binders, `--custom_probe_pkl PATH` for a trained few-shot probe, or `--repair_fr4` for VL J–C FR4 repair; omit `--use_msa_server` if you do not want query sequences sent externally).
