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
   - To use experimental few-shot models exported by `src/finetune_fewshot.py`, pass `--custom_dual_dir path/to/custom_ckpts` or `--custom_probe_pkl path/to/target_l2_probe.pkl`.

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

5. **(Optional) Run Chai-1 v2 reusing Boltz-2 MSAs and outer-join fuse 50/50 ranks**:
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

Steps 2–5 can also be run via `bash scripts/run_pipeline.sh --input examples/sample_antibodies.csv --targets "EBV_gB EBV_gp350" --out_dir runs/demo --top_k 4 --gfp_decoy --with_chai1 --use_msa_server` (add `--skip_stage1` for known binders; omit `--use_msa_server` if you do not want query sequences sent externally).
