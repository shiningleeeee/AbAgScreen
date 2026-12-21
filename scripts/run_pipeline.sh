#!/usr/bin/env bash
# End-to-end runner: CSV -> [Stage 1 | --skip_stage1] -> Boltz-2.2.1 -> [optional Chai-1 v2] -> rank fusion.
#
# Example (Stage 1 + Boltz-2 + GFP decoy; add --use_msa_server to query remote ColabFold MSA):
#   bash scripts/run_pipeline.sh \
#     --input examples/sample_antibodies.csv \
#     --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350" \
#     --out_dir runs/demo --top_k 10 --gfp_decoy --use_msa_server
#
# Example (Boltz-2 + Chai-1 dual-model workflow):
#   bash scripts/run_pipeline.sh \
#     --input examples/sample_antibodies.csv \
#     --targets "EBV_gB EBV_gp350" --out_dir runs/demo_dual --top_k 5 --with_chai1 --use_msa_server
set -euo pipefail

STAGE1_PY="${STAGE1_PY:-python}"
BOLTZ_BIN="${BOLTZ_BIN:-boltz}"
CHAI1_PY="${CHAI1_PY:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

INPUT=""
TARGETS="EBV_gB EBV_gH_gL_gp42 EBV_EBNA1_DBD CHIKV_E2_AB_trimer"
CUSTOM_AG=""
OUT_DIR="runs/latest"
TOP_K=10
SAMPLES=4
STEPS=75
RECYCLES=3
MSA_SUBSAMPLE=256
SEED=42
USE_MSA_SERVER=0
LOCAL_MSA_DIR=""
SINGLE_SEQ_MSA=0
DUAL_TPL=0
ADD_NGLYCANS=0
GFP_DECOY=0
WITH_CHAI1=0
USE_PROD=0
CUSTOM_PROBE_PKL=""
FORCE_PROBE_TARGET=0
CUSTOM_DUAL_DIR=""
SCORE_AG_CHAINS=""
SORT_BY="auto"
FUSE_SORT_BY=""
SKIP_STAGE1=0
DEDUP_CLONOTYPES=0
REPAIR_FR4=0
CLONO_H3_ID="0.85"
CLONO_VH_ID="0.80"
CLONO_COUNT_COL=""
IDR_WINDOW_SCAN=0
IDR_WIN_SIZE="60"
IDR_WIN_STRIDE="20"
RANK_BY="hybrid"
NO_BG_MARGIN=0
NO_KERNELS=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --targets) TARGETS="$2"; shift 2 ;;
    --custom_ag) CUSTOM_AG="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --top_k) TOP_K="$2"; shift 2 ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --recycles) RECYCLES="$2"; shift 2 ;;
    --msa_subsample) MSA_SUBSAMPLE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dual_template|--dual_template_mode) DUAL_TPL=1; shift ;;
    --add_nglycans) ADD_NGLYCANS=1; shift ;;
    --gfp_decoy) GFP_DECOY=1; shift ;;
    --with_chai1) WITH_CHAI1=1; shift ;;
    --use_prod) USE_PROD=1; shift ;;
    --custom_probe_pkl) CUSTOM_PROBE_PKL="$2"; shift 2 ;;
    --force_probe_target) FORCE_PROBE_TARGET=1; shift ;;
    --custom_dual_dir) CUSTOM_DUAL_DIR="$2"; shift 2 ;;
    --score_ag_chains) SCORE_AG_CHAINS="$2"; shift 2 ;;
    --sort_by) SORT_BY="$2"; shift 2 ;;
    --fuse_sort_by) FUSE_SORT_BY="$2"; shift 2 ;;
    --skip_stage1) SKIP_STAGE1=1; shift ;;
    --dedup_clonotypes) DEDUP_CLONOTYPES=1; shift ;;
    --repair_fr4) REPAIR_FR4=1; shift ;;
    --clonotype_h3_id) CLONO_H3_ID="$2"; shift 2 ;;
    --clonotype_vh_id) CLONO_VH_ID="$2"; shift 2 ;;
    --clonotype_count_col) CLONO_COUNT_COL="$2"; shift 2 ;;
    --idr_window_scan) IDR_WINDOW_SCAN=1; shift ;;
    --idr_win_size) IDR_WIN_SIZE="$2"; shift 2 ;;
    --idr_win_stride) IDR_WIN_STRIDE="$2"; shift 2 ;;
    --rank_by) RANK_BY="$2"; shift 2 ;;
    --no_bg_margin) NO_BG_MARGIN=1; shift ;;
    --local_msa_dir) LOCAL_MSA_DIR="$2"; shift 2 ;;
    --single_sequence_msa) SINGLE_SEQ_MSA=1; shift ;;
    --use_msa_server) USE_MSA_SERVER=1; shift ;;
    --no_msa_server) USE_MSA_SERVER=0; shift ;;
    --use_kernels) NO_KERNELS=0; shift ;;
    --dry_run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      echo "Flags: --input CSV --targets 'T1 T2' [--custom_ag SEQ] --out_dir DIR --top_k N"
      echo "       --samples 4 --steps 75 --recycles 3 --msa_subsample 256 --seed 42"
      echo "       [--dual_template] [--add_nglycans] [--gfp_decoy] [--with_chai1]"
      echo "       [--score_ag_chains 'C,D'] [--sort_by COL] [--fuse_sort_by COL]"
      echo "       [--use_prod] [--custom_probe_pkl PATH] [--force_probe_target] [--custom_dual_dir DIR]"
      echo "       [--skip_stage1] [--repair_fr4] [--dedup_clonotypes] [--clonotype_h3_id 0.85]"
      echo "       [--clonotype_vh_id 0.80] [--clonotype_count_col COL]"
      echo "       [--idr_window_scan] [--idr_win_size 60] [--idr_win_stride 20]"
      echo "       [--rank_by hybrid|rel_margin|bg_rel_margin|idr_win_dual_bg_margin|idr_win_dual_max]"
      echo "       [--no_bg_margin]"
      echo "       MSA mode (pick one): --local_msa_dir DIR | --single_sequence_msa | --use_msa_server [--no_msa_server]"
      echo "       [--use_kernels] [--dry_run]"
      echo "Note:  Remote MSA is OFF by default so private sequences are not sent externally."
      echo "       For offline runs, pass --local_msa_dir DIR (precomputed .csv/.a3m MSAs)"
      echo "       and/or --single_sequence_msa (explicit 'msa: empty' single-sequence mode)."
      echo "       Pass --use_msa_server to allow Boltz-2.2.1 to submit query sequences to its"
      echo "       default remote ColabFold MSA endpoint (https://api.colabfold.com)."
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$INPUT" ]]; then
  echo "[ERROR] --input CSV is required (must contain columns: name, vh, vl)." >&2
  exit 1
fi

is_dual_only_sort_col() {
  case "$1" in
    dual_*|target_dual_*|c1_*|fallback_rank_score) return 0 ;;
    *) return 1 ;;
  esac
}

BOLTZ_SORT_BY="$SORT_BY"
EFFECTIVE_FUSE_SORT_BY="${FUSE_SORT_BY:-$SORT_BY}"
if is_dual_only_sort_col "$SORT_BY"; then
  if [[ "$WITH_CHAI1" != "1" ]]; then
    echo "[ERROR] --sort_by '$SORT_BY' is a dual-model/Chai-1 column and requires --with_chai1." >&2
    exit 1
  fi
  BOLTZ_SORT_BY="auto"
fi
if [[ -n "$FUSE_SORT_BY" && "$FUSE_SORT_BY" != "auto" && "$WITH_CHAI1" != "1" ]]; then
  echo "[ERROR] --fuse_sort_by '$FUSE_SORT_BY' requires --with_chai1." >&2
  exit 1
fi

# Preflight MSA mode check BEFORE running expensive Stage-1/Stage-2 compute.
# Boltz-2.2.1 rejects YAMLs with omitted `msa:` when --use_msa_server is OFF.
if [[ "$USE_MSA_SERVER" == "0" && -z "$LOCAL_MSA_DIR" && "$SINGLE_SEQ_MSA" == "0" ]]; then
  echo "[ERROR] Offline MSA configuration incomplete (remote MSA is OFF by default)." >&2
  echo "        Choose an explicit MSA source before running Boltz-2:" >&2
  echo "          - Offline local MSAs:    --local_msa_dir /path/to/msas (optionally + --single_sequence_msa fallback)" >&2
  echo "          - Offline single-seq:    --single_sequence_msa (writes 'msa: empty'; no external transmission)" >&2
  echo "          - Remote ColabFold MSA:  --use_msa_server (submits sequences to https://api.colabfold.com)" >&2
  exit 1
fi
if [[ -n "$LOCAL_MSA_DIR" && ! -d "$LOCAL_MSA_DIR" ]]; then
  echo "[ERROR] --local_msa_dir does not exist or is not a directory: $LOCAL_MSA_DIR" >&2
  exit 1
fi

run_cmd() {
  local display=()
  local redact_next=0
  local arg
  for arg in "$@"; do
    if [[ "$redact_next" == "1" ]]; then
      local n_aa=${#arg}
      local n_ch
      n_ch=$(awk -F'|' '{print NF}' <<< "$arg")
      display+=("<redacted_custom_ag:${n_ch}_chains,${n_aa}_chars>")
      redact_next=0
    elif [[ "$arg" == "--custom_ag" ]]; then
      display+=("$arg")
      redact_next=1
    elif [[ "$arg" == --custom_ag=* ]]; then
      local val="${arg#--custom_ag=}"
      display+=("--custom_ag=<redacted_custom_ag:${#val}_chars>")
    else
      display+=("$arg")
    fi
  done
  echo "+ ${display[*]}"
  if [[ "$DRY_RUN" == "0" ]]; then
    "$@"
  fi
}

mkdir -p "$OUT_DIR"

# ---- Step 1: Stage-1 sequence scoring (or direct emit with --skip_stage1) ----
S1_ARGS=(src/predict_v3.py --input "$INPUT" --out "$OUT_DIR/stage1_scores.csv"
         --emit_boltz_dir "$OUT_DIR/boltz_yamls" --clean_emit_dir --top_k "$TOP_K"
         --boltz_samples "$SAMPLES" --boltz_steps "$STEPS" --boltz_recycles "$RECYCLES" --boltz_seed "$SEED")
if [[ -n "$CUSTOM_AG" ]]; then
  S1_ARGS+=(--custom_ag "$CUSTOM_AG")
else
  # shellcheck disable=SC2206
  T_ARR=($TARGETS)
  S1_ARGS+=(--targets "${T_ARR[@]}")
fi
if [[ "$USE_PROD" == "1" ]]; then S1_ARGS+=(--use_prod); fi
if [[ -n "$CUSTOM_PROBE_PKL" ]]; then S1_ARGS+=(--custom_probe_pkl "$CUSTOM_PROBE_PKL"); fi
if [[ "$FORCE_PROBE_TARGET" == "1" ]]; then S1_ARGS+=(--force_probe_target); fi
if [[ -n "$CUSTOM_DUAL_DIR" ]]; then S1_ARGS+=(--custom_dual_dir "$CUSTOM_DUAL_DIR"); fi
if [[ -n "$SCORE_AG_CHAINS" ]]; then S1_ARGS+=(--score_ag_chains "$SCORE_AG_CHAINS"); fi
if [[ "$SKIP_STAGE1" == "1" ]]; then S1_ARGS+=(--skip_stage1); fi
if [[ "$REPAIR_FR4" == "1" ]]; then S1_ARGS+=(--repair_fr4); fi
if [[ "$DEDUP_CLONOTYPES" == "1" ]]; then
  S1_ARGS+=(--dedup_clonotypes --clonotype_h3_id "$CLONO_H3_ID" --clonotype_vh_id "$CLONO_VH_ID")
  if [[ -n "$CLONO_COUNT_COL" ]]; then S1_ARGS+=(--clonotype_count_col "$CLONO_COUNT_COL"); fi
fi
if [[ "$IDR_WINDOW_SCAN" == "1" ]]; then
  S1_ARGS+=(--idr_window_scan --idr_win_size "$IDR_WIN_SIZE" --idr_win_stride "$IDR_WIN_STRIDE")
fi
if [[ "$RANK_BY" != "hybrid" ]]; then S1_ARGS+=(--rank_by "$RANK_BY"); fi
if [[ "$NO_BG_MARGIN" == "1" ]]; then S1_ARGS+=(--no_bg_margin); fi
if [[ -n "$LOCAL_MSA_DIR" ]]; then S1_ARGS+=(--local_msa_dir "$LOCAL_MSA_DIR"); fi
if [[ "$SINGLE_SEQ_MSA" == "1" ]]; then S1_ARGS+=(--single_sequence_msa); fi
if [[ "$DUAL_TPL" == "1" ]]; then S1_ARGS+=(--dual_template_mode); fi
if [[ "$ADD_NGLYCANS" == "1" ]]; then S1_ARGS+=(--add_nglycans); fi
if [[ "$GFP_DECOY" == "1" ]]; then S1_ARGS+=(--emit_decoy_gfp); fi
if [[ "$WITH_CHAI1" == "1" ]]; then S1_ARGS+=(--emit_chai1_dir "$OUT_DIR/chai1_fastas"); fi

if [[ "$SKIP_STAGE1" == "1" ]]; then
  echo "=== [Stage 1 skipped] Emitting Stage-2 inputs directly ==="
else
  echo "=== [Stage 1] Sequence screening (paired IgBert + ESM-2 650M) ==="
fi
run_cmd "$STAGE1_PY" "${S1_ARGS[@]}"

# ---- Step 2a: Reconcile stale Boltz-2 outputs & run Boltz-2.2.1 3D co-folding ----
echo "=== [Stage 2a Preflight] Reconciling existing Boltz-2 outputs against stage2_manifest.csv ==="
run_cmd "$STAGE1_PY" src/predict_v3.py \
  --prepare_boltz_dir "$OUT_DIR/boltz_out" \
  --manifest_csv "$OUT_DIR/stage2_manifest.csv"

B_ARGS=(predict "$OUT_DIR/boltz_yamls" --out_dir "$OUT_DIR/boltz_out" --model boltz2
        --recycling_steps "$RECYCLES" --sampling_steps "$STEPS" --diffusion_samples "$SAMPLES"
        --max_parallel_samples 1 --num_subsampled_msa "$MSA_SUBSAMPLE" --seed "$SEED"
        --accelerator gpu --devices 1)
if [[ "$USE_MSA_SERVER" == "1" ]]; then
  echo "[NOTICE] Remote MSA enabled (--use_msa_server): Boltz-2.2.1 will submit query antibody and antigen sequences to its remote MSA server (default: https://api.colabfold.com)."
  B_ARGS+=(--use_msa_server)
else
  echo "[INFO] Remote MSA is OFF (offline mode: local_msa_dir='${LOCAL_MSA_DIR:-none}', single_sequence_msa=${SINGLE_SEQ_MSA})."
fi
if [[ "$NO_KERNELS" == "1" ]]; then B_ARGS+=(--no_kernels); fi

echo "=== [Stage 2a] Boltz-2.2.1 co-folding ==="
run_cmd "$BOLTZ_BIN" "${B_ARGS[@]}"

echo "=== [Stage 2a Provenance] Stamping Boltz-2 provenance sidecars ==="
run_cmd "$STAGE1_PY" src/predict_v3.py \
  --stamp_boltz_dir "$OUT_DIR/boltz_out" \
  --manifest_csv "$OUT_DIR/stage2_manifest.csv"

echo "=== [Stage 2a Parse] Extracting strict protein-only ipTM, PAE & contacts ==="
PARSE_ARGS=(src/predict_v3.py
            --parse_boltz_dir "$OUT_DIR/boltz_out"
            --out "$OUT_DIR/boltz2_scores.csv"
            --strict_provenance)
if [[ "$BOLTZ_SORT_BY" != "auto" ]]; then PARSE_ARGS+=(--sort_by "$BOLTZ_SORT_BY"); fi
if [[ -n "$SCORE_AG_CHAINS" ]]; then PARSE_ARGS+=(--score_ag_chains "$SCORE_AG_CHAINS"); fi
if [[ -f "$OUT_DIR/stage2_manifest.csv" ]] || [[ "$DRY_RUN" == "1" ]]; then
  PARSE_ARGS+=(--manifest_csv "$OUT_DIR/stage2_manifest.csv")
fi
run_cmd "$STAGE1_PY" "${PARSE_ARGS[@]}"

# ---- Step 2b (Optional): Chai-1 v2 (reusing Boltz-2 MSAs) + dual-model rank fusion ----
if [[ "$WITH_CHAI1" == "1" ]]; then
  if [[ -z "$CHAI1_PY" ]]; then
    echo "[ERROR] --with_chai1 set, please export CHAI1_PY=/path/to/venv_chai1/bin/python" >&2
    exit 1
  fi
  echo "=== [Stage 2b] Chai-1 v2 co-folding (reusing Boltz-2 MSAs) ==="
  C1_ARGS=(src/run_chai1.py
           --fasta_dir "$OUT_DIR/chai1_fastas"
           --boltz_msa_dir "$OUT_DIR/boltz_out"
           --msa_cache_dir "$OUT_DIR/chai1_msas"
           --out_dir "$OUT_DIR/chai1_out"
           --out_csv "$OUT_DIR/chai1_scores.csv"
           --recycles "$RECYCLES" --steps "$STEPS" --samples "$SAMPLES" --seed "$SEED")
  if [[ -n "$LOCAL_MSA_DIR" && "$USE_MSA_SERVER" == "0" ]]; then
    # Also scan LOCAL_MSA_DIR if Boltz-2 did not generate new CSV MSAs in boltz_out
    C1_ARGS=(src/run_chai1.py
             --fasta_dir "$OUT_DIR/chai1_fastas"
             --boltz_msa_dir "$LOCAL_MSA_DIR"
             --msa_cache_dir "$OUT_DIR/chai1_msas"
             --out_dir "$OUT_DIR/chai1_out"
             --out_csv "$OUT_DIR/chai1_scores.csv"
             --recycles "$RECYCLES" --steps "$STEPS" --samples "$SAMPLES" --seed "$SEED")
  fi
  if [[ -n "$SCORE_AG_CHAINS" ]]; then C1_ARGS+=(--score_ag_chains "$SCORE_AG_CHAINS"); fi
  run_cmd "$CHAI1_PY" "${C1_ARGS[@]}"

  echo "=== [Fusion] Dual-model 50/50 rank fusion ==="
  FUSE_ARGS=(src/predict_v3.py
             --fuse_boltz_csv "$OUT_DIR/boltz2_scores.csv"
             --fuse_chai1_csv "$OUT_DIR/chai1_scores.csv"
             --out "$OUT_DIR/dual_model_fused.csv"
             --strict_provenance)
  if [[ "$EFFECTIVE_FUSE_SORT_BY" != "auto" ]]; then FUSE_ARGS+=(--sort_by "$EFFECTIVE_FUSE_SORT_BY"); fi
  if [[ -f "$OUT_DIR/stage2_manifest.csv" ]] || [[ "$DRY_RUN" == "1" ]]; then
    FUSE_ARGS+=(--manifest_csv "$OUT_DIR/stage2_manifest.csv")
  fi
  run_cmd "$STAGE1_PY" "${FUSE_ARGS[@]}"
fi

echo ""
echo "Pipeline finished. Outputs written to $OUT_DIR/:"
if [[ "$SKIP_STAGE1" == "0" ]]; then
  echo "  - $OUT_DIR/stage1_scores.csv"
fi
echo "  - $OUT_DIR/boltz2_scores.csv"
if [[ "$WITH_CHAI1" == "1" ]]; then
  echo "  - $OUT_DIR/chai1_scores.csv"
  echo "  - $OUT_DIR/dual_model_fused.csv"
fi
