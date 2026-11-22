#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <batch_name> [<batch_name2> ...]" >&2
  exit 1
fi

GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
AF3_ROOT="${AF3_RUNS_DIR:-./af3_runs}"
AF3_DB_DIR="${AF3_DB_DIR:?Set AF3_DB_DIR to AlphaFold 3 public database mirror}"
AF3_MODEL_DIR="${AF3_MODEL_DIR:?Set AF3_MODEL_DIR to AlphaFold 3 model weights directory}"
JAX_CACHE="${JAX_CACHE_DIR:-${AF3_ROOT}/jax_cache}"
AF3_IMAGE="${AF3_IMAGE:-alphafold3}"

mkdir -p "${JAX_CACHE}"

for batch in "$@"; do
  in_dir="${AF3_ROOT}/${batch}/inputs"
  out_dir="${AF3_ROOT}/${batch}/out"
  log_file="${AF3_ROOT}/${batch}/run.log"
  if [[ ! -d "$in_dir" ]]; then
    echo "ABORT: missing input dir $in_dir" >&2
    exit 1
  fi
  n_in=$(find "$in_dir" -maxdepth 1 -name '*.json' | wc -l)
  mkdir -p "$out_dir"
  echo "[$(date -Is)] Starting GPU-${GPU_ID} AF3 batch '$batch' ($n_in inputs)..." | tee -a "$log_file"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --device "nvidia.com/gpu=${GPU_ID}" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e TF_FORCE_UNIFIED_MEMORY=true \
    -e XLA_CLIENT_MEM_FRACTION=3.2 \
    -v "${AF3_DB_DIR}:/public_databases:ro" \
    -v "${AF3_MODEL_DIR}:/models:ro" \
    -v "${AF3_ROOT}:/work" \
    -v "${JAX_CACHE}:/jax_cache" \
    "${AF3_IMAGE}" python run_alphafold.py \
      --input_dir="/work/${batch}/inputs" \
      --output_dir="/work/${batch}/out" \
      --db_dir=/public_databases \
      --model_dir=/models \
      --gpu_device=0 \
      --num_diffusion_samples=5 \
      --jax_compilation_cache_dir=/jax_cache \
      --run_data_pipeline=false \
      --run_inference=true \
      --force_output_dir=true >> "$log_file" 2>&1
  echo "[$(date -Is)] Finished GPU-${GPU_ID} AF3 batch '$batch'." | tee -a "$log_file"
done
