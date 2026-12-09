#!/usr/bin/env bash
#SBATCH --job-name=grpo-test
#SBATCH --comment="Evaluacion GRPO LoRA pass@8 en test (602 tareas, incluidas plantillas heldout)"
#SBATCH --partition=peteroa-default
#SBATCH --account=curso-iagenerativa
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=outputs/slurm-grpo-test-%j.out
#SBATCH --error=outputs/slurm-grpo-test-%j.err

# Evaluación (pass@k binario, mismo formato que run_dpo_test.sh) de un adaptador LoRA entrenado con
# GRPO (run_grpo.sh). train/train_grpo.py deja el adaptador en
#   checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM>/final_<fecha>/
# y run_hf.py toma el final_* más reciente si se le pasa el directorio padre.
#
# El nombre del modelo (grpo_binaria_sft, grpo_relajada_base, ...) distingue la versión de recompensa y
# el punto de partida, y es el que usa train/colab/Comparacion_Modelos.ipynb:
#   outputs/<MODEL_NAME>_<SPLIT>/<MODEL_NAME>.json
#
# En Peteroa, desde la raíz del repo:
#   MODEL_NAME=grpo_binaria_sft ADAPTER_DIR=checkpoints/grpo_binaria_sft bash run_grpo_test.sh
#   REWARD_VERSION=relajada INIT_FROM=base bash run_grpo_test.sh     # => MODEL_NAME=grpo_relajada_base
#   LEARNING_RATE=5e-5 REWARD_VERSION=binaria INIT_FROM=sft bash run_grpo_test.sh
#       # => MODEL_NAME=grpo_binaria_sft_lr5e-5
#       #    ADAPTER_DIR=checkpoints/grpo_binaria_sft_lr5e-5
#       #    salida outputs/grpo_binaria_sft_lr5e-5_test/grpo_binaria_sft_lr5e-5.json
#   SPLIT=eval MODEL_NAME=grpo_estricta_sft bash run_grpo_test.sh
#   ADAPTER_DIR=checkpoints/grpo_binaria_sft/checkpoint-100 MODEL_NAME=grpo_binaria_sft_ck100 bash run_grpo_test.sh

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  cd "$(dirname "$0")"
  mkdir -p outputs
  echo "No hay asignación SLURM. Enviando el job a la cola (1 GPU H100)..."
  exec sbatch --chdir="$(pwd)" "$0" "$@"
fi

cd "${SLURM_SUBMIT_DIR}"
if [[ ! -f evaluation/run_hf.py ]]; then
  echo "El directorio de trabajo (${SLURM_SUBMIT_DIR}) no es la raíz del repo. Envíalo desde ahí." >&2
  exit 1
fi

export PATH="${HOME}/.local/bin:${PATH}"

if ! type module >/dev/null 2>&1; then
  for _mod in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do
    if [[ -f "${_mod}" ]]; then
      # shellcheck disable=SC1090
      source "${_mod}"
      break
    fi
  done
fi
if type module >/dev/null 2>&1; then
  [[ -n "${CUDA_MODULE:-}" ]] && module load "${CUDA_MODULE}"
fi

# La GPU la fija SLURM. Un .env no debe pisar CUDA_VISIBLE_DEVICES.
_cuda_from_slurm="${CUDA_VISIBLE_DEVICES-__unset__}"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source <(sed 's/\r$//' .env)
  set +a
fi
if [[ "${_cuda_from_slurm}" != "__unset__" ]]; then
  export CUDA_VISIBLE_DEVICES="${_cuda_from_slurm}"
elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES=0
fi

if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

REWARD_VERSION="${REWARD_VERSION:-binaria}"
INIT_FROM="${INIT_FROM:-sft}"
_lr_suffix=""
if [[ -n "${LEARNING_RATE:-}" ]]; then
  _lr_suffix="$("${PY}" -c "import os; from train.train_grpo import lr_suffix; print(lr_suffix(float(os.environ['LEARNING_RATE'])), end='')")"
fi
MODEL_NAME="${MODEL_NAME:-grpo_${REWARD_VERSION}_${INIT_FROM}${_lr_suffix}}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-checkpoints/${MODEL_NAME}}"
SPLIT="${SPLIT:-test}"
K="${K:-8}"
OUT_DIR="${OUT_DIR:-outputs/${MODEL_NAME}_${SPLIT}}"
mkdir -p "${OUT_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

echo "Job ${SLURM_JOB_ID} · nodo $(hostname) · ${SLURM_NODELIST:-} · $(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} · MODEL_NAME=${MODEL_NAME} · SPLIT=${SPLIT} · K=${K}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi no está en el nodo. Vuelve a enviar con CUDA_MODULE=<módulo cuda>." >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

if ! "${PY}" -c "import torch, transformers, peft, accelerate, safetensors, dotenv, tqdm" >/dev/null 2>&1; then
  echo "Faltan dependencias en ${PY}. En el servidor: ${PY} -m pip install -r requirements.txt" >&2
  exit 1
fi

if [[ ! -d "${ADAPTER_DIR}" ]]; then
  echo "No existe ADAPTER_DIR='${ADAPTER_DIR}'." >&2
  echo "Entrena primero con run_grpo.sh (deja checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM>/final_*)." >&2
  exit 1
fi
if [[ ! -f "${ADAPTER_DIR}/adapter_config.json" ]] && ! compgen -G "${ADAPTER_DIR}/final_*/adapter_config.json" >/dev/null; then
  echo "No hay adapter_config.json en '${ADAPTER_DIR}' ni en '${ADAPTER_DIR}/final_*'." >&2
  echo "El adaptador de GRPO tiene que incluir adapter_config.json y adapter_model.safetensors." >&2
  exit 1
fi

echo "Evaluación GRPO · modelo ${MODEL_NAME} · base ${BASE_MODEL} · adapter ${ADAPTER_DIR} · salida ${OUT_DIR}"
"${PY}" -u -m evaluation.run_hf \
  --name "${MODEL_NAME}" \
  --base-model "${BASE_MODEL}" \
  --adapter "${ADAPTER_DIR}" \
  --split "${SPLIT}" \
  --k "${K}" \
  --out "${OUT_DIR}/${MODEL_NAME}.json" \
  --traces-dir "${OUT_DIR}" \
  --resume \
  "$@"
