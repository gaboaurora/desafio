#!/usr/bin/env bash
#SBATCH --job-name=grpo
#SBATCH --comment="Entrenamiento GRPO (SQL-R1) sobre Qwen2.5-Coder-1.5B-Instruct + LoRA"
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
#SBATCH --output=outputs/slurm-grpo-%j.out
#SBATCH --error=outputs/slurm-grpo-%j.err

# Entrenamiento GRPO (python -m train.train_grpo) en una H100 de Peteroa.
# Metodología: SQL-R1 (NeurIPS 2025), Sec. 2.3.2 / Eq. (1); ver el docstring de train/train_grpo.py
# para saber qué sección fija cada hiperparámetro.
#
# En Peteroa, desde la raíz del repo:
#   bash run_grpo.sh                                              # binaria, init SFT (defaults)
#   REWARD_VERSION=relajada INIT_FROM=sft  bash run_grpo.sh
#   REWARD_VERSION=estricta INIT_FROM=base bash run_grpo.sh
#   LEARNING_RATE=5e-5 REWARD_VERSION=binaria INIT_FROM=sft bash run_grpo.sh
#
# Variables (cada una tiene su flag equivalente en train.train_grpo; los flags van al final y ganan):
#   REWARD_VERSION  binaria | relajada | estricta        (default binaria)
#   INIT_FROM       base | sft                            (default sft)
#   LEARNING_RATE   ablación de learning rate. 5e-5 guarda en
#                   checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM>_lr5e-5
#                   El default del paper (3e-7) no cambia la carpeta.
#   SFT_ADAPTER     adaptador SFT para INIT_FROM=sft      (default checkpoints/sft_lora, toma el final_* más reciente)
#   BASE_MODEL      default Qwen/Qwen2.5-Coder-1.5B-Instruct
#   TIME_LIMIT      tiempo del job al enviarlo con sbatch (default 24:00:00), p. ej. TIME_LIMIT=48:00:00
#   RESUME=1        continúa desde el último checkpoint-* de la carpeta de esta corrida
#                   (checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM> o ..._lr<LEARNING_RATE>)
#   AUTO_RESUBMIT=1 si el job se corta por tiempo (SIGTERM), reenvía solo el job con RESUME=1
#   CUDA_MODULE     módulo de CUDA a cargar si el nodo lo necesita
#
# Humo (minutos, sin cambiar de script): bash run_grpo.sh --smoke
#   (pocas tareas, G chico, 1 paso; deja la salida en checkpoints/grpo_<rv>_<init>_smoke)
#
# Si el job se corta por el límite de tiempo, el SIGTERM (120 s antes) guarda un checkpoint y sale con
# código 3. Relanza con:   RESUME=1 REWARD_VERSION=... INIT_FROM=... bash run_grpo.sh
# (o con AUTO_RESUBMIT=1 desde el primer envío).

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  cd "$(dirname "$0")"
  mkdir -p outputs
  echo "No hay asignación SLURM. Enviando el job a la cola (1 GPU H100)..."
  exec sbatch --chdir="$(pwd)" --time="${TIME_LIMIT:-24:00:00}" "$0" "$@"
fi

cd "${SLURM_SUBMIT_DIR}"
if [[ ! -f train/train_grpo.py ]]; then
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
# Lo que se pasó por línea de comandos (p. ej. REWARD_VERSION=...) gana sobre el .env.
_cli_reward="${REWARD_VERSION-__unset__}"
_cli_init="${INIT_FROM-__unset__}"
_cli_lr="${LEARNING_RATE-__unset__}"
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
[[ "${_cli_reward}" != "__unset__" ]] && export REWARD_VERSION="${_cli_reward}"
[[ "${_cli_init}" != "__unset__" ]] && export INIT_FROM="${_cli_init}"
[[ "${_cli_lr}" != "__unset__" ]] && export LEARNING_RATE="${_cli_lr}"

if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

REWARD_VERSION="${REWARD_VERSION:-binaria}"
INIT_FROM="${INIT_FROM:-sft}"
SFT_ADAPTER="${SFT_ADAPTER:-checkpoints/sft_lora}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
RESUME="${RESUME:-0}"
export REWARD_VERSION INIT_FROM SFT_ADAPTER BASE_MODEL RESUME

case "${REWARD_VERSION}" in
  binaria|relajada|estricta) ;;
  *) echo "REWARD_VERSION='${REWARD_VERSION}' inválido (binaria|relajada|estricta)." >&2; exit 1 ;;
esac
case "${INIT_FROM}" in
  base|sft) ;;
  *) echo "INIT_FROM='${INIT_FROM}' inválido (base|sft)." >&2; exit 1 ;;
esac

RUN_NAME="grpo_${REWARD_VERSION}_${INIT_FROM}"
if [[ -n "${LEARNING_RATE:-}" ]]; then
  RUN_NAME="$("${PY}" -c "import os; from train.train_grpo import run_name; print(run_name(os.environ['REWARD_VERSION'], os.environ['INIT_FROM'], float(os.environ['LEARNING_RATE'])))")"
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID} · nodo $(hostname) · ${SLURM_NODELIST:-} · $(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} · ${RUN_NAME} · REWARD_VERSION=${REWARD_VERSION} · INIT_FROM=${INIT_FROM} · LEARNING_RATE=${LEARNING_RATE:-3e-7} · RESUME=${RESUME}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi no está en el nodo. Vuelve a enviar con CUDA_MODULE=<módulo cuda>." >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

_DEPS_CHECK="import torch, transformers, peft, accelerate, safetensors, dotenv, tqdm, datasets, trl"
if ! "${PY}" -c "${_DEPS_CHECK}" >/dev/null 2>&1; then
  echo "Faltan dependencias en ${PY}; instalando desde requirements.txt..."
  "${PY}" -m pip install -r requirements.txt
  if ! "${PY}" -c "${_DEPS_CHECK}"; then
    echo "Siguen faltando dependencias en ${PY} tras instalar requirements.txt." >&2
    exit 1
  fi
fi
"${PY}" -c "import torch, transformers, peft, trl; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__, '| cuda', torch.cuda.is_available())"

if [[ "${INIT_FROM}" == "sft" ]]; then
  if [[ ! -d "${SFT_ADAPTER}" ]]; then
    echo "No existe SFT_ADAPTER='${SFT_ADAPTER}'. Copia el adaptador SFT (con su subcarpeta final_*) al servidor." >&2
    exit 1
  fi
  if [[ ! -f "${SFT_ADAPTER}/adapter_config.json" ]] && ! compgen -G "${SFT_ADAPTER}/final_*/adapter_config.json" >/dev/null; then
    echo "No hay adapter_config.json en '${SFT_ADAPTER}' ni en '${SFT_ADAPTER}/final_*'." >&2
    exit 1
  fi
fi

TRAIN_ARGS=()
if [[ "${RESUME}" != "0" && "${RESUME}" != "false" && "${RESUME}" != "False" ]]; then
  TRAIN_ARGS+=(--resume)
fi
if [[ -n "${LEARNING_RATE:-}" ]]; then
  TRAIN_ARGS+=(--learning-rate "${LEARNING_RATE}")
fi

echo "Entrenamiento GRPO · ${RUN_NAME} · base ${BASE_MODEL} · lr ${LEARNING_RATE:-3e-7} · salida checkpoints/${RUN_NAME}"

# Python corre en segundo plano para poder reenviarle el SIGTERM que SLURM manda 120 s antes del
# límite de tiempo (--signal=B:TERM@120): train_grpo guarda un checkpoint y sale con código 3.
"${PY}" -u -m train.train_grpo \
  ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"} \
  "$@" &
TRAIN_PID=$!

_on_term() {
  echo "[run_grpo] SIGTERM recibido (límite de tiempo): pidiendo a train_grpo que guarde un checkpoint..." >&2
  kill -TERM "${TRAIN_PID}" 2>/dev/null || true
}
trap _on_term TERM INT

set +e
wait "${TRAIN_PID}"
STATUS=$?
# Si la señal llegó durante el primer wait, este segundo wait espera al guardado.
if kill -0 "${TRAIN_PID}" 2>/dev/null; then
  wait "${TRAIN_PID}"
  STATUS=$?
fi
set -e
trap - TERM INT

if [[ "${STATUS}" -eq 3 ]]; then
  _lr_env=""
  [[ -n "${LEARNING_RATE:-}" ]] && _lr_env="LEARNING_RATE=${LEARNING_RATE} "
  echo "[run_grpo] El entrenamiento se interrumpió (checkpoint guardado). Para continuar:" >&2
  echo "  RESUME=1 ${_lr_env}REWARD_VERSION=${REWARD_VERSION} INIT_FROM=${INIT_FROM} bash run_grpo.sh" >&2
  if [[ "${AUTO_RESUBMIT:-0}" == "1" ]]; then
    echo "[run_grpo] AUTO_RESUBMIT=1: reenviando el job con RESUME=1..." >&2
    sbatch --chdir="${SLURM_SUBMIT_DIR}" --time="${TIME_LIMIT:-24:00:00}" --export=ALL,RESUME=1 "${SLURM_SUBMIT_DIR}/run_grpo.sh" "$@" || true
  fi
fi
exit "${STATUS}"
