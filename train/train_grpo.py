"""
Entrenamiento GRPO multi-turno (LoRA) sobre el entorno SQL, para el servidor SLURM (Peteroa, 1 H100).

Se ejecuta desde la raíz del repo (no es un notebook):

    python -m train.train_grpo                                    # REWARD_VERSION=binaria INIT_FROM=sft
    REWARD_VERSION=relajada INIT_FROM=sft  python -m train.train_grpo
    python -m train.train_grpo --reward-version estricta --init-from base
    python -m train.train_grpo --resume                           # continúa desde el último checkpoint-*
    python -m train.train_grpo --dry-run                          # solo resuelve y muestra la configuración
    python -m train.train_grpo --smoke --init-from base           # 4 tareas, G=2, 1 paso (carpeta *_smoke)
    LEARNING_RATE=5e-5 python -m train.train_grpo               # ablación: carpeta ..._lr5e-5

En el servidor se lanza con `bash run_grpo.sh` (ver ese script). Las 6 corridas (3 recompensas x 2
puntos de partida) son la misma implementación, elegida por dos variables (o flags). Una tercera,
LEARNING_RATE, separa la ablación de learning rate: el valor del paper (3e-7) no cambia el nombre;
cualquier otro (p. ej. 5e-5) se guarda en checkpoints/grpo_<rv>_<init>_lr<valor> y se evalúa en
outputs/grpo_<rv>_<init>_lr<valor>_<split>.

    REWARD_VERSION  --reward-version  {binaria, relajada, estricta}
    INIT_FROM       --init-from       {base, sft}

Metodología (paper: Ma et al., "SQL-R1: Training Natural Language to SQL Reasoning Model By
Reinforcement Learning", NeurIPS 2025; copia en docs/papers/SQL-R1.pdf)
-------------------------------------------------------------------------------------------------
Algoritmo: GRPO, §2.3.2 y Eq. (1). Para cada tarea el modelo genera un grupo de G salidas con la
política antigua; la ventaja A_i de cada salida es relativa al grupo (se normaliza dentro del grupo,
sin crítico); el objetivo es el mínimo recortado de r_i*A_i menos beta*KL(pi_theta || pi_ref) con una
política de referencia congelada. Se usa `trl.GRPOTrainer` (TRL >= 1.14), que implementa ese
procedimiento; lo que TRL no trae (rollouts multi-turno contra SQLEnvironment) entra por `rollout_func`.

Qué fija el paper y qué no (cada fila dice de dónde sale el valor por defecto):

  G (tamaño de grupo)   = 8       §3.1 "Implementation Settings": "rollout of actor model as 8"
                                  (Eq. (1) define el grupo {o_1..o_G}; en §3.1 y §B.3 también 8 candidatos).
  beta (KL)             = 0.04    Eq. (1) incluye -beta*D_KL(pi_theta || pi_ref) con pi_ref congelada, pero el
                                  paper NO da un valor numérico. Se usa 0.04, el de DeepSeekMath (ref. [23] del
                                  paper, la fuente de GRPO que cita en §2.3.2): "The KL coefficient is 0.04".
                                  TRL trae beta=0.0 por defecto, que elimina la KL y la referencia y contradice
                                  la Eq. (1); por eso se fuerza beta > 0.
  learning rate         = 3e-7    §3.1: "For the RL training, we set the learning rate as 3e-7".
  temperatura           = 0.8     §3.1 (inferencia: "the temperature as 0.8") y §B.3 (temperatura 0.8 con 8
                                  candidatos). Es la única temperatura que reporta el paper; el paper no da una
                                  temperatura de rollout de entrenamiento aparte, así que se usa la misma.
                                  TRL trae 1.0.
  longitud máxima       = 2048    §3.1: "max response length as 2048". Se aplica al total de tokens generados
                                  por el modelo en el episodio (las observaciones <result> del harness no
                                  cuentan: no son respuesta del modelo). TRL trae 512.
  ventaja               = (r - media del grupo) / desviación del grupo   §2.3.2 ("group-relative advantage",
                                  Eq. (1)); en TRL `scale_rewards="group"`.
  pérdida               = "grpo"  Eq. (1): promedio sobre las G salidas del grupo. TRL trae `loss_type="dapo"`
                                  (otra normalización, de otro paper); se cambia a "grpo".
  KL                    = sin la corrección de sesgo de DeepSeek-V3.2 (`use_bias_correction_kl=False`), que
                                  TRL activa por defecto y no está en Eq. (1).
  epsilon (clip)        = 0.2     Eq. (1) lo define pero no da valor: default de TRL.
  mu (pasadas por lote) = 1       No lo fija el paper; DeepSeekMath hace "a single update following each
                                  exploration stage". Con mu=1, pi_old = pi_theta y el recorte no actúa.
  recompensa            = de resultado (outcome), del repo (`harness/reward.py`): reemplaza la suma de
                                  formato + ejecución + resultado + longitud de §2.3.3 / Eq. (2)-(5) por la
                                  recompensa de resultado del curso (equivalente al "Result Reward", Eq. (4)).
  arranque              = §2.1 y §3.3: RL directo sobre el base (INIT_FROM=base) o RL tras un arranque en
                                  frío con SFT (INIT_FROM=sft).

Lo que el paper no fija se alinea con DPO (train/colab/DPO_GenAI.ipynb): LoRA r=16, alpha=32,
dropout 0.05, todos los proyectores; scheduler coseno, warmup 15 pasos, weight decay 0.01,
max_grad_norm 1.0, bf16, semilla 42. Atención: el lr 3e-7 del paper es de ajuste completo de 7B-14B;
con LoRA mueve muy poco los pesos (el metadata guarda `lora_relative_change` para verlo). Se puede
subir con --learning-rate (referencia DPO: 5e-6).

Las tres recompensas (`REWARD_FUNCTIONS`)
-----------------------------------------
Siempre se calculan y se registran las tres por muestra (`rewards/reward_<nombre>/mean` en el log y
`rollouts.jsonl` por muestra); `reward_weights` decide cuál entra a la ventaja. No se suman ni promedian.

    REWARD_VERSION   métrica de la corrida (log, run_metadata, elección de checkpoint)   escalar de la ventaja
    binaria          reward (binaria)                                                    reward (binaria)
    relajada         reward_relajada                                                     reward_relajada
    estricta         reward_estricta                                                     reward_estricta

Cada versión optimiza su propia recompensa: el mismo escalar entra a la ventaja (Eq. 1) y elige el
checkpoint. Las otras dos se calculan y quedan en el log, con peso 0.

Puntos de partida (`INIT_FROM`)
-------------------------------
    base : Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA nuevo (mismo LoraConfig de SFT/DPO). Referencia KL = el
           modelo base (TRL desactiva el adaptador para calcular pi_ref).
    sft  : el mismo base + el adaptador de SFT (SFT_ADAPTER, por defecto checkpoints/sft_lora; se toma el
           `final_*` más reciente igual que evaluation/run_hf.py) y se sigue entrenando ese adaptador.
           Referencia KL = copia congelada del adaptador SFT inicial (adaptador "ref" de PEFT); no se fusiona
           nada en los pesos base.

Episodio (rollout)
------------------
Cada muestra del grupo es un episodio completo de `SQLEnvironment` sobre la misma tarea: el modelo escribe
<sql>, el harness ejecuta contra db/hospital.sqlite y devuelve <result>, y el modelo cierra con <answer>.
La secuencia de entrenamiento concatena los tokens de los turnos del modelo y los de las observaciones
(más los tokens de plantilla de chat entre turnos); la pérdida y la KL solo cuentan los tokens que generó
el modelo (`env_mask`). La recompensa recibe el mismo texto que evaluation/run_baseline.py `episode_completion`.
La generación corta en </sql> como `evaluation/run_hf.py`.

Datos: solo `dataset/train.jsonl` entrena; `dataset/eval.jsonl` valida (submuestra estratificada) y elige
el checkpoint por la métrica de la corrida; `dataset/test.jsonl` no se carga.

Salida: checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM>/
    checkpoint-<paso>/   checkpoints periódicos (para --resume) y para elegir el mejor
    final_<timestamp>/   adapter_config.json, adapter_model.safetensors, tokenizer, log_history.json,
                         run_metadata.json   (lo que lee evaluation/run_hf.py resolve_adapter)
    rollouts.jsonl       una línea por muestra: recompensas binaria/relajada/estricta, turnos, tokens, texto
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # permite `python train/train_grpo.py` además de `python -m train.train_grpo`
    sys.path.insert(0, str(ROOT))

from evaluation.run_baseline import (  # noqa: E402
    _close_sql_tag,
    _resolve,
    episode_completion,
    load_tasks,
    subsample,
)
from evaluation.run_hf import resolve_adapter  # noqa: E402
from harness.environment import Episode, SQLEnvironment, Task  # noqa: E402
from harness.prompt_builder import extract_task_id  # noqa: E402
from harness.reward import REWARD_FUNCTIONS, get_task, load_task_registry  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Constantes: paper, hiperparámetros, LoRA
# --------------------------------------------------------------------------------------------------

PAPER_CITATION = (
    "Peixian Ma, Xialie Zhuang, Chengjin Xu, Xuhui Jiang, Ran Chen, Jian Guo. "
    "SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning. "
    "NeurIPS 2025 (docs/papers/SQL-R1.pdf)."
)

# Valor, fuente en el paper y comentario. Se vuelca tal cual a run_metadata.json.
PAPER_HPARAMS: Dict[str, Dict[str, Any]] = {
    "num_generations": {
        "value": 8,
        "source": "SQL-R1 §3.1 Implementation Settings ('rollout of actor model as 8'); grupo {o_1..o_G} en Eq. (1)",
    },
    "beta": {
        "value": 0.04,
        "source": "SQL-R1 Eq. (1) (termino -beta*KL(pi_theta||pi_ref)) sin valor numérico; 0.04 tomado de "
                  "DeepSeekMath (ref. [23] del paper). El default de TRL (0.0) quitaría la KL.",
    },
    "learning_rate": {"value": 3e-7, "source": "SQL-R1 §3.1 ('we set the learning rate as 3e-7')"},
    "temperature": {
        "value": 0.8,
        "source": "SQL-R1 §3.1 y §B.3 (temperatura 0.8; único valor que reporta el paper, definido para inferencia)",
    },
    "max_completion_length": {"value": 2048, "source": "SQL-R1 §3.1 ('max response length as 2048')"},
    "advantage": {
        "value": "group-relative: (r - mean_group) / std_group",
        "source": "SQL-R1 §2.3.2 / Eq. (1); TRL scale_rewards='group'",
    },
    "loss_type": {"value": "grpo", "source": "SQL-R1 Eq. (1) (promedio sobre las G salidas); TRL default 'dapo' descartado"},
    "epsilon": {"value": 0.2, "source": "SQL-R1 Eq. (1) define epsilon sin valor; default de TRL"},
    "num_iterations": {"value": 1, "source": "no fijado por el paper; una actualización por lote como DeepSeekMath"},
    "top_p": {"value": 1.0, "source": "no fijado por el paper; muestreo puro de la política (default de TRL)"},
}

DPO_ALIGNED: Dict[str, Any] = {
    "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05},
    "lr_scheduler_type": "cosine",
    "warmup_steps": 15,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 42,
    "reference_lr_dpo": 5e-6,
    "source": "train/colab/DPO_GenAI.ipynb (el paper no fija estos valores)",
}

BASE_MODEL_DEFAULT = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SFT_ADAPTER_DEFAULT = "checkpoints/sft_lora"
INIT_CHOICES = ("base", "sft")
REWARD_VERSIONS = tuple(REWARD_FUNCTIONS)  # ("binaria", "relajada", "estricta")
MIN_TRL = "1.14.0"
EXIT_INTERRUPTED = 3  # el job se cortó (SIGTERM de SLURM) y dejó un checkpoint: relanzar con RESUME=1

DEFAULTS: Dict[str, Any] = {
    "num_generations": PAPER_HPARAMS["num_generations"]["value"],
    "max_completion_length": PAPER_HPARAMS["max_completion_length"]["value"],
    "prompts_per_step": 4,       # tareas distintas por paso del optimizador (el paper no lo fija)
    "micro_batch_size": 8,       # secuencias por pasada hacia adelante/atrás
    "max_steps": -1,             # -1: lo fijan las épocas
    "max_train_tasks": None,
    "eval_tasks": 48,            # submuestra estratificada de dataset/eval.jsonl (0 = sin validación)
    "eval_generations": 4,
    "save_steps": 50,
    "eval_steps": None,          # None: igual que save_steps
}
SMOKE_DEFAULTS: Dict[str, Any] = {
    "num_generations": 2,
    "max_completion_length": 512,
    "prompts_per_step": 1,
    "micro_batch_size": 2,
    "max_steps": 1,
    "max_train_tasks": 4,
    "eval_tasks": 2,
    "eval_generations": 2,
    "save_steps": 1,
    "eval_steps": 1,
}


# --------------------------------------------------------------------------------------------------
# Plan de recompensas (qué métrica y qué escalar de ventaja según REWARD_VERSION)
# --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RewardPlan:
    version: str
    advantage: str                  # clave de REWARD_FUNCTIONS cuyo valor es el escalar de la ventaja
    metric: str                     # clave de REWARD_FUNCTIONS que es la métrica de la corrida
    weights: Dict[str, float]       # reward_weights por función (1.0 solo la que entra a la ventaja)
    advantage_fn: Callable[[str, str], float]
    metric_fn: Callable[[str, str], float]

    @property
    def advantage_func_name(self) -> str:
        return f"reward_{self.advantage}"

    @property
    def metric_func_name(self) -> str:
        return f"reward_{self.metric}"

    @property
    def metric_log_key(self) -> str:
        return f"rewards/{self.metric_func_name}/mean"

    @property
    def eval_metric_log_key(self) -> str:
        return f"eval_rewards/{self.metric_func_name}/mean"


# versión -> (escalar de la ventaja, métrica de la corrida)
_VERSION_SPEC: Dict[str, Tuple[str, str]] = {
    "binaria": ("binaria", "binaria"),
    "relajada": ("relajada", "relajada"),
    "estricta": ("estricta", "estricta"),
}


def resolve_reward_plan(version: str, functions: Optional[Dict[str, Callable]] = None) -> RewardPlan:
    """Lee las funciones de `REWARD_FUNCTIONS` (no las reimplementa) para la versión pedida."""
    functions = REWARD_FUNCTIONS if functions is None else functions
    if version not in _VERSION_SPEC:
        raise ValueError(f"REWARD_VERSION debe ser una de {sorted(_VERSION_SPEC)}; recibido {version!r}")
    advantage, metric = _VERSION_SPEC[version]
    weights = {name: (1.0 if name == advantage else 0.0) for name in functions}
    return RewardPlan(
        version=version,
        advantage=advantage,
        metric=metric,
        weights=weights,
        advantage_fn=functions[advantage],
        metric_fn=functions[metric],
    )


def format_lr(learning_rate: float) -> str:
    """Notación compacta para carpetas: 5e-5, 3e-7 (sin ceros a la izquierda en el exponente)."""
    mantissa, exponent = f"{learning_rate:.0e}".split("e")
    return f"{int(mantissa)}e{int(exponent)}"


def lr_suffix(learning_rate: Optional[float]) -> str:
    """Sufijo de carpeta. Vacío para el learning rate del paper, para no mover las corridas ya hechas."""
    if learning_rate is None:
        return ""
    paper = float(PAPER_HPARAMS["learning_rate"]["value"])
    if math.isclose(learning_rate, paper, rel_tol=0.0, abs_tol=paper * 1e-6):
        return ""
    return "_lr" + format_lr(learning_rate)


def run_name(reward_version: str, init_from: str, learning_rate: Optional[float] = None) -> str:
    return f"grpo_{reward_version}_{init_from}{lr_suffix(learning_rate)}"


def resolve_init(init_from: str, sft_adapter: str) -> Tuple[str, Optional[Path]]:
    """('base', None) o ('sft', <final_* más reciente de sft_adapter>)."""
    if init_from not in INIT_CHOICES:
        raise ValueError(f"INIT_FROM debe ser uno de {list(INIT_CHOICES)}; recibido {init_from!r}")
    if init_from == "base":
        return "base", None
    return "sft", resolve_adapter(sft_adapter)


# --------------------------------------------------------------------------------------------------
# Configuración de la corrida
# --------------------------------------------------------------------------------------------------

@dataclass
class RunConfig:
    reward_version: str
    init_from: str
    sft_adapter: str
    sft_adapter_resolved: Optional[str]
    base_model: str
    output_dir: str
    smoke: bool
    num_generations: int
    beta: float
    learning_rate: float
    temperature: float
    top_p: float
    max_completion_length: int
    epsilon: float
    max_turn_tokens: Optional[int]
    max_tool_turns: Optional[int]
    prompts_per_step: int
    micro_batch_size: int
    epochs: float
    max_steps: int
    max_train_tasks: Optional[int]
    eval_tasks: int
    eval_generations: int
    save_strategy: str
    save_steps: int
    eval_steps: int
    save_total_limit: int
    lr_scheduler_type: str
    warmup_steps: int
    weight_decay: float
    max_grad_norm: float
    seed: int
    gradient_checkpointing: bool
    resume: bool

    @property
    def name(self) -> str:
        return run_name(self.reward_version, self.init_from, self.learning_rate)

    @property
    def gradient_accumulation_steps(self) -> int:
        total = self.prompts_per_step * self.num_generations
        if total % self.micro_batch_size != 0:
            raise ValueError(
                f"prompts_per_step*num_generations ({total}) debe ser múltiplo de micro_batch_size "
                f"({self.micro_batch_size})"
            )
        return total // self.micro_batch_size

    def validate(self) -> None:
        if self.num_generations < 2:
            raise ValueError("GRPO necesita al menos 2 muestras por tarea (G >= 2) para normalizar la ventaja")
        if self.beta <= 0:
            raise ValueError("beta debe ser > 0: la penalización KL contra la referencia congelada es parte de Eq. (1)")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size debe ser un entero >= 1")
        _ = self.gradient_accumulation_steps  # valida la divisibilidad
        if self.eval_tasks and (self.eval_generations < 2):
            raise ValueError("eval_generations debe ser >= 2")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _default_learning_rate() -> float:
    raw = _env("LEARNING_RATE")
    if raw is None:
        return float(PAPER_HPARAMS["learning_rate"]["value"])
    return float(raw)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m train.train_grpo",
        description="GRPO multi-turno con LoRA sobre SQLEnvironment (metodología SQL-R1, NeurIPS 2025)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g = p.add_argument_group("las 6 corridas (también por variable de entorno)")
    g.add_argument("--reward-version", default=_env("REWARD_VERSION", "binaria"), choices=REWARD_VERSIONS,
                   help="env REWARD_VERSION (default binaria)")
    g.add_argument("--init-from", default=_env("INIT_FROM", "sft"), choices=INIT_CHOICES,
                   help="env INIT_FROM (default sft)")
    g.add_argument("--sft-adapter", default=_env("SFT_ADAPTER", SFT_ADAPTER_DEFAULT),
                   help="env SFT_ADAPTER; carpeta del adaptador SFT o su padre (toma el final_* más reciente)")
    g.add_argument("--base-model", default=_env("BASE_MODEL", BASE_MODEL_DEFAULT))
    g.add_argument("--output-dir", default=None,
                   help="default checkpoints/grpo_<REWARD_VERSION>_<INIT_FROM>[_lr<LR>] (con --smoke, sufijo _smoke)")
    g.add_argument("--resume", action="store_true", default=_env("RESUME", "0") not in ("0", "false", "False"),
                   help="reanuda desde el último checkpoint-* de --output-dir (env RESUME=1)")
    g.add_argument("--dry-run", action="store_true", help="resuelve y muestra la configuración; no carga el modelo")
    g.add_argument("--smoke", action="store_true",
                   help="prueba rápida: pocas tareas, G chico, un paso; escribe en <output>_smoke")

    h = p.add_argument_group("hiperparámetros del paper (ver docstring del módulo)")
    h.add_argument("--num-generations", type=int, default=None, help=f"G (default {DEFAULTS['num_generations']}, §3.1)")
    h.add_argument("--beta", type=float, default=PAPER_HPARAMS["beta"]["value"], help="coeficiente KL (Eq. 1)")
    h.add_argument("--learning-rate", "--lr", type=float, default=_default_learning_rate(),
                   help="learning rate (3e-7, §3.1, o env LEARNING_RATE). Otro valor usa carpeta _lr<valor>")
    h.add_argument("--temperature", type=float, default=PAPER_HPARAMS["temperature"]["value"], help="(0.8, §3.1/§B.3)")
    h.add_argument("--top-p", type=float, default=PAPER_HPARAMS["top_p"]["value"])
    h.add_argument("--max-completion-length", type=int, default=None,
                   help=f"tokens generados por el modelo por episodio (default {DEFAULTS['max_completion_length']}, §3.1)")
    h.add_argument("--epsilon", type=float, default=PAPER_HPARAMS["epsilon"]["value"], help="clip de Eq. (1)")

    e = p.add_argument_group("episodios y tamaños")
    e.add_argument("--max-turn-tokens", type=int, default=None,
                   help="tope de tokens por turno del modelo (default: lo que quede del presupuesto del episodio)")
    e.add_argument("--max-tool-turns", type=int, default=None, help="MAX_TOOL_TURNS del entorno (default: env o 2)")
    e.add_argument("--prompts-per-step", type=int, default=None, help=f"tareas por paso (default {DEFAULTS['prompts_per_step']})")
    e.add_argument("--micro-batch-size", type=int, default=None, help=f"default {DEFAULTS['micro_batch_size']}")
    e.add_argument("--epochs", type=float, default=1.0)
    e.add_argument("--max-steps", type=int, default=None, help="si > 0 manda sobre --epochs")
    e.add_argument("--max-train-tasks", type=int, default=None, help="usa solo las primeras N tareas de train.jsonl")
    e.add_argument("--eval-tasks", type=int, default=None, help="tareas de eval.jsonl para validar (0 = sin validación)")
    e.add_argument("--eval-generations", type=int, default=None)

    c = p.add_argument_group("checkpoints")
    c.add_argument("--save-strategy", choices=("steps", "epoch"), default="steps")
    c.add_argument("--save-steps", type=int, default=None, help=f"default {DEFAULTS['save_steps']}")
    c.add_argument("--eval-steps", type=int, default=None, help="default = --save-steps")
    c.add_argument("--save-total-limit", type=int, default=3)

    o = p.add_argument_group("optimización (alineada con DPO donde el paper no fija valor)")
    o.add_argument("--lr-scheduler-type", default=DPO_ALIGNED["lr_scheduler_type"])
    o.add_argument("--warmup-steps", type=int, default=DPO_ALIGNED["warmup_steps"])
    o.add_argument("--weight-decay", type=float, default=DPO_ALIGNED["weight_decay"])
    o.add_argument("--max-grad-norm", type=float, default=DPO_ALIGNED["max_grad_norm"])
    o.add_argument("--seed", type=int, default=DPO_ALIGNED["seed"])
    o.add_argument("--no-gradient-checkpointing", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> RunConfig:
    preset = SMOKE_DEFAULTS if args.smoke else DEFAULTS

    def pick(name: str) -> Any:
        value = getattr(args, name)
        return value if value is not None else preset[name]

    resolved_mode, adapter_path = resolve_init(args.init_from, args.sft_adapter)
    default_dir = (
        f"checkpoints/{run_name(args.reward_version, args.init_from, args.learning_rate)}"
        + ("_smoke" if args.smoke else "")
    )
    save_steps = pick("save_steps")
    eval_steps = args.eval_steps if args.eval_steps is not None else (
        preset["eval_steps"] if preset["eval_steps"] is not None else save_steps
    )
    cfg = RunConfig(
        reward_version=args.reward_version,
        init_from=resolved_mode,
        sft_adapter=args.sft_adapter,
        sft_adapter_resolved=str(adapter_path) if adapter_path else None,
        base_model=args.base_model,
        output_dir=str(_resolve(args.output_dir or default_dir)),
        smoke=bool(args.smoke),
        num_generations=pick("num_generations"),
        beta=args.beta,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_length=pick("max_completion_length"),
        epsilon=args.epsilon,
        max_turn_tokens=args.max_turn_tokens,
        max_tool_turns=args.max_tool_turns,
        prompts_per_step=pick("prompts_per_step"),
        micro_batch_size=pick("micro_batch_size"),
        epochs=args.epochs,
        max_steps=pick("max_steps"),
        max_train_tasks=pick("max_train_tasks"),
        eval_tasks=pick("eval_tasks"),
        eval_generations=pick("eval_generations"),
        save_strategy=args.save_strategy,
        save_steps=save_steps,
        eval_steps=eval_steps,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        resume=bool(args.resume),
    )
    cfg.validate()
    return cfg


def describe(cfg: RunConfig, plan: RewardPlan) -> str:
    """Resumen legible: qué función de REWARD_FUNCTIONS usa cada rol y qué adaptador se resolvió."""
    lines = [
        f"corrida            : {cfg.name}{' (smoke)' if cfg.smoke else ''}",
        f"REWARD_VERSION     : {cfg.reward_version}",
        f"  métrica corrida  : reward_{plan.metric}  -> REWARD_FUNCTIONS[{plan.metric!r}] = "
        f"{getattr(plan.metric_fn, '__module__', '?')}.{getattr(plan.metric_fn, '__name__', '?')}",
        f"  escalar ventaja  : reward_{plan.advantage}  -> REWARD_FUNCTIONS[{plan.advantage!r}] = "
        f"{getattr(plan.advantage_fn, '__module__', '?')}.{getattr(plan.advantage_fn, '__name__', '?')}",
        f"  pesos (ventaja)  : {plan.weights}   (todas se calculan y se registran)",
        f"INIT_FROM          : {cfg.init_from}",
    ]
    if cfg.init_from == "sft":
        lines += [
            f"  SFT_ADAPTER      : {cfg.sft_adapter}",
            f"  adaptador usado  : {cfg.sft_adapter_resolved}",
            "  referencia KL    : copia congelada del adaptador SFT inicial",
        ]
    else:
        lines += [f"  base             : {cfg.base_model} + LoRA nuevo", "  referencia KL    : modelo base (adaptador desactivado)"]
    lines += [
        f"G={cfg.num_generations}  beta={cfg.beta}  lr={cfg.learning_rate}  T={cfg.temperature}  "
        f"max_len={cfg.max_completion_length}",
        f"salida             : {cfg.output_dir}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------------------------------

def _shared_schema_description() -> str:
    from generator.schema_generator import build_schema, to_prompt_description

    return to_prompt_description(build_schema())


def task_to_row(task: Task, schema_description: str, max_tool_turns: Optional[int] = None) -> Dict[str, Any]:
    """Fila de dataset para TRL: `prompt` = [system, user] tal como lo arma `SQLEnvironment.reset`."""
    env = SQLEnvironment(max_tool_turns=max_tool_turns, schema_description=schema_description)
    env.reset(task)
    return {"prompt": [dict(m) for m in env.messages], "task_id": task.id}


def load_training_tasks(cfg: RunConfig) -> Tuple[List[Task], List[Task]]:
    """(train, eval). Solo train.jsonl entrena y eval.jsonl valida; test.jsonl no se carga."""
    load_task_registry(str(ROOT / "dataset" / "train.jsonl"), str(ROOT / "dataset" / "eval.jsonl"))
    train = load_tasks("train")
    if cfg.max_train_tasks:
        train = train[: cfg.max_train_tasks]
    eval_tasks: List[Task] = []
    if cfg.eval_tasks:
        per_level = max(1, cfg.eval_tasks // 4)
        eval_tasks = subsample(load_tasks("eval"), per_level, cfg.eval_tasks, cfg.seed)
    overlap = {t.id for t in train} & {t.id for t in eval_tasks}
    if overlap:
        raise ValueError(f"{len(overlap)} tareas están en train y en eval: {sorted(overlap)[:5]}")
    return train, eval_tasks


# --------------------------------------------------------------------------------------------------
# Rollouts multi-turno (sin torch: probables con un tokenizador y un generador falsos)
# --------------------------------------------------------------------------------------------------

@dataclass
class GenResult:
    ids: List[int]
    reason: str  # "eos" | "stop" (cerró </sql>) | "length"


@dataclass
class EpisodeState:
    task: Task
    env: SQLEnvironment
    prompt: str                       # prompt en texto plano (lo que recibe reward(prompt, completion))
    prompt_ids: List[int]
    ctx_text: str                     # contexto renderizado con plantilla de chat hasta el próximo turno
    comp_ids: List[int] = field(default_factory=list)
    env_mask: List[int] = field(default_factory=list)  # 1 = token generado por el modelo, 0 = entorno/plantilla
    gen_tokens: int = 0
    turns: int = 0
    done: bool = False
    truncated: bool = False


def start_episode(task: Task, tokenizer: Any, schema_description: str, max_tool_turns: Optional[int]) -> EpisodeState:
    env = SQLEnvironment(max_tool_turns=max_tool_turns, schema_description=schema_description)
    prompt = env.reset(task)
    ctx_text = tokenizer.apply_chat_template(env.messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = list(tokenizer(ctx_text, add_special_tokens=False)["input_ids"])
    return EpisodeState(task=task, env=env, prompt=prompt, prompt_ids=prompt_ids, ctx_text=ctx_text)


def run_episodes(
    states: Sequence[EpisodeState],
    tokenizer: Any,
    generate_batch: Callable[[List[List[int]], List[int]], List[GenResult]],
    max_completion_length: int,
    max_turn_tokens: Optional[int] = None,
) -> None:
    """Avanza todos los episodios por rondas: cada ronda genera un turno para los episodios activos.

    `generate_batch(contextos, topes)` devuelve un `GenResult` por contexto. Tras cada turno del
    modelo se llama a `env.step`; si el episodio sigue, se agregan (con máscara 0) los tokens de
    plantilla de chat y de la observación <result> hasta el siguiente turno del asistente.
    """
    if not states:
        return
    max_rounds = max(s.env.max_tool_turns * 2 + 4 for s in states)
    for _ in range(max_rounds):
        active = [s for s in states if not s.done]
        if not active:
            break
        contexts = [s.prompt_ids + s.comp_ids for s in active]
        caps = []
        for s in active:
            cap = max_completion_length - s.gen_tokens
            if max_turn_tokens:
                cap = min(cap, max_turn_tokens)
            caps.append(max(1, cap))
        results = generate_batch(contexts, caps)
        if len(results) != len(active):
            raise RuntimeError("generate_batch devolvió un número distinto de resultados que de contextos")
        for s, res, cap in zip(active, results, caps):
            ids = list(res.ids[:cap])
            reason = "length" if len(res.ids) > cap else res.reason
            if not ids:
                raise RuntimeError("el generador devolvió un turno vacío")
            s.turns += 1
            s.gen_tokens += len(ids)
            s.truncated = s.truncated or reason == "length"
            text = _close_sql_tag(tokenizer.decode(ids, skip_special_tokens=True))
            _, done = s.env.step(text)
            s.comp_ids += ids
            s.env_mask += [1] * len(ids)
            if done or s.gen_tokens >= max_completion_length:
                s.done = True
                continue
            after_text = tokenizer.apply_chat_template(s.env.messages, tokenize=False, add_generation_prompt=True)
            head = s.ctx_text + text
            if not after_text.startswith(head):
                raise RuntimeError(
                    "La plantilla de chat no es estable por prefijo: no se puede reconstruir la secuencia "
                    "multi-turno a partir de los tokens generados."
                )
            suffix = after_text[len(head):]
            last = tokenizer.decode(ids[-1:], skip_special_tokens=False)
            if reason == "eos" and last and suffix.startswith(last):
                suffix = suffix[len(last):]  # el modelo ya generó el <|im_end|> de cierre de turno
            suffix_ids = list(tokenizer(suffix, add_special_tokens=False)["input_ids"])
            s.comp_ids += suffix_ids
            s.env_mask += [0] * len(suffix_ids)
            s.ctx_text = after_text
    for s in states:  # rondas agotadas: se cierra el episodio como truncado
        if not s.done:
            s.done = True
            s.truncated = True
        while s.env_mask and s.env_mask[-1] == 0:  # la secuencia debe terminar en un token del modelo
            s.comp_ids.pop()
            s.env_mask.pop()


def episode_record(s: EpisodeState) -> Episode:
    """`Episode` con los mismos campos que usa evaluation/run_baseline.py (completion = turnos + observaciones)."""
    ep = Episode(
        task_id=s.task.id,
        prompt=s.prompt,
        turns=[dict(m) for m in s.env.messages],
        final_answer=s.env.last_final_answer,
    )
    ep.completion = episode_completion(ep)
    return ep


def rollout_fields(states: Sequence[EpisodeState], mode: str, num_generations: int) -> Dict[str, Any]:
    """Salida de `rollout_func` para TRL: ids, máscara de entorno y campos extra que reciben las recompensas."""
    episodes = [episode_record(s) for s in states]
    return {
        "prompt_ids": [s.prompt_ids for s in states],
        "completion_ids": [s.comp_ids for s in states],
        "logprobs": None,  # solo hacen falta con vLLM; sin vLLM TRL recalcula los logprobs
        "env_mask": [s.env_mask for s in states],
        "ep_prompt": [e.prompt for e in episodes],
        "ep_completion": [e.completion for e in episodes],
        "ep_final_answer": [e.final_answer for e in episodes],
        "ep_mode": [mode] * len(states),
        "ep_sample": [i % num_generations for i in range(len(states))],
        "ep_turns": [s.turns for s in states],
        "ep_gen_tokens": [s.gen_tokens for s in states],
        "ep_truncated": [s.truncated for s in states],
    }


def check_groups(task_ids: Sequence[str], num_generations: int) -> None:
    """TRL entrega cada prompt repetido G veces seguidas; si no, la ventaja se calcularía mal."""
    if len(task_ids) % num_generations != 0:
        raise ValueError(f"{len(task_ids)} prompts no son múltiplo de G={num_generations}")
    for start in range(0, len(task_ids), num_generations):
        group = set(task_ids[start:start + num_generations])
        if len(group) != 1:
            raise ValueError(
                "rollout_func esperaba cada prompt repetido G veces consecutivas (formato de RepeatSampler de "
                f"TRL >= {MIN_TRL}); grupo {start // num_generations} mezcla {sorted(group)}"
            )


class SQLRollout:
    """`rollout_func` de GRPOTrainer: G episodios de SQLEnvironment por tarea, generados con transformers."""

    def __init__(self, tokenizer: Any, cfg: RunConfig, schema_description: str) -> None:
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.schema_description = schema_description
        self._gt_ids: Optional[set] = None
        self.trainer: Any = None

    # -- llamada desde TRL -------------------------------------------------------------------------
    def __call__(self, prompts: List[Any], trainer: Any) -> Dict[str, Any]:
        self.trainer = trainer
        mode = "train" if trainer.model.training else "eval"
        group = trainer.num_generations if mode == "train" else trainer.num_generations_eval
        task_ids = []
        for p in prompts:
            content = p[-1]["content"] if isinstance(p, list) else str(p)
            tid = extract_task_id(content if isinstance(content, str) else json.dumps(content))
            if tid is None:
                raise ValueError("un prompt no contiene [TASK_ID: ...]")
            task_ids.append(tid)
        check_groups(task_ids, group)
        states = []
        for tid in task_ids:
            task = get_task(tid)
            if task is None:
                raise KeyError(f"tarea {tid} no está en el registro (train/eval)")
            states.append(start_episode(task, self.tokenizer, self.schema_description, self.cfg.max_tool_turns))
        run_episodes(states, self.tokenizer, self._generate_batch, self.cfg.max_completion_length, self.cfg.max_turn_tokens)
        return rollout_fields(states, mode, group)

    # -- generación con transformers -----------------------------------------------------------------
    def _sql_close_token_ids(self) -> set:
        if self._gt_ids is None:
            self._gt_ids = {tid for tok, tid in self.tokenizer.get_vocab().items() if ">" in tok}
        return self._gt_ids

    def _generate_batch(self, contexts: List[List[int]], caps: List[int]) -> List[GenResult]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        try:
            from trl.models.utils import unwrap_model_for_generation
        except ImportError:  # pragma: no cover - según versión de TRL
            from trl.models import unwrap_model_for_generation

        trainer, tok = self.trainer, self.tokenizer
        device = trainer.accelerator.device
        bsz, max_ctx = len(contexts), max(len(c) for c in contexts)
        pad_id = tok.pad_token_id
        input_ids = torch.full((bsz, max_ctx), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_ctx), dtype=torch.long)
        for i, c in enumerate(contexts):
            input_ids[i, max_ctx - len(c):] = torch.tensor(c, dtype=torch.long)
            attention_mask[i, max_ctx - len(c):] = 1

        eos_ids = {int(i) for i in (trainer.eos_token_ids if isinstance(trainer.eos_token_ids, (list, tuple, set))
                                    else [trainer.eos_token_ids])}
        gt_ids = self._sql_close_token_ids()
        stop_len: List[Optional[int]] = [None] * bsz

        class _StopAfterSqlClose(StoppingCriteria):
            """Corta cada secuencia al cerrar </sql> (como evaluation/run_hf.py) y anota en qué token."""

            def __call__(self, ids: Any, scores: Any, **kwargs: Any) -> Any:
                cur = int(ids.shape[1]) - max_ctx
                last = ids[:, -1].tolist()
                done = []
                for i in range(bsz):
                    hit = False
                    if stop_len[i] is None and last[i] in gt_ids and last[i] not in eos_ids:
                        tail = tok.decode(ids[i, max(max_ctx, ids.shape[1] - 6):], skip_special_tokens=True)
                        if "</sql>" in tail.lower():
                            stop_len[i] = cur
                            hit = True
                    done.append(hit)
                return torch.tensor(done, dtype=torch.bool, device=ids.device)

        gen_cfg = copy.deepcopy(trainer.generation_config)
        gen_cfg.max_new_tokens = int(max(caps))
        with (
            unwrap_model_for_generation(
                trainer.model_wrapped,
                trainer.accelerator,
                gather_deepspeed3_params=trainer.args.ds3_gather_for_generation,
                generation_kwargs=trainer.generation_kwargs,
            ) as model,
            torch.no_grad(),
        ):
            out = model.generate(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                generation_config=gen_cfg,
                stopping_criteria=StoppingCriteriaList([_StopAfterSqlClose()]),
            )
        out = out[:, max_ctx:].cpu().tolist()
        results: List[GenResult] = []
        for i, gen in enumerate(out):
            if stop_len[i] is not None:
                results.append(GenResult(gen[: stop_len[i]], "stop"))
                continue
            cut = next((j for j, t in enumerate(gen) if t in eos_ids), None)
            if cut is not None:
                results.append(GenResult(gen[: cut + 1], "eos"))
            else:
                results.append(GenResult(gen, "length"))
        return results


# --------------------------------------------------------------------------------------------------
# Recompensas hacia TRL (siempre las 3; los pesos eligen la de la ventaja)
# --------------------------------------------------------------------------------------------------

class RewardBook:
    """Calcula binaria/relajada/estricta una vez por lote y las expone como 3 funciones de TRL.

    Las funciones salen de `REWARD_FUNCTIONS`; aquí solo se cachean y se registran por muestra en
    `rollouts.jsonl`. Cada una se llama `reward_<nombre>`, y TRL las loguea como `rewards/reward_<nombre>/mean`.
    """

    def __init__(self, plan: RewardPlan, log_path: Optional[Path], functions: Optional[Dict[str, Callable]] = None):
        self.plan = plan
        self.log_path = log_path
        self.functions = REWARD_FUNCTIONS if functions is None else functions
        self._cache_ref: Any = None
        self._cache: Dict[str, List[float]] = {}

    def scores(self, kwargs: Dict[str, Any]) -> Dict[str, List[float]]:
        episode_completions = kwargs["ep_completion"]
        if self._cache_ref is episode_completions:
            return self._cache
        prompts = kwargs["ep_prompt"]
        scores = {
            name: [float(fn(p, c)) for p, c in zip(prompts, episode_completions)]
            for name, fn in self.functions.items()
        }
        self._cache_ref, self._cache = episode_completions, scores
        self._log_samples(kwargs, scores)
        return scores

    def _log_samples(self, kwargs: Dict[str, Any], scores: Dict[str, List[float]]) -> None:
        if self.log_path is None:
            return
        state = kwargs.get("trainer_state")
        step = getattr(state, "global_step", None)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            for i, completion in enumerate(kwargs["ep_completion"]):
                mode = kwargs["ep_mode"][i]
                row = {
                    # train: paso de optimización que consumirá este lote (= "step" de log_history);
                    # eval: paso tras el cual se evaluó.
                    "step": None if step is None else step + (1 if mode == "train" else 0),
                    "mode": mode,
                    "task_id": kwargs["task_id"][i] if "task_id" in kwargs else extract_task_id(kwargs["ep_prompt"][i]),
                    "sample": kwargs["ep_sample"][i],
                    "reward_binaria": scores["binaria"][i] if "binaria" in scores else None,
                    "reward_relajada": scores["relajada"][i] if "relajada" in scores else None,
                    "reward_estricta": scores["estricta"][i] if "estricta" in scores else None,
                    "advantage_scalar": scores[self.plan.advantage][i],
                    "run_metric": scores[self.plan.metric][i],
                    "turns": kwargs["ep_turns"][i],
                    "gen_tokens": kwargs["ep_gen_tokens"][i],
                    "truncated": kwargs["ep_truncated"][i],
                    "final_answer": kwargs["ep_final_answer"][i],
                    "completion": completion,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def make_reward_funcs(self) -> List[Callable[..., List[float]]]:
        funcs: List[Callable[..., List[float]]] = []
        for name in self.functions:
            def reward_fn(prompts: Any = None, completions: Any = None, _name: str = name, **kwargs: Any) -> List[float]:
                return list(self.scores(kwargs)[_name])

            reward_fn.__name__ = f"reward_{name}"
            funcs.append(reward_fn)
        return funcs


# --------------------------------------------------------------------------------------------------
# Checkpoints, reanudación y metadatos
# --------------------------------------------------------------------------------------------------

def find_last_checkpoint(run_dir: Path) -> Optional[Path]:
    """`checkpoint-<paso>` más reciente de `run_dir` (None si no hay)."""
    best: Optional[Tuple[int, Path]] = None
    if run_dir.is_dir():
        for d in run_dir.glob("checkpoint-*"):
            suffix = d.name.split("-", 1)[1]
            if d.is_dir() and suffix.isdigit() and (d / "trainer_state.json").is_file():
                step = int(suffix)
                if best is None or step > best[0]:
                    best = (step, d)
    return best[1] if best else None


def latest_value(log_history: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    for entry in reversed(log_history):
        if entry.get(key) is not None:
            return entry[key]
    return None


def best_eval(log_history: Sequence[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    best = None
    for entry in log_history:
        if entry.get(key) is not None and (best is None or entry[key] > best["value"]):
            best = {"value": entry[key], "step": entry.get("step")}
    return best


def build_run_metadata(
    cfg: RunConfig,
    plan: RewardPlan,
    *,
    log_history: Sequence[Dict[str, Any]] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "algorithm": "GRPO (TRL GRPOTrainer, rollouts multi-turno sobre SQLEnvironment)",
        "REWARD_VERSION": cfg.reward_version,
        "INIT_FROM": cfg.init_from,
        "sft_adapter": cfg.sft_adapter_resolved,
        "sft_adapter_arg": cfg.sft_adapter if cfg.init_from == "sft" else None,
        "base_model": cfg.base_model,
        "reference_policy": (
            "adaptador SFT inicial congelado (copia 'ref' del adaptador)" if cfg.init_from == "sft"
            else "modelo base congelado (adaptador desactivado)"
        ),
        "G": cfg.num_generations,
        "beta": cfg.beta,
        "learning_rate": cfg.learning_rate,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_completion_length": cfg.max_completion_length,
        "epsilon": cfg.epsilon,
        "paper": PAPER_CITATION,
        "paper_hyperparameters": PAPER_HPARAMS,
        "dpo_aligned_hyperparameters": DPO_ALIGNED,
        "run_metric": {
            "name": f"reward_{plan.metric}",
            "train_log_key": plan.metric_log_key,
            "eval_log_key": plan.eval_metric_log_key,
            "final_train": latest_value(log_history, plan.metric_log_key),
            "last_eval": latest_value(log_history, plan.eval_metric_log_key),
            "best_eval": best_eval(log_history, plan.eval_metric_log_key),
        },
        "advantage_scalar": f"reward_{plan.advantage}",
        "reward_weights": plan.weights,
        "logged_per_sample": [f"reward_{n}" for n in REWARD_FUNCTIONS],
        "binary_reward_in_advantage": plan.advantage == "binaria",
        "loss_type": "grpo",
        "scale_rewards": "group",
        "num_iterations": 1,
        "config": cfg.to_dict(),
        "data": {"train": "dataset/train.jsonl", "eval": "dataset/eval.jsonl", "test": "no usado"},
    }
    if extra:
        meta.update(extra)
    return meta


# --------------------------------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------------------------------

class StopFlag:
    """Se activa con SIGTERM (SLURM avisa con `--signal=B:TERM@120`): el trainer guarda y sale."""

    def __init__(self) -> None:
        self.requested = False

    def install(self) -> None:
        def handler(signum: int, frame: Any) -> None:
            if not self.requested:
                print(f"[grpo] señal {signum}: se guardará un checkpoint al terminar el paso actual y se saldrá.", flush=True)
            self.requested = True

        signal.signal(signal.SIGTERM, handler)


def _check_versions() -> Dict[str, str]:
    import peft
    import torch
    import transformers
    import trl
    from packaging.version import Version

    if Version(trl.__version__) < Version(MIN_TRL):
        raise RuntimeError(
            f"Se necesita trl>={MIN_TRL} (rollout_func con env_mask y adaptador 'ref'); instalado {trl.__version__}. "
            "Ejecuta: python -m pip install -r requirements.txt"
        )
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
    }


def _make_callbacks(cfg: RunConfig, plan: RewardPlan, stop: StopFlag) -> List[Any]:
    from transformers import TrainerCallback

    class RunMetricCallback(TrainerCallback):
        """Añade `run_metric` al log de cada paso y corta limpiamente ante SIGTERM."""

        def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kw: Any) -> None:
            if not logs or not state.log_history:
                return
            entry = state.log_history[-1]
            for src, dst in ((plan.metric_log_key, "run_metric"), (plan.eval_metric_log_key, "eval_run_metric")):
                if logs.get(src) is not None:
                    entry[dst] = logs[src]
                    entry["run_metric_name"] = f"reward_{plan.metric}"
            if "run_metric" in entry or "eval_run_metric" in entry:
                parts = [f"step {state.global_step}", f"metric=reward_{plan.metric}"]
                for key, label in (("run_metric", "train"), ("eval_run_metric", "eval")):
                    if key in entry:
                        parts.append(f"{label}={entry[key]:.4f}")
                for name in REWARD_FUNCTIONS:
                    for prefix in ("", "eval_"):
                        v = logs.get(f"{prefix}rewards/reward_{name}/mean")
                        if v is not None:
                            parts.append(f"{prefix}{name}={v:.4f}")
                if logs.get("kl") is not None:
                    parts.append(f"kl={logs['kl']:.5f}")
                print("[grpo] " + " ".join(parts), flush=True)

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if stop.requested:
                control.should_save = True
                control.should_training_stop = True
            return control

    return [RunMetricCallback()]


def _lora_snapshot(model: Any) -> Dict[str, Any]:
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if ".default." in n and p.requires_grad}


def _lora_relative_change(model: Any, snapshot: Dict[str, Any]) -> Optional[float]:
    import torch

    num = den = 0.0
    params = dict(model.named_parameters())
    for name, before in snapshot.items():
        if name in params:
            after = params[name].detach().float().cpu()
            num += float(torch.sum((after - before) ** 2))
            den += float(torch.sum(before ** 2))
    return (num ** 0.5) / (den ** 0.5) if den > 0 else (num ** 0.5 if num > 0 else 0.0)


def _patch_resume_for_multi_adapter(trainer: Any) -> None:
    """Hace que ``--resume`` restaure también la política cuando existe el adaptador 'ref'.

    Con varios adaptadores, ``Trainer._load_from_checkpoint`` solo recarga las subcarpetas
    (aquí ``ref/``) e ignora el ``adapter_model.safetensors`` de la raíz, que es la política
    ("default"). Sin este parche, un job reanudado seguiría con los pesos del adaptador SFT
    inicial en vez de los del último checkpoint (la KL volvería a 0 y se perdería el avance).
    """
    original = trainer._load_from_checkpoint

    def _load(resume_from_checkpoint: str, model: Any = None) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        original(resume_from_checkpoint, model)
        target = model if model is not None else trainer.model
        target = trainer.accelerator.unwrap_model(target)
        weights = Path(resume_from_checkpoint) / "adapter_model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"el checkpoint {resume_from_checkpoint} no tiene adapter_model.safetensors")
        result = set_peft_model_state_dict(target, load_file(str(weights), device="cpu"), adapter_name="default")
        unexpected = getattr(result, "unexpected_keys", None)
        if unexpected:
            raise RuntimeError(f"claves inesperadas al restaurar la política desde {resume_from_checkpoint}: {unexpected[:3]}")
        print(f"[grpo] política restaurada desde {weights}", flush=True)

    trainer._load_from_checkpoint = _load


def train(cfg: RunConfig, plan: RewardPlan) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import set_seed
    from trl import GRPOConfig, GRPOTrainer

    versions = _check_versions()
    set_seed(cfg.seed)
    random.seed(cfg.seed)
    run_dir = Path(cfg.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)
    print(f"[grpo] dispositivo: {torch.cuda.get_device_name(0) if has_cuda else 'CPU'} · dtype {dtype} · {versions}", flush=True)

    # Datos: solo train entrena, eval valida.
    train_tasks, eval_tasks = load_training_tasks(cfg)
    schema = _shared_schema_description()
    train_ds = Dataset.from_list([task_to_row(t, schema, cfg.max_tool_turns) for t in train_tasks])
    eval_ds = Dataset.from_list([task_to_row(t, schema, cfg.max_tool_turns) for t in eval_tasks]) if eval_tasks else None
    print(f"[grpo] {len(train_ds)} tareas de train · {len(eval_tasks)} de eval", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)
    model.config.use_cache = True
    peft_config = None
    if cfg.init_from == "sft":
        print(f"[grpo] política inicial = base + adaptador SFT {cfg.sft_adapter_resolved}", flush=True)
        model = PeftModel.from_pretrained(model, cfg.sft_adapter_resolved, is_trainable=True)
    else:
        peft_config = LoraConfig(
            r=DPO_ALIGNED["lora"]["r"],
            lora_alpha=DPO_ALIGNED["lora"]["lora_alpha"],
            lora_dropout=DPO_ALIGNED["lora"]["lora_dropout"],
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        print("[grpo] política inicial = base + LoRA nuevo", flush=True)

    # Fases de evaluación y guardado.
    do_eval = eval_ds is not None
    steps_based = cfg.save_strategy == "steps"
    book = RewardBook(plan, run_dir / "rollouts.jsonl")
    reward_funcs = book.make_reward_funcs()
    reward_weights = [plan.weights[n] for n in REWARD_FUNCTIONS]
    args = GRPOConfig(
        output_dir=str(run_dir),
        # --- GRPO (paper) ---
        num_generations=cfg.num_generations,
        num_generations_eval=cfg.eval_generations,
        max_completion_length=cfg.max_completion_length,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=0,
        beta=cfg.beta,
        epsilon=cfg.epsilon,
        num_iterations=1,
        loss_type="grpo",
        scale_rewards="group",
        use_bias_correction_kl=False,
        importance_sampling_level="token",
        mask_truncated_completions=False,
        reward_weights=reward_weights,
        disable_dropout=True,
        # --- tamaños ---
        per_device_train_batch_size=cfg.micro_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        per_device_eval_batch_size=cfg.eval_generations * 8,
        # --- optimización (DPO donde el paper no fija) ---
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=cfg.warmup_steps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        # Mismo criterio que SFT_GenAI.ipynb y DPO_GenAI.ipynb: BF16 si la GPU lo soporta
        # (la H100 sí), y si no, FP16. En la H100 queda bf16=True, fp16=False.
        bf16=use_bf16,
        fp16=has_cuda and not use_bf16,
        use_cpu=not has_cuda,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
        # --- registro y checkpoints ---
        logging_steps=1,
        disable_tqdm=True,
        report_to="none",
        save_strategy=cfg.save_strategy,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        eval_strategy=(cfg.save_strategy if do_eval else "no"),
        eval_steps=cfg.eval_steps if (do_eval and steps_based) else None,
        load_best_model_at_end=do_eval,
        metric_for_best_model=plan.eval_metric_log_key if do_eval else None,
        greater_is_better=True,
        seed=cfg.seed,
        data_seed=cfg.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    stop = StopFlag()
    rollout = SQLRollout(tokenizer, cfg, schema)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        rollout_func=rollout,
        callbacks=_make_callbacks(cfg, plan, stop),
    )
    policy = trainer.accelerator.unwrap_model(trainer.model)
    if cfg.init_from == "sft":
        if "ref" not in policy.peft_config:
            raise RuntimeError(
                "TRL no creó el adaptador de referencia 'ref': la KL se calcularía contra el modelo base y no "
                "contra la política SFT inicial. Actualiza trl/peft (ver requirements.txt)."
            )
        print("[grpo] referencia KL = copia congelada del adaptador SFT inicial (adaptador 'ref')", flush=True)
    else:
        if trainer.ref_model is not None or "ref" in getattr(policy, "peft_config", {}):
            raise RuntimeError("INIT_FROM=base debe usar el modelo base (adaptador desactivado) como referencia")
        print("[grpo] referencia KL = modelo base (adaptador desactivado)", flush=True)
    policy.print_trainable_parameters()
    snapshot = _lora_snapshot(policy)

    resume_from = None
    if cfg.resume:
        last = find_last_checkpoint(run_dir)
        if last is None:
            print(f"[grpo] --resume: no hay checkpoint-* en {run_dir}; se empieza de cero.", flush=True)
        else:
            resume_from = str(last)
            print(f"[grpo] reanudando desde {last}", flush=True)
    elif find_last_checkpoint(run_dir) is not None:
        print(f"[grpo] AVISO: {run_dir} ya tiene checkpoints y no se pasó --resume; se parte desde cero.", flush=True)

    if resume_from is not None and "ref" in getattr(policy, "peft_config", {}):
        _patch_resume_for_multi_adapter(trainer)

    stop.install()
    (run_dir / "run_config.json").write_text(
        json.dumps(build_run_metadata(cfg, plan, extra={"versions": versions}), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    started = time.time()
    result = trainer.train(resume_from_checkpoint=resume_from)
    elapsed = time.time() - started

    if stop.requested and trainer.state.global_step < trainer.state.max_steps:
        print(f"[grpo] interrumpido en el paso {trainer.state.global_step}; relanza con RESUME=1 (--resume).", flush=True)
        return EXIT_INTERRUPTED

    # Guardado final: solo el adaptador entrenado ("default"), sin la copia 'ref'.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_dir = run_dir / f"final_{timestamp}"
    final_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(final_dir), selected_adapters=["default"])
    tokenizer.save_pretrained(str(final_dir))
    logs = trainer.state.log_history
    (final_dir / "log_history.json").write_text(json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = build_run_metadata(
        cfg,
        plan,
        log_history=logs,
        extra={
            "versions": versions,
            "gpu": torch.cuda.get_device_name(0) if has_cuda else "cpu",
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if has_cuda else None,
            "global_step": trainer.state.global_step,
            "train_runtime_s_this_session": round(elapsed, 1),
            "train_loss": float(result.training_loss) if result.training_loss is not None else None,
            "n_train_tasks": len(train_ds),
            "n_eval_tasks": len(eval_tasks),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "resumed_from": resume_from,
            "lora_relative_change": _lora_relative_change(policy, snapshot),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    (final_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    assert (final_dir / "adapter_model.safetensors").exists() and (final_dir / "adapter_config.json").exists()
    print(f"[grpo] guardado en {final_dir}", flush=True)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[grpo] configuración inválida: {exc}", file=sys.stderr)
        return 2
    plan = resolve_reward_plan(cfg.reward_version)
    print(describe(cfg, plan), flush=True)
    if args.dry_run:
        return 0
    return train(cfg, plan)


if __name__ == "__main__":
    sys.exit(main())
