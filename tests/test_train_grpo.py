"""Tests de train/train_grpo.py sin torch, trl ni GPU (lógica de configuración, rollouts y metadatos)."""

import importlib
import json
import re

import pytest

from harness.reward import REWARD_FUNCTIONS
from train import train_grpo as tg

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
_SPECIAL_IDS = {IM_START: 100001, IM_END: 100002}
_SPECIAL_BY_ID = {v: k for k, v in _SPECIAL_IDS.items()}


class FakeTokenizer:
    """Tokenizador de caracteres con <|im_start|>/<|im_end|> como tokens únicos (formato ChatML de Qwen)."""

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for piece in re.findall(r"<\|im_start\|>|<\|im_end\|>|.", text, flags=re.S):
            ids.append(_SPECIAL_IDS[piece] if piece in _SPECIAL_IDS else ord(piece))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i in _SPECIAL_BY_ID:
                if not skip_special_tokens:
                    out.append(_SPECIAL_BY_ID[i])
            else:
                out.append(chr(i))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)
        if add_generation_prompt:
            text += f"{IM_START}assistant\n"
        return text


@pytest.fixture(scope="module")
def tasks():
    train, _ = tg.load_training_tasks(_cfg_for_tasks())
    return train


def _cfg_for_tasks():
    args = tg.build_parser().parse_args(["--init-from", "base", "--max-train-tasks", "3", "--eval-tasks", "0"])
    return tg.config_from_args(args)


def _make_sft_tree(root):
    for name in ("final_20261120_100000", "final_20261123_200000"):
        d = root / "sft_lora" / name
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    return root / "sft_lora"


# ---------------------------------------------------------------------- recompensas por versión


@pytest.mark.parametrize(
    "version, advantage, metric",
    [("binaria", "binaria", "binaria"), ("relajada", "relajada", "relajada"), ("estricta", "estricta", "estricta")],
)
def test_reward_plan_reads_the_right_function_from_reward_functions(version, advantage, metric):
    plan = tg.resolve_reward_plan(version)
    assert plan.advantage_fn is REWARD_FUNCTIONS[advantage]
    assert plan.metric_fn is REWARD_FUNCTIONS[metric]
    # La ventaja usa un solo escalar; las demás se registran con peso 0.
    assert plan.weights == {n: (1.0 if n == advantage else 0.0) for n in REWARD_FUNCTIONS}
    assert plan.metric_log_key == f"rewards/reward_{metric}/mean"
    assert plan.eval_metric_log_key == f"eval_rewards/reward_{metric}/mean"


def test_only_the_named_reward_enters_the_advantage():
    for version in ("binaria", "relajada", "estricta"):
        weights = tg.resolve_reward_plan(version).weights
        assert weights[version] == 1.0
        assert all(value == 0.0 for name, value in weights.items() if name != version)


def test_reward_plan_uses_whatever_reward_functions_contains():
    fakes = {"binaria": lambda p, c: 1.0, "relajada": lambda p, c: 0.5, "estricta": lambda p, c: 0.25}
    plan = tg.resolve_reward_plan("estricta", fakes)
    assert plan.advantage_fn is fakes["estricta"] and plan.metric_fn is fakes["estricta"]
    with pytest.raises(ValueError):
        tg.resolve_reward_plan("otra")


def test_reward_functions_are_imported_not_reimplemented():
    assert tg.REWARD_FUNCTIONS is importlib.import_module("harness.reward").REWARD_FUNCTIONS


# ---------------------------------------------------------------------- INIT_FROM y salida


def test_resolve_init_picks_latest_final(tmp_path):
    sft = _make_sft_tree(tmp_path)
    mode, path = tg.resolve_init("sft", str(sft))
    assert mode == "sft" and path == sft / "final_20261123_200000"
    assert tg.resolve_init("base", str(tmp_path / "no_importa")) == ("base", None)
    with pytest.raises(FileNotFoundError):
        tg.resolve_init("sft", str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        tg.resolve_init("otro", str(sft))


def test_run_names_and_default_output_dir(tmp_path):
    assert tg.run_name("binaria", "sft") == "grpo_binaria_sft"
    assert tg.run_name("binaria", "sft", 3e-7) == "grpo_binaria_sft"
    assert tg.run_name("binaria", "base", 5e-5) == "grpo_binaria_base_lr5e-5"
    assert tg.lr_suffix(5e-5) == "_lr5e-5"
    sft = _make_sft_tree(tmp_path)
    args = tg.build_parser().parse_args(
        ["--reward-version", "estricta", "--init-from", "sft", "--sft-adapter", str(sft)]
    )
    cfg = tg.config_from_args(args)
    assert cfg.name == "grpo_estricta_sft"
    assert cfg.output_dir.replace("\\", "/").endswith("checkpoints/grpo_estricta_sft")
    assert cfg.sft_adapter_resolved == str(sft / "final_20261123_200000")

    ablation = tg.config_from_args(tg.build_parser().parse_args(
        ["--init-from", "base", "--learning-rate", "5e-5"]
    ))
    assert ablation.learning_rate == 5e-5
    assert ablation.name == "grpo_binaria_base_lr5e-5"
    assert ablation.output_dir.replace("\\", "/").endswith("checkpoints/grpo_binaria_base_lr5e-5")
    smoke = tg.config_from_args(tg.build_parser().parse_args(
        ["--smoke", "--init-from", "sft", "--sft-adapter", str(sft), "--learning-rate", "5e-5"]
    ))
    assert smoke.output_dir.replace("\\", "/").endswith("checkpoints/grpo_binaria_sft_lr5e-5_smoke")


def test_env_vars_set_defaults(monkeypatch, tmp_path):
    sft = _make_sft_tree(tmp_path)
    monkeypatch.setenv("REWARD_VERSION", "relajada")
    monkeypatch.setenv("INIT_FROM", "sft")
    monkeypatch.setenv("SFT_ADAPTER", str(sft))
    cfg = tg.config_from_args(tg.build_parser().parse_args([]))
    assert (cfg.reward_version, cfg.init_from) == ("relajada", "sft")
    assert cfg.sft_adapter_resolved == str(sft / "final_20261123_200000")
    # El flag manda sobre la variable de entorno.
    cfg = tg.config_from_args(tg.build_parser().parse_args(["--reward-version", "estricta", "--init-from", "base"]))
    assert (cfg.reward_version, cfg.init_from, cfg.sft_adapter_resolved) == ("estricta", "base", None)
    monkeypatch.setenv("LEARNING_RATE", "5e-5")
    cfg = tg.config_from_args(tg.build_parser().parse_args(["--reward-version", "binaria", "--init-from", "base"]))
    assert cfg.learning_rate == 5e-5
    assert cfg.name == "grpo_binaria_base_lr5e-5"


def test_paper_hyperparameters_are_the_defaults():
    cfg = tg.config_from_args(tg.build_parser().parse_args(["--init-from", "base"]))
    assert cfg.num_generations == tg.PAPER_HPARAMS["num_generations"]["value"] == 8
    assert cfg.beta == tg.PAPER_HPARAMS["beta"]["value"]
    assert cfg.learning_rate == tg.PAPER_HPARAMS["learning_rate"]["value"]
    assert cfg.temperature == tg.PAPER_HPARAMS["temperature"]["value"]
    assert cfg.max_completion_length == tg.PAPER_HPARAMS["max_completion_length"]["value"]


def test_invalid_configs_are_rejected():
    parse = tg.build_parser().parse_args
    with pytest.raises(ValueError):
        tg.config_from_args(parse(["--init-from", "base", "--num-generations", "1"]))
    with pytest.raises(ValueError):
        tg.config_from_args(parse(["--init-from", "base", "--beta", "0"]))
    with pytest.raises(ValueError):  # 4 prompts * 8 generaciones no es múltiplo de 5
        tg.config_from_args(parse(["--init-from", "base", "--micro-batch-size", "5"]))


def test_dry_run_main_and_bad_adapter(tmp_path, capsys):
    sft = _make_sft_tree(tmp_path)
    assert tg.main(["--dry-run", "--smoke", "--init-from", "sft", "--sft-adapter", str(sft), "--reward-version", "relajada"]) == 0
    out = capsys.readouterr().out
    assert "REWARD_FUNCTIONS['relajada']" in out and "final_20261123_200000" in out
    assert tg.main(["--dry-run", "--init-from", "sft", "--sft-adapter", str(tmp_path / "nada")]) == 2


# ---------------------------------------------------------------------- datos


def test_training_uses_train_and_eval_only():
    args = tg.build_parser().parse_args(["--init-from", "base", "--max-train-tasks", "5", "--eval-tasks", "8"])
    cfg = tg.config_from_args(args)
    train, evals = tg.load_training_tasks(cfg)
    assert len(train) == 5 and 0 < len(evals) <= 8
    assert not ({t.id for t in train} & {t.id for t in evals})
    # test.jsonl nunca se carga en el registro de recompensas.
    test_ids = {json.loads(line)["id"] for line in open(tg.ROOT / "dataset" / "test.jsonl", encoding="utf-8") if line.strip()}
    assert not (test_ids & ({t.id for t in train} | {t.id for t in evals}))


def test_check_groups():
    tg.check_groups(["a", "a", "b", "b"], 2)
    with pytest.raises(ValueError):
        tg.check_groups(["a", "b", "a", "b"], 2)
    with pytest.raises(ValueError):
        tg.check_groups(["a", "a", "b"], 2)


# ---------------------------------------------------------------------- rollouts multi-turno


def _oracle_generator(tokenizer, tasks_by_id, *, eos_on_answer=True):
    from evaluation.robustness import canonical_answer
    from harness.prompt_builder import extract_task_id

    def generate(contexts, caps):
        out = []
        for ctx in contexts:
            text = tokenizer.decode(ctx)
            task = tasks_by_id[extract_task_id(text)]
            last_user = text.rsplit(f"{IM_START}user\n", 1)[1]
            if last_user.lstrip().startswith("<result>"):
                ids = tokenizer(f"<answer>{canonical_answer(task)}</answer>")["input_ids"]
                out.append(tg.GenResult(ids + [_SPECIAL_IDS[IM_END]] if eos_on_answer else ids, "eos"))
            else:
                ids = tokenizer(f"<sql>{task.gold_sql}</sql>")["input_ids"]
                out.append(tg.GenResult(ids + [_SPECIAL_IDS[IM_END]], "eos"))
        return out

    return generate


def test_run_episodes_builds_multi_turn_sequences_with_env_mask(tasks):
    tok = FakeTokenizer()
    schema = tg._shared_schema_description()
    states = [tg.start_episode(t, tok, schema, 2) for t in tasks[:2] for _ in range(2)]
    gen = _oracle_generator(tok, {t.id: t for t in tasks})
    tg.run_episodes(states, tok, gen, max_completion_length=4096)

    fields = tg.rollout_fields(states, "train", 2)
    assert fields["logprobs"] is None
    assert fields["ep_sample"] == [0, 1, 0, 1]
    for s, ids, mask in zip(states, fields["completion_ids"], fields["env_mask"]):
        assert s.done and not s.truncated
        assert len(ids) == len(mask) and mask[-1] == 1 and 0 in mask  # hubo observación entre turnos
        # La secuencia prompt+completion es exactamente la conversación renderizada con la plantilla,
        # sin <|im_end|> duplicado cuando el modelo ya emitió su propio EOS.
        full = tok.decode(s.prompt_ids + ids)
        rendered = tok.apply_chat_template(s.env.messages, tokenize=False)
        assert rendered.startswith(full)
        assert rendered[len(full):] in ("", "\n")
        assert full.count(f"{IM_END}{IM_END}") == 0
        # Los tokens con máscara 1 son solo los del modelo.
        generated = [i for i, m in zip(ids, mask) if m == 1]
        assert len(generated) == s.gen_tokens
    # La recompensa recibe la finalización completa del episodio y el oráculo acierta.
    for prompt, completion in zip(fields["ep_prompt"], fields["ep_completion"]):
        assert REWARD_FUNCTIONS["binaria"](prompt, completion) == 1.0
        assert REWARD_FUNCTIONS["relajada"](prompt, completion) == 1.0
        assert REWARD_FUNCTIONS["estricta"](prompt, completion) == 1.0


def test_run_episodes_truncates_at_max_completion_length(tasks):
    tok = FakeTokenizer()
    schema = tg._shared_schema_description()
    state = tg.start_episode(tasks[0], tok, schema, 2)
    babble = tok("x" * 50)["input_ids"]

    def generate(contexts, caps):
        return [tg.GenResult(babble, "length") for _ in contexts]

    tg.run_episodes([state], tok, generate, max_completion_length=20)
    assert state.done and state.truncated
    assert state.gen_tokens == 20 and len(state.comp_ids) == 20 and state.env_mask == [1] * 20


# ---------------------------------------------------------------------- checkpoints y metadatos


def test_find_last_checkpoint(tmp_path):
    assert tg.find_last_checkpoint(tmp_path / "nada") is None
    for step in (2, 10, 9):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        (d / "trainer_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "checkpoint-50").mkdir()  # incompleto (sin trainer_state.json): se ignora
    (tmp_path / "final_20261201_000000").mkdir()
    assert tg.find_last_checkpoint(tmp_path) == tmp_path / "checkpoint-10"


def test_run_metadata_has_required_fields(tmp_path):
    sft = _make_sft_tree(tmp_path)
    cfg = tg.config_from_args(
        tg.build_parser().parse_args(["--reward-version", "binaria", "--init-from", "sft", "--sft-adapter", str(sft)])
    )
    plan = tg.resolve_reward_plan("binaria")
    history = [
        {"step": 1, "rewards/reward_binaria/mean": 0.2, "eval_rewards/reward_binaria/mean": 0.1},
        {"step": 2, "rewards/reward_binaria/mean": 0.4, "eval_rewards/reward_binaria/mean": 0.3},
        {"step": 3, "rewards/reward_binaria/mean": 0.3, "eval_rewards/reward_binaria/mean": 0.2},
    ]
    meta = tg.build_run_metadata(cfg, plan, log_history=history)
    assert meta["REWARD_VERSION"] == "binaria" and meta["INIT_FROM"] == "sft"
    assert meta["sft_adapter"] == str(sft / "final_20261123_200000")
    assert (meta["G"], meta["beta"], meta["learning_rate"], meta["temperature"]) == (
        cfg.num_generations, cfg.beta, cfg.learning_rate, cfg.temperature)
    assert "SQL-R1" in meta["paper"]
    assert meta["run_metric"]["name"] == "reward_binaria"
    assert meta["run_metric"]["best_eval"] == {"value": 0.3, "step": 2}
    assert meta["run_metric"]["final_train"] == 0.3
    assert meta["advantage_scalar"] == "reward_binaria" and meta["binary_reward_in_advantage"] is True
    json.dumps(meta)  # serializable
