"""Stage 1 alignment and Stage 2 LoRA SFT. Launch with torchrun for ZeRO-2."""
import argparse
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import torch
from transformers import (AutoTokenizer, Trainer, TrainingArguments, EarlyStoppingCallback,
                          TrainerCallback, set_seed)
from transformers.trainer_utils import rotate_checkpoints
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (DATA, QWEN, default_data_dir, default_qwen_path,
                                         SwissProtV2Dataset, SwissProtV2Collator, weighted_sampler,
                                         LengthBucketSampler, ExactBatchSampler, ligand_weight_report,
                                         SPECIAL_TOKENS, TASKS, compute_sample_weights)
from models.esm_feature_store import _publish
from models.hierarchical_fragment_adapter import FRAGMENT_ADAPTER_ARCHS
from models.protein_qwen35 import ProteinQwen35Config, ProteinQwen35ForCausalLM
from model_grounding_segformer.protein_sam_v3 import ProteinSAMV3
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                "out_proj", "gate_proj", "up_proj", "down_proj")


def distributed_world_size():
    # Accelerate also parses LOCAL_RANK during initialization, even on a single node.
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        value = os.environ.get(key, "")
        if not (value.isascii() and value.isdigit()):
            os.environ.pop(key, None)
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))


def compute_eval_save_steps(dataset_len, batch_size, grad_accum, world, max_steps=-1):
    total_steps = math.ceil(dataset_len / (batch_size * grad_accum * world))
    half = max(1, total_steps // 2)
    return min(half, max_steps) if max_steps > 0 else half


def compute_eval_and_save_steps(dataset_len, batch_size, grad_accum, world, max_steps=-1,
                                save_steps=0) -> tuple[int, int]:
    half_raw = compute_eval_save_steps(dataset_len, batch_size, grad_accum, world, max_steps)
    if save_steps < 0:
        raise ValueError("save_steps must be non-negative")
    if save_steps == 0:
        return half_raw, half_raw
    # Every evaluation must have its own checkpoint for best-model selection.
    return max(save_steps, (half_raw // save_steps) * save_steps), save_steps


def resolve_fragment_adapter_arch(stage, cli_arch="default", stage1_dir=None, resume_ckpt=None):
    if cli_arch not in FRAGMENT_ADAPTER_ARCHS:
        raise ValueError(f"Invalid fragment_adapter_arch: {cli_arch!r}")
    if resume_ckpt is None and stage != 2:
        return cli_arch
    source = resume_ckpt if resume_ckpt is not None else stage1_dir
    if source is None:
        raise ValueError("Stage 2 requires a Stage 1 export or a resume checkpoint")
    arch = ProteinQwen35Config.from_pretrained(source, local_files_only=True).fragment_adapter_arch
    if cli_arch != "default" and cli_arch != arch:
        raise ValueError(f"--fragment-adapter-arch {cli_arch} conflicts with {arch} in {source}")
    return arch


def resolve_resume_checkpoint(resume_arg, output_dir):
    if resume_arg is None or resume_arg is False:
        return None

    def complete(path):
        return (path.is_dir() and (path / "trainer_state.json").is_file()
                and (path / "non_lora_trainables.pt").is_file())

    if resume_arg is not True:
        path = Path(resume_arg).expanduser().resolve()
        if not complete(path):
            raise ValueError(f"Invalid checkpoint {path}: expected trainer_state.json and non_lora_trainables.pt")
        return str(path)

    latest, step = None, -1
    for path in Path(output_dir).expanduser().glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([0-9]+)", path.name)
        if match and int(match[1]) > step and complete(path):
            latest, step = str(path.resolve()), int(match[1])
    return latest


def backbone(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def configure_stage(model, stage, *, lora_r=32, lora_alpha=64, lora_dropout=0.1):
    if not isinstance(lora_r, int) or lora_r < 1:
        raise ValueError("lora_r must be a positive integer")
    if not math.isfinite(lora_alpha) or lora_alpha <= 0:
        raise ValueError("lora_alpha must be finite and positive")
    if not 0 <= lora_dropout < 1:
        raise ValueError("lora_dropout must be in [0, 1)")
    model.requires_grad_(False)
    model.config.use_cache = False
    result = model
    if stage == 2:
        # Explicit paths exclude SAM and fragment attention out_proj layers.
        paths = [n for n, m in model.named_modules() if n.startswith("model.layers.")
                 and n.split(".")[-1] in LORA_TARGETS and isinstance(m, torch.nn.Linear)]
        expected = sum(7 if kind == "full_attention" else 6 for kind in model.config.layer_types)
        if len(paths) != expected:
            raise ValueError(f"unexpected LoRA coverage {len(paths)} vs {expected}")
        result = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=paths, task_type="CAUSAL_LM", bias="none"))
    elif stage != 1:
        raise ValueError(stage)
    for name in model.extra_modules:
        getattr(model, name).requires_grad_(True)
    if model.config.architecture_version == "v3":
        model.region_mask_emb.requires_grad_(True)
    model.enable_token_gradients()
    return result


def optimizer_groups(model, lr, sam_lr, weight_decay=0.0):
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    base = backbone(model)
    sam = set(base.protein_sam.parameters())
    tables = set(base.token_tables)
    assert len(tables) == 2 and all(w.requires_grad and w.shape == (5, base.config.hidden_size)
                                   for w in tables)
    assert not any(layer.base_weight.requires_grad for layer in (base.model.embed_tokens, base.lm_head))
    other = [p for p in model.parameters() if p.requires_grad and p not in tables and p not in sam]
    groups = []
    # Keep the original ordering and group boundaries for existing AdamW/ZeRO checkpoints.
    for params, rate in ((other, lr), (list(base.protein_sam.parameters()), sam_lr)):
        if weight_decay > 0:
            groups.append(dict(params=[p for p in params if p.ndim >= 2], lr=rate, weight_decay=weight_decay))
            params = [p for p in params if p.ndim < 2]
        groups.append(dict(params=params, lr=rate, weight_decay=0.))
    groups.append(dict(params=list(base.token_tables), lr=lr, weight_decay=0.))
    return [g for g in groups if g["params"]]


def save_trainables(model, tokenizer, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base = backbone(model)
    if isinstance(model, PeftModel):
        model.save_pretrained(directory, save_embedding_layers=False)
    tmp = directory / f".non_lora_{os.getpid()}.partial"
    try:
        torch.save(base.extract_non_lora_state_dict(), tmp)
        os.replace(tmp, directory / "non_lora_trainables.pt")
    finally:
        tmp.unlink(missing_ok=True)
    base.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def restore_trainables(model, directory):
    path = Path(directory)
    state = torch.load(path / "non_lora_trainables.pt", map_location="cpu", weights_only=True)
    backbone(model).load_non_lora(state)
    if isinstance(model, PeftModel):
        weights = load_file(path / "adapter_model.safetensors")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # DDP/ZeRO-2 replicate the full linear LoRA weights. PEFT 0.19.1
            # imports the removed EmbeddingParallel even without a TP plan.
            # save_pretrained omits the default adapter name in A/B keys.
            keys = {name.replace(".default.weight", ".weight"): name
                    for name, _ in model.named_parameters() if "lora_" in name}
            if weights.keys() != keys.keys():
                raise ValueError((sorted(keys.keys() - weights.keys()), sorted(weights.keys() - keys.keys())))
            status = model.load_state_dict({keys[k]: v for k, v in weights.items()}, strict=False)
        else:
            status = set_peft_model_state_dict(model, weights)
        missing = [k for k in status.missing_keys if "lora_" in k]
        if missing or status.unexpected_keys:
            raise ValueError((missing, status.unexpected_keys))


class EvalMilestoneCallback(TrainerCallback):
    """Publish inference weights independently of Trainer checkpoint rotation."""

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def on_evaluate(self, args, state, control, model=None, processing_class=None, metrics=None, **kwargs):
        try:
            if state.global_step > 0 and args.should_save:
                tok = self.tokenizer if self.tokenizer is not None else processing_class
                while not isinstance(model, (PeftModel, ProteinQwen35ForCausalLM)) and hasattr(model, "module"):
                    model = model.module
                self._save(args.output_dir, state, model, tok, metrics or {})
        finally:
            # Trainer.evaluate dispatches this event on every rank, including non-writers.
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    @staticmethod
    def _save(output_dir, state, model, tok, metrics):
        epoch = float(state.epoch) if state.epoch is not None else 0.0
        root = Path(output_dir) / "milestones"
        target = root / f"ep{epoch:.1f}_step{state.global_step}"
        if target.is_dir():
            return  # A resumed evaluation may revisit an already published step.
        tmp = root / f".tmp_{target.name}_{os.getpid()}"
        tmp.mkdir(parents=True)
        try:
            save_trainables(model, tok, tmp)
            meta = {"step": state.global_step, "epoch": epoch}
            meta.update({k: float(v) for k, v in metrics.items() if k.startswith("eval_")
                         and isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)})
            _publish(tmp / "milestone_meta.json", meta)
            if not target.exists():
                os.replace(tmp, target)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)


def lr_multiplier(step, total, schedule, minimum=.10, warmup=.05, stable=.75):
    """Multiplier at the given completed optimizer step, shared by every parameter group."""
    if total <= 0 or not 0 <= minimum <= 1 or schedule not in ("cosine_min_lr", "wsd"):
        raise ValueError("invalid learning rate schedule")
    if schedule == "wsd":
        if not 0 <= warmup <= warmup + stable < 1:
            raise ValueError("invalid WSD intervals")
        warm, plateau = int(total * warmup), int(total * (warmup + stable))
    else:
        warm = plateau = min(total - 1, math.ceil(.06 * total))
    if step < warm:
        return step / warm
    if step <= plateau:
        return 1.
    fraction = min(1., (step - plateau) / (total - plateau))
    return minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * fraction))


def activation_options(mode):
    if mode not in ("off", "full", "selective"):
        raise ValueError(mode)
    options = {"use_reentrant": False}
    if mode == "selective":
        options["every_n_layers"] = 2
    return options


def configure_activation(model, mode):
    base = backbone(model)
    options = activation_options(mode)
    if mode == "off":
        base.activation_checkpointing_disable()
    else:
        base.activation_checkpointing_enable(options, every_n_layers=options.pop("every_n_layers", 1))


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class SaveOnEvaluation(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            control.should_evaluate = True
        if control.should_evaluate:
            control.should_save = True


class PlateauCheckpoint(TrainerCallback):
    """Request a normal all-rank save, then publish a rotation-independent snapshot."""
    def __init__(self, fraction):
        self.fraction = fraction

    def on_train_begin(self, args, state, control, **kwargs):
        if int(state.max_steps * self.fraction) <= 0:
            raise ValueError("WSD plateau ends before the first optimizer step")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == int(state.max_steps * self.fraction):
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        if state.global_step != int(state.max_steps * self.fraction):
            return
        root = Path(args.output_dir)
        source, dest = root / f"checkpoint-{state.global_step}", root / "plateau_checkpoint"
        try:
            if args.should_save and dest.exists():
                meta = json.loads((dest / "meta.json").read_bytes())
                if meta["step"] != state.global_step or meta["total_steps"] != state.max_steps:
                    raise ValueError(f"unrelated plateau snapshot in {dest}")
            if args.should_save and not dest.exists():
                with tempfile.TemporaryDirectory(dir=root, prefix=".plateau_") as work:
                    tmp = Path(work) / "snapshot"
                    shutil.copytree(source, tmp, copy_function=_link_or_copy)
                    _publish(tmp / "meta.json", dict(step=state.global_step, total_steps=state.max_steps,
                                                     epoch=state.epoch, fraction=self.fraction))
                    os.replace(tmp, dest)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()


class FragTrainer(Trainer):
    """Trainer keeps optimizer/RNG/scheduler or DeepSpeed checkpoints separately."""
    def __init__(self, *args, sam_lr, balanced_sampling=False, length_bucket_mult=0,
                 sample_weights=None, schedule="cosine", minimum=.10, warmup=.05, stable=.75, **kwargs):
        if length_bucket_mult < 0:
            raise ValueError("length_bucket_mult must be non-negative")
        super().__init__(*args, **kwargs)
        self.sam_lr = sam_lr
        self.schedule = (schedule, minimum, warmup, stable)
        self.balanced_sampling = balanced_sampling
        self.sample_weights = sample_weights
        self.length_bucket_mult = length_bucket_mult
        self.model_accepts_loss_kwargs = False
        log_repulsion = getattr(self.model.config, "disjoint_mask_repulsion", 0.) > 0
        self._train_parts = torch.zeros(4 if log_repulsion else 3, device=self.args.device, dtype=torch.float64)
        self._eval_parts = None
        self._pending_parts = {}

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.schedule[0] == "cosine":
            return super().create_scheduler(num_training_steps, optimizer)
        if self.lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer if optimizer is not None else self.optimizer,
                lambda step: lr_multiplier(step, num_training_steps, *self.schedule))
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def get_train_dataloader(self):
        if self.args.world_size == 1 or getattr(self.train_dataset, "dataset_version", "v2") != "v3":
            return super().get_train_dataloader()
        batches = ExactBatchSampler(self._get_train_sampler(), self.args.world_size, self._train_batch_size)
        loader = torch.utils.data.DataLoader(self.train_dataset, batch_sampler=batches,
                                             num_workers=self.args.dataloader_num_workers,
                                             pin_memory=self.args.dataloader_pin_memory,
                                             collate_fn=self.data_collator)
        return self.accelerator.prepare(loader)

    def _get_train_sampler(self, train_dataset=None):
        if not self.length_bucket_mult and not self.balanced_sampling and self.sample_weights is None:
            return super()._get_train_sampler(train_dataset)
        train = self.train_dataset if train_dataset is None else train_dataset
        # Each rank draws the same global stream. Accelerate shards its batches
        # once, so do not also wrap this in DistributedSampler or offset by rank.
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        if self.length_bucket_mult:
            return LengthBucketSampler(
                train.rows, max_seq_len=train.width, micro_batch=self.args.per_device_train_batch_size,
                world=self.args.world_size, grad_accum=self.args.gradient_accumulation_steps,
                length_bucket_mult=self.length_bucket_mult, seed=seed, balanced_sampling=self.balanced_sampling,
                sample_weights=self.sample_weights)
        return weighted_sampler(train.rows, generator=torch.Generator().manual_seed(seed),
                                sample_weights=self.sample_weights)

    def _run_epoch(self, model, epoch, train_dataloader, **kwargs):
        # Accelerate 1.16 cannot forward set_epoch through both SkipBatchSampler
        # and BatchSamplerShard. Set it before Trainer wraps the resumed loader.
        if kwargs.get("steps_trained_in_current_epoch") and hasattr(train_dataloader, "set_epoch"):
            train_dataloader.set_epoch(epoch)
        return super()._run_epoch(model, epoch, train_dataloader, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                             num_items_in_batch=num_items_in_batch)
        parts = self._eval_parts if self._eval_parts is not None else self._train_parts
        if ((self.is_in_train or self._eval_parts is not None) and isinstance(outputs, dict)
                and "ce_loss" in outputs and "position_loss" in outputs):
            parts[0] += outputs["ce_loss"].detach()
            parts[1] += outputs["position_loss"].detach()
            parts[2] += 1
            if len(parts) == 4 and "repulsion_loss" in outputs:
                parts[3] += outputs["repulsion_loss"].detach()
        return (loss, outputs) if return_outputs else loss

    @staticmethod
    def _component_means(parts, prefix=""):
        # Reduce sums and micro-step count together, including ranks with no observations.
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(parts)
        ce, position, count, *repulsion = parts.tolist()
        if not count:
            return {}
        means = {prefix + "ce_loss": ce / count, prefix + "position_loss": position / count}
        if repulsion:
            means[prefix + "repulsion_loss"] = repulsion[0] / count
        return means

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        # Same all-rank condition as Trainer's nested_gather of the total loss.
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            self._pending_parts = self._component_means(self._train_parts)
            self._train_parts.zero_()
        return super()._maybe_log_save_evaluate(*args, **kwargs)

    def log(self, logs, start_time=None):
        if "loss" in logs:
            logs.update(self._pending_parts)
            self._pending_parts = {}
        if "train_loss" in logs:
            self._train_parts.zero_()  # Discard a partial logging interval before a second train() call.
        super().log(logs, start_time)

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None,
                        metric_key_prefix="eval"):
        self._eval_parts = self._train_parts.new_zeros(3)
        try:
            output = super().evaluation_loop(dataloader, description, prediction_loss_only,
                                             ignore_keys, metric_key_prefix)
            output.metrics.update(self._component_means(self._eval_parts, metric_key_prefix + "_"))
            return output
        finally:
            self._eval_parts = None

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            groups = optimizer_groups(self.model, self.args.learning_rate, self.sam_lr, self.args.weight_decay)
            self.optimizer = torch.optim.AdamW(groups, lr=self.args.learning_rate,
                                               betas=(0.9, 0.98), eps=1e-6, foreach=False)
        return self.optimizer

    def _get_output_dir(self, trial):
        return getattr(self, "_staging", None) or super()._get_output_dir(trial)

    def _save_checkpoint(self, model, trial):
        if self.model.config.architecture_version != "v3" and self.schedule[0] == "cosine":
            return super()._save_checkpoint(model, trial)
        # Let Trainer/ZeRO write *all* ranks into one private shared directory.
        # Restore the published best path before writing the final Trainer state.
        root = Path(self._get_output_dir(trial))
        writer = self.args.should_save
        staging = [tempfile.mkdtemp(prefix=".saving_", dir=root) if writer else None]
        dist = torch.distributed
        if dist.is_initialized():
            dist.broadcast_object_list(staging, src=0)
        self._staging = staging[0]
        name = f"checkpoint-{self.state.global_step}"
        tmp, dest = Path(self._staging) / name, root / name
        try:
            try:
                super()._save_checkpoint(model, trial)
            finally:
                self._staging = None
                if dist.is_initialized():
                    dist.barrier()
            if self.state.best_global_step == self.state.global_step:
                self.state.best_model_checkpoint = str(dest)
            if writer:
                self.state.save_to_json(str(tmp / "trainer_state.json"))
                _publish(tmp / "schedule.json", dict(schedule=self.schedule, total_steps=self.state.max_steps,
                                                     lr=self.lr_scheduler.get_last_lr()))
                if dest.exists():
                    os.replace(dest, Path(self._staging) / "old")
                os.replace(tmp, dest)
                rotate_checkpoints(str(root), self.args.save_total_limit, self.state.best_model_checkpoint)
        finally:
            if writer:
                shutil.rmtree(staging[0], ignore_errors=True)
            if dist.is_initialized():
                dist.barrier()

    def _save(self, output_dir=None, state_dict=None):
        if self.args.should_save:
            save_trainables(self.model, self.processing_class, output_dir or self.args.output_dir)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        restore_trainables(self.model, resume_from_checkpoint)

    def _load_best_model(self):
        restore_trainables(self.model, self.state.best_model_checkpoint)


EVAL_LOSSES = ("eval_loss", "eval_ce_loss", "eval_position_loss")


def write_stage_summary(trainer, stage, metrics, export_final=False):
    if not trainer.is_world_process_zero():
        return
    state = trainer.state
    history = [{k: entry.get(k) for k in ("step", "epoch", *EVAL_LOSSES)}
               for entry in state.log_history if "eval_loss" in entry]
    checkpoint = state.best_model_checkpoint
    best = next((r for r in reversed(history)
                 if checkpoint and Path(checkpoint).name == f"checkpoint-{r['step']}"), {})
    count = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    summary = dict(stage=stage, global_step=state.global_step, best_model_checkpoint=checkpoint,
                   best_metric=state.best_metric, eval_history=history, trainable_params=count,
                   train_runtime=metrics["train_runtime"], train_loss=metrics["train_loss"])
    if export_final:
        selected = next((r for r in reversed(history) if r["step"] == state.global_step), {})
        summary["exported_step"] = state.global_step
    else:
        selected = best
    summary.update({k: selected.get(k) for k in EVAL_LOSSES})
    _publish(Path(trainer.args.output_dir) / f"stage{stage}_summary.json", summary)
    print(f"STAGE{stage}_SUMMARY global_step={state.global_step} trainable_params={count}")
    for entry in history:
        print(" ".join(f"{k}={v}" for k, v in entry.items()))
    print(f"best_model_checkpoint={checkpoint} best_metric={state.best_metric}", flush=True)


def audit_stage1(directory, expected_params=None):
    """Check the exact export schema on CPU without materializing the Qwen weights."""
    root = Path(directory)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
                 "stage1_summary.json", "non_lora_trainables.pt"):
        if not (root / name).is_file() or not (root / name).stat().st_size:
            raise ValueError(f"Missing or empty export file: {name}")
    cfg = ProteinQwen35Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = ProteinQwen35ForCausalLM(cfg)
    expected = {f"{name}.{key}": p.shape for name in model.extra_modules
                for key, p in getattr(model, name).named_parameters()}
    for name in ("embed_tokens.new_rows", "lm_head.new_rows"):
        expected[name] = (5, cfg.hidden_size)
    meta_params = sum(math.prod(shape) for shape in expected.values())
    dims = (cfg.hidden_size, cfg.esm_dim, cfg.adapter_dim, cfg.sam_intermediate, cfg.protein_heads)
    if cfg.architecture_version == "v3":
        expected["region_mask_emb"] = (cfg.hidden_size,)
        meta_params += cfg.hidden_size
    elif cfg.fragment_adapter_arch == "default" and dims == (4096, 2560, 2048, 1280, 8):
        assert meta_params == 313_712_401, f"Unexpected default Stage 1 parameter count: {meta_params}"
    target_params = meta_params if expected_params is None else expected_params

    summary = json.loads((root / "stage1_summary.json").read_bytes())
    step, best = summary.get("global_step"), summary.get("best_model_checkpoint")
    if (summary.get("stage") != 1 or type(step) is not int or step <= 0
            or not isinstance(best, str) or not best.strip() or summary.get("trainable_params") != target_params):
        raise ValueError("Invalid Stage 1 summary")
    for key in EVAL_LOSSES:
        value = summary.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid {key}: {value}")

    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ids = list(range(cfg.orig_vocab_size, cfg.orig_vocab_size + 5))
    if (len(tok) != cfg.vocab_size or cfg.vocab_size != ids[-1] + 1
            or tok.convert_tokens_to_ids(SPECIAL_TOKENS) != ids
            or [getattr(cfg, token.strip("<>") + "_id", None) for token in SPECIAL_TOKENS] != ids):
        raise ValueError("Stage 1 tokenizer/config mismatch")

    state = torch.load(root / "non_lora_trainables.pt", map_location="cpu", weights_only=True)
    if state.keys() != expected.keys():
        raise ValueError(f"Unexpected or missing Stage 1 keys: {sorted(state.keys() ^ expected.keys())}")
    count = 0
    for key, shape in expected.items():
        value = state[key]
        if (not torch.is_tensor(value) or value.shape != shape
                or value.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError(f"Invalid tensor: {key}, expected shape {shape} and bf16/fp32 dtype")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite tensor: {key}")
        count += value.numel()
    if count != target_params:
        raise ValueError(f"Stage 1 trainable parameters: {count}, expected {target_params}")
    if cfg.architecture_version == "v3":
        print("architecture_version=v3 trainable_params", count, flush=True)
        return summary
    weight = state["fragment_adapter.out_layer_norm.weight"].float()
    print(f"fragment_adapter_arch={cfg.fragment_adapter_arch} out_layer_norm.weight "
          f"mean={weight.mean().item():.6f} l2={weight.norm().item():.6f}", flush=True)
    return summary


def log_task_shares(rows, weights):
    totals = dict.fromkeys(TASKS, 0.)
    for row, weight in zip(rows, weights, strict=True):
        totals[row["task"]] += weight
    total = sum(totals.values())
    print("effective_task_shares", *(f"{task}={value / total:.6%}" for task, value in totals.items()),
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, type=int, choices=(1, 2))
    p.add_argument("--model-path", default=default_qwen_path(), type=Path)
    p.add_argument("--data-dir", default=default_data_dir(), type=Path)
    p.add_argument("--feature-store", required=True)
    p.add_argument("--stage0", type=Path, help="Stage 0 best.pt")
    p.add_argument("--stage1", type=Path, help="Stage 1 export directory")
    p.add_argument("--architecture-version", choices=("v2", "v3"))
    p.add_argument("--dataset-version", choices=("v2", "v3"), help="defaults to the model version (v2 for a fresh run)")
    p.add_argument("--max-discovery-targets", type=int, default=0)
    p.add_argument("--ligand-freq-weighting", action="store_true")
    p.add_argument("--lr-scheduler", choices=("cosine", "cosine_min_lr", "wsd"), default="cosine")
    p.add_argument("--min-lr-ratio", type=float, default=.10)
    p.add_argument("--wsd-warmup-ratio", type=float, default=.05)
    p.add_argument("--wsd-stable-ratio", type=float, default=.75)
    p.add_argument("--save-plateau-checkpoint", action="store_true")
    p.add_argument("--activation-checkpointing", choices=("full", "selective", "off"), default="full")
    p.add_argument("--no-load-best-at-end", action="store_true")
    p.add_argument("--fragment-adapter-arch", choices=FRAGMENT_ADAPTER_ARCHS, default="default",
                   help="Stage 1 architecture (resume and Stage 2 inherit the saved config)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--sam-lr", type=float)
    p.add_argument("--epochs", type=float, help="default: 1 for Stage 1, 3 for Stage 2")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--position-loss-weight", type=float)
    p.add_argument("--disjoint-mask-repulsion", type=float, default=0.0)
    p.add_argument("--referring-weight", type=float, default=1.0)
    p.add_argument("--grounding-weight", type=float, default=1.0)
    p.add_argument("--discovery-weight", type=float, default=1.0)
    p.add_argument("--ligand-boost", type=float, default=1.0)
    p.add_argument("--hard-neg-boost", type=float, default=1.0)
    p.add_argument("--easy-neg-boost", type=float, default=1.0)
    p.add_argument("--discovery-complex-boost", type=float, default=1.0)
    p.add_argument("--max-sample-weight", type=float, default=0.0)
    p.add_argument("--length-bucket-mult", type=int, default=32, help="global batches per bucket (0 disables)")
    p.add_argument("--balanced-sampling", action="store_true",
                   help="upweight short and discontinuous sites in training (with replacement)")
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--save-steps", type=int, default=0, help="checkpoint interval (0 follows evaluation)")
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--save-eval-milestones", action="store_true",
                   help="save inference weights at each evaluation outside checkpoint rotation")
    p.add_argument("--resume", nargs="?", const=True, help="checkpoint directory or latest")
    p.add_argument("--deepspeed", default=str(REPO_ROOT / "scripts/zero2_gpu_only.json"),
                   help="ZeRO-2 config or 'none' for plain Trainer")
    p.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.max_discovery_targets < 0 or not 0 <= a.min_lr_ratio <= 1:
        p.error("invalid discovery limit or minimum LR")
    plateau = a.wsd_warmup_ratio + a.wsd_stable_ratio
    if not 0 <= a.wsd_warmup_ratio <= plateau < 1:
        p.error("invalid WSD intervals")
    if a.epochs is None:
        a.epochs = 1.0 if a.stage == 1 else 3.0
    for key in ("epochs", "lora_r", "lora_alpha", "position_loss_weight", "referring_weight",
                "grounding_weight", "discovery_weight", "ligand_boost", "hard_neg_boost",
                "easy_neg_boost", "discovery_complex_boost"):
        value = getattr(a, key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            p.error(f"--{key.replace('_', '-')} must be finite and positive")
    for key in ("weight_decay", "disjoint_mask_repulsion", "max_sample_weight"):
        value = getattr(a, key)
        if not math.isfinite(value) or value < 0:
            p.error(f"--{key.replace('_', '-')} must be finite and non-negative")
    if not 0 <= a.lora_dropout < 1:
        p.error("--lora-dropout must be in [0, 1)")
    if a.length_bucket_mult < 0:
        p.error("--length-bucket-mult must be non-negative")
    if a.save_steps < 0:
        p.error("--save-steps must be non-negative")
    if a.save_total_limit < 1:
        p.error("--save-total-limit must be positive")
    world = distributed_world_size()
    resume_ckpt = resolve_resume_checkpoint(a.resume, a.output_dir)
    if resume_ckpt and (Path(resume_ckpt) / "schedule.json").is_file():
        saved = json.loads((Path(resume_ckpt) / "schedule.json").read_bytes())
        (a.lr_scheduler, a.min_lr_ratio, a.wsd_warmup_ratio, a.wsd_stable_ratio) = saved["schedule"]
        plateau = a.wsd_warmup_ratio + a.wsd_stable_ratio
    if resume_ckpt is None and not (a.stage0 if a.stage == 1 else a.stage1):
        p.error(f"no valid checkpoint: provide --stage{a.stage - 1} to initialize stage {a.stage}")
    if a.save_plateau_checkpoint and (a.lr_scheduler != "wsd" or not plateau):
        p.error("--save-plateau-checkpoint requires WSD with a nonempty plateau")
    arch = resolve_fragment_adapter_arch(a.stage, a.fragment_adapter_arch, a.stage1, resume_ckpt)
    source = resume_ckpt or (a.stage1 if a.stage == 2 else None)
    version = a.architecture_version or "v2"
    if source:
        saved_version = ProteinQwen35Config.from_pretrained(source, local_files_only=True).architecture_version
        if a.architecture_version and saved_version != version:
            p.error("architecture conflicts with the saved model")
        version = saved_version
    a.dataset_version = a.dataset_version or version
    if version != a.dataset_version:
        p.error(f"{version} requires --dataset-version {version}")
    set_seed(a.seed)
    # DeepSpeed ZeRO-2 flat BF16 parameter buffers do not 16-byte-align individual tensors;
    # splitting 2D/1D groups for weight_decay shifts MultiheadAttention weights/biases onto
    # addresses that crash PyTorch eval-only _native_multi_head_attention fast path on CUDA.
    torch.backends.mha.set_fastpath_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(a.model_path, tok, fragment_adapter_arch=arch,
                                                              architecture_version=version)
    if resume_ckpt is None:
        if a.stage == 1:
            sam_cls = ProteinSAMV3 if version == "v3" else ProteinSAMV2
            model.protein_sam.load_state_dict(sam_cls.load_model(a.stage0).state_dict())
        else:
            restore_trainables(model, a.stage1)
    if a.position_loss_weight is not None:
        model.config.position_loss_weight = a.position_loss_weight
    model.config.disjoint_mask_repulsion = a.disjoint_mask_repulsion
    model = configure_stage(model, a.stage, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
                            lora_dropout=a.lora_dropout)
    train, val = [SwissProtV2Dataset(tok, split, a.data_dir, a.feature_store, max_seq_len=a.max_seq_len,
                                       dataset_version=a.dataset_version, max_discovery_targets=a.max_discovery_targets)
                  for split in ("train", "val")]
    train_rows = getattr(train, "rows", train)
    sample_weights = compute_sample_weights(
        train_rows, balanced_sampling=a.balanced_sampling,
        task_weights={task: getattr(a, task + "_weight") for task in TASKS},
        ligand_boost=a.ligand_boost, hard_neg_boost=a.hard_neg_boost, easy_neg_boost=a.easy_neg_boost,
        discovery_complex_boost=a.discovery_complex_boost, max_weight=a.max_sample_weight,
        ligand_freq_weighting=a.ligand_freq_weighting)
    if sample_weights is not None and int(os.environ.get("RANK", "0")) == 0:
        log_task_shares(train_rows, sample_weights)
        if a.ligand_freq_weighting:
            print("ligand_bands", json.dumps(ligand_weight_report(train_rows, sample_weights)), flush=True)
    eval_steps, save_steps = compute_eval_and_save_steps(
        len(train), a.batch_size, a.grad_accum, world, a.max_steps, a.save_steps)
    # Transformers 5.24.1 requires this direction of divisibility for automatic reload.
    hf_load_best = not a.no_load_best_at_end and (save_steps % eval_steps == 0)
    if version == "v3":
        # Keep evaluations independent of wall-clock driven checkpoint cadence.
        eval_steps = compute_eval_save_steps(len(train), a.batch_size, a.grad_accum, world, a.max_steps)
        hf_load_best = False
    args = TrainingArguments(
        output_dir=a.output_dir, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        dataloader_num_workers=a.workers, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, weight_decay=a.weight_decay, warmup_steps=.06, lr_scheduler_type="cosine",
        bf16=True, activation_checkpointing=a.activation_checkpointing != "off",
        activation_checkpointing_kwargs=activation_options(a.activation_checkpointing),
        remove_unused_columns=False, label_names=["labels"], prediction_loss_only=True,
        ddp_find_unused_parameters=False, average_tokens_across_devices=False, seed=a.seed,
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=save_steps,
        load_best_model_at_end=hf_load_best, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=a.save_total_limit, logging_steps=10, report_to="none", local_rank=a.local_rank,
        deepspeed=None if a.deepspeed.lower() == "none" else a.deepspeed)
    callbacks = [EvalMilestoneCallback(tok)] if a.save_eval_milestones else []
    if version == "v3":
        callbacks.append(SaveOnEvaluation())
    if not a.no_load_best_at_end:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=a.patience))
    if a.save_plateau_checkpoint:
        callbacks.append(PlateauCheckpoint(plateau))
    trainer = FragTrainer(model=model, args=args, processing_class=tok, balanced_sampling=a.balanced_sampling,
                          length_bucket_mult=a.length_bucket_mult, sample_weights=sample_weights,
                          train_dataset=train, eval_dataset=val, data_collator=SwissProtV2Collator(tok),
                          sam_lr=a.sam_lr if a.sam_lr is not None else (1e-5 if a.stage == 1 else a.lr),
                          schedule=a.lr_scheduler, minimum=a.min_lr_ratio, warmup=a.wsd_warmup_ratio,
                          stable=a.wsd_stable_ratio, callbacks=callbacks)
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if not a.no_load_best_at_end and not args.load_best_model_at_end and trainer.state.best_model_checkpoint is not None:
        trainer._load_best_model()
    trainer.save_model(a.output_dir)
    write_stage_summary(trainer, a.stage, result.metrics, export_final=a.no_load_best_at_end)


if __name__ == "__main__":
    main()
