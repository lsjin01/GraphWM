#!/usr/bin/env python3
"""Fair GR00T PrepareCoffee baseline/oracle-current-graph feasibility training."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from transformers import TrainingArguments

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.experiment.runner import TrainRunner
from gr00t.model.gr00t_n1 import GR00T_N1_5

from graph_world_model.groot_oracle_graph import (
    GR00T_N1_5_OracleGraph,
    GraphResidualFusion,
    ObservationConditionedActionResidual,
    LoRALinear,
    inject_action_head_lora,
    build_oracle_graph_encoder,
    OracleGraphDatasetMixin,
)


class DecodedVideoCacheMixin:
    """Read exact RGB frames from per-episode mmap files instead of decoding MP4."""

    def configure_decoded_cache(self, cache_root: Path) -> None:
        self._decoded_cache_root = Path(cache_root)
        self._decoded_arrays: dict[Path, np.ndarray] = {}

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        step_indices = self.delta_indices[key] + base_index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), key
        video_path = self.get_video_path(trajectory_id, key.replace("video.", ""))
        cache_path = (
            self._decoded_cache_root / video_path.relative_to(self.dataset_path)
        ).with_suffix(".npy")
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing decoded video cache: {cache_path}")
        frames = self._decoded_arrays.get(cache_path)
        if frames is None:
            frames = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            self._decoded_arrays[cache_path] = frames
        return np.asarray(frames[step_indices])


class CachedLeRobotDataset(DecodedVideoCacheMixin, LeRobotSingleDataset):
    pass


class OracleLeRobotDataset(
    OracleGraphDatasetMixin, DecodedVideoCacheMixin, LeRobotSingleDataset
):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("baseline", "oracle_current"), required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path)
    parser.add_argument("--graph-cache-root", type=Path)
    parser.add_argument("--decoded-cache-root", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU batch size")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--num-graph-tokens", type=int, default=8)
    parser.add_argument(
        "--graph-input-variant",
        choices=(
            "learned_query",
            "typed_nodes",
            "typed_relational",
            "relative_relational",
            "relative_event",
            "symbolic_relational",
            "temporal_delta",
            "active_frontier",
            "dual_stream_gated",
            "robust_relational",
            "hierarchical_multiscale",
        ),
        default="learned_query",
    )
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--graph-fusion-mode", choices=("append", "residual", "action_residual"), default="append")
    parser.add_argument("--action-residual-max-scale", type=float, default=0.1)
    parser.add_argument("--graph-dropout-probability", type=float, default=0.0)
    parser.add_argument("--freeze-base-model", action="store_true")
    parser.add_argument("--save-final-only", action="store_true")
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Run timing/OOM probe without writing a multi-GB final checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config_cls = DATA_CONFIG_MAP["panda_omron"]
    common_dataset = dict(
        dataset_path=args.dataset_path,
        modality_configs=data_config_cls.modality_config(),
        transforms=data_config_cls.transform(),
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        video_backend="opencv",
        filter_key=None,
    )
    if args.condition == "oracle_current":
        if args.graph_root is None or args.graph_cache_root is None:
            raise ValueError("oracle_current requires --graph-root and --graph-cache-root")
        dataset = OracleLeRobotDataset(**common_dataset)
        dataset.configure_oracle_graphs(
            args.graph_root,
            args.graph_cache_root,
            temporal_offset=5 if args.graph_input_variant in {"temporal_delta", "relative_event"} else 0,
        )
        model_cls = GR00T_N1_5_OracleGraph
    else:
        dataset = CachedLeRobotDataset(**common_dataset)
        model_cls = GR00T_N1_5
    dataset.configure_decoded_cache(args.decoded_cache_root)

    model = model_cls.from_pretrained(
        str(args.base_model_path),
        tune_llm=False,
        tune_visual=False,
        tune_projector=True,
        tune_diffusion_model=True,
    )
    if args.condition == "oracle_current":
        # Hugging Face's low-memory checkpoint loader can leave parameters that
        # are absent from the base checkpoint backed by uninitialized storage.
        # Recreate every graph-only module explicitly and deterministically.
        torch.manual_seed(args.seed)
        model.graph_encoder = build_oracle_graph_encoder(
            variant=args.graph_input_variant, output_dim=2048, hidden_size=512,
            num_graph_tokens=args.num_graph_tokens,
        )
        model.graph_fusion = (
            GraphResidualFusion(2048, dropout_probability=args.graph_dropout_probability)
            if args.graph_fusion_mode == "residual" else None
        )
        if args.graph_fusion_mode == "action_residual":
            model.action_head.graph_action_residual = ObservationConditionedActionResidual(
                feature_dim=2048, action_dim=model.action_head.config.action_dim,
                max_scale=args.action_residual_max_scale,
            )
        lora_targets = (
            inject_action_head_lora(
                model.action_head, rank=args.lora_rank, alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            ) if args.lora_rank > 0 else []
        )
        if args.graph_fusion_mode in {"residual", "action_residual"} and hasattr(model.graph_encoder, "output_gate_enabled"):
            model.graph_encoder.output_gate_enabled = False
        model.config.oracle_graph_cfg = {
            "graph_input_variant": args.graph_input_variant,
            "hidden_size": 512, "num_graph_tokens": model.graph_encoder.num_graph_tokens,
            "output_dim": 2048, "graph_fusion_mode": args.graph_fusion_mode,
            "graph_dropout_probability": args.graph_dropout_probability,
            "action_residual_max_scale": args.action_residual_max_scale,
            "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout, "lora_scope": "action_head_attention",
        }
        if args.freeze_base_model:
            model.requires_grad_(False)
            model.graph_encoder.requires_grad_(True)
            if hasattr(model.action_head, "graph_action_residual"):
                model.action_head.graph_action_residual.requires_grad_(True)
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_A.requires_grad_(True)
                    module.lora_B.requires_grad_(True)
            if model.graph_fusion is not None:
                model.graph_fusion.requires_grad_(True)
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if args.freeze_base_model:
        original_model_train = model.train

        def _train_adapters_with_frozen_base(module, mode: bool = True):
            original_model_train(mode)
            if mode:
                module.backbone.eval()
                module.action_head.eval()
                module.graph_encoder.train(True)
                if module.graph_fusion is not None:
                    module.graph_fusion.train(True)
                if hasattr(module.action_head, "graph_action_residual"):
                    module.action_head.graph_action_residual.train(True)
                for child in module.modules():
                    if isinstance(child, LoRALinear):
                        child.train(True)
            return module

        model.train = MethodType(_train_adapters_with_frozen_base, model)
    action_horizon = len(data_config_cls.action_indices)
    if action_horizon != model.action_head.config.action_horizon:
        raise RuntimeError(
            f"Checkpoint action horizon {model.action_head.config.action_horizon} "
            f"does not match PandaOmron data horizon {action_horizon}"
        )

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    graph_params = (
        sum(parameter.numel() for parameter in model.graph_encoder.parameters())
        if args.condition == "oracle_current"
        else 0
    )
    effective_graph_tokens = (
        model.graph_encoder.num_graph_tokens if args.condition == "oracle_current" else 0
    )
    print(
        f"FAIR_CONFIG condition={args.condition} seed={args.seed} "
        f"total_params={total:,} trainable_params={trainable:,} graph_params={graph_params:,} "
        f"dataset_frames={len(dataset):,} graph_tokens={effective_graph_tokens} "
        f"graph_input_variant={args.graph_input_variant if args.condition == 'oracle_current' else 'none'} "
        f"graph_fusion_mode={args.graph_fusion_mode} graph_dropout={args.graph_dropout_probability} "
        f"freeze_base_model={args.freeze_base_model}"
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name=args.output_dir.name,
        remove_unused_columns=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=args.learning_rate,
        weight_decay=1e-5,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        max_steps=args.max_steps,
        save_strategy="no" if (args.benchmark_only or args.save_final_only) else "steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="tensorboard",
        seed=args.seed,
        data_seed=args.seed,
        do_eval=False,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=100,
    )
    runner = TrainRunner(
        train_dataset=dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=False,
    )
    # GR00T's action head uses re-entrant autograd while a fixed subset of
    # parameters can be unused. DDP static_graph supports both; ordinary
    # find_unused_parameters either fails on iteration 2 or marks a parameter
    # ready twice.
    original_wrap_model = runner.trainer._wrap_model

    def _wrap_model_static_graph(trainer, *wrap_args, **wrap_kwargs):
        wrapped = original_wrap_model(*wrap_args, **wrap_kwargs)
        if trainer.accelerator.ddp_handler is not None:
            trainer.accelerator.ddp_handler.static_graph = True
        return wrapped

    runner.trainer._wrap_model = MethodType(_wrap_model_static_graph, runner.trainer)
    try:
        if args.benchmark_only:
            runner.trainer.train()
        else:
            runner.train()
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
