"""CLI entry point for Paper 9: Edge Compression-Latency-Security Trade-off."""
from __future__ import annotations

import argparse
from pathlib import Path

from paper_9_token_pruning_tradeoff.core.config import load_config
from paper_9_token_pruning_tradeoff.experiments.pipeline import run_paper9_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paper 9 Edge Compression-Latency-Security Trade-off")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--num-samples", type=int, default=None, help="Override number of samples")
    parser.add_argument("--cohort-size", type=int, default=None, help="Alias for --num-samples")
    parser.add_argument("--pgd-steps", type=int, default=None, help="Override PGD steps")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--dataset-type", type=str, choices=["coco", "synthetic"], default="synthetic")
    parser.add_argument("--data-root", type=str, default=None, help="Path to COCO data root")
    parser.add_argument("--tiny-offline", action="store_true", help="Use tiny offline models for smoke test")
    args = parser.parse_args()

    overrides = {}
    if args.output_dir:
        overrides["output_dir"] = Path(args.output_dir)
    if args.num_samples is not None:
        overrides["num_samples"] = args.num_samples
    elif args.cohort_size is not None:
        overrides["num_samples"] = args.cohort_size
    if args.pgd_steps is not None:
        overrides["steps"] = args.pgd_steps
    if args.seed is not None:
        overrides["seed"] = args.seed

    cfg = load_config(config_path=args.config, overrides=overrides)
    run_paper9_pipeline(
        cfg,
        offline_tiny=bool(args.tiny_offline),
        device_str=args.device,
        dataset_type=args.dataset_type,
        data_root=args.data_root,
    )


if __name__ == "__main__":
    main()
