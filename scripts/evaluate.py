"""Dev-set WER/CER: python scripts/evaluate.py --config configs/pathumma_full_ft.yaml"""

from __future__ import annotations

import argparse
from pathlib import Path

from thai_asr.config import load_config
from thai_asr.inference import evaluate, save_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="tiny random model + synthetic audio on CPU"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    metrics = evaluate(cfg, dry_run=args.dry_run)
    print(" ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    if not args.dry_run:
        path = Path(cfg["evaluation"]["checkpoint"]).parent / "dev_metrics.json"
        save_metrics(metrics, path)
        print(f"metrics written to {path}")


if __name__ == "__main__":
    main()
