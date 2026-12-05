"""Fine-tune Whisper: python scripts/train.py --config configs/pathumma_full_ft.yaml"""

from __future__ import annotations

import argparse
import tempfile

from thai_asr.config import load_config
from thai_asr.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="tiny random model + synthetic audio, 2 CPU steps"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            final = train(cfg, dry_run=True, output_dir=tmp)
            print(f"dry run finished, model saved to {final} (temporary)")
        return
    print(f"saved to {train(cfg)}")


if __name__ == "__main__":
    main()
