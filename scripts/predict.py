"""Write a path,sentence submission CSV: python scripts/predict.py --config <cfg>.yaml"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from thai_asr.config import load_config
from thai_asr.inference import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="tiny random model + synthetic audio on CPU"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            out = predict(cfg, dry_run=True, output_csv=Path(tmp) / "submission.csv")
            print(f"dry run wrote {out} (temporary)")
        return
    print(f"wrote {predict(cfg)}")


if __name__ == "__main__":
    main()
