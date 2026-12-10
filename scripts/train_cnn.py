"""Train a CNN baseline on one split fold.

Usage:
    python scripts/train_cnn.py --config configs/cnn/base.yaml \
        split.scheme=lot split.fold=0 loss.name=focal seed=1
"""

from __future__ import annotations

import argparse
import logging

from reliable_adc.config import load_config
from reliable_adc.training.train import train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
