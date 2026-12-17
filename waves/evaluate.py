"""Paired Transformer and Conformer evaluation on the synthetic test set."""

import argparse

from . import KS


def run(ks=KS, smoke=False):
    from .trajectory import run as replay

    replay(tuple(dict.fromkeys(ks)), ("test",), smoke)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, nargs="+", choices=KS, default=KS)
    p.add_argument(
        "--smoke", action="store_true", help="Check the first 16 inputs per grid"
    )
    args = p.parse_args()
    run(args.k, args.smoke)
