"""Repeat the game-disjoint VQ32 comparison with a configurable minibatch size."""
from __future__ import annotations

import argparse
from pathlib import Path

from .run import DATA, HERE, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=1024)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--no-test",action="store_true")
    args = parser.parse_args()
    output = args.output_dir or HERE/f"outputs/game_split_batch{args.batch_size}"
    summary = run(output,args.data_dir,dict(batch_size=args.batch_size,epochs=args.epochs),
                  workers=args.workers,evaluate_test=not args.no_test)
    print({key:value for key,value in summary.items() if isinstance(value,(str,int,bool))})


if __name__ == "__main__":
    main()
