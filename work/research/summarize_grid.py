"""Aggregate locally generated exp4.py grid scores into held-out metrics."""

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from published import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_dir", type=Path, help="Directory of grid files produced by your run")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.grid_dir.glob("t[1-9].pkl"))
    if not paths:
        parser.error(f"No target grid files in {args.grid_dir}")
    rows = []
    for path in paths:
        with path.open("rb") as handle:
            run = pickle.load(handle)
        for (protocol, session, budget), scores in run["test"].items():
            validation = run["sel"][budget]
            ranked = sorted(validation, key=lambda cfg: (-round(validation[cfg], 12), -cfg[3], cfg))
            pred = np.mean([scores[cfg] for cfg in ranked[:20]], axis=0).argmax(axis=1)
            rows.append(dict(target=int(path.stem[1:]), protocol=protocol, session=session,
                             q=budget, **metrics(run["y"][session], pred)))
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
