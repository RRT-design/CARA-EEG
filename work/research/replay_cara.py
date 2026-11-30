"""Replay the frozen four-view CARA settings on held-out BCI IV users."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cara2 import calibration_statistics, coordinate
from exp4 import BankN, Views, cases_v, prepare, rec, sub
from pilot import ROOT
from published import metrics, support


def replay(dataset, targets, budgets):
    views = Views("spec")
    training = {user: rec(dataset, user, "T", views) for user in range(1, 10)}
    rows = []
    for target in targets:
        path = ROOT / "results" / "cara4_v1" / dataset / f"subject_{target:02d}_selection.json"
        settings = json.loads(path.read_text(encoding="utf-8"))
        others = [user for user in training if user != target]
        filters, domains, dimensions = prepare(training, others, views)
        banks = {}
        for case in cases_v(dataset, target, views):
            test = case["test"]
            for protocol, pool in (("fresh", case["pool"]), ("reuse", training[target])):
                for budget in budgets:
                    calibration = sub(pool, support(pool["y"], budget))
                    ref = views.ref(calibration)
                    x_cal = views(calibration, ref, filters)
                    x_test = views(test, ref, filters)
                    scores = []
                    for alpha, reg, gamma, tau, omega, zeta, xi in settings[str(budget)]:
                        key = (alpha, omega, zeta, xi)
                        if key not in banks:
                            banks[key] = BankN(domains, alpha, dimensions, [1.0, omega, zeta, xi])
                        bank = banks[key]
                        models, y, fitted, h = calibration_statistics(bank, x_cal, calibration["y"], reg)
                        classifier, _ = coordinate(models, y, fitted, h, tau, gamma)
                        scores.append((bank.transform(x_test) @ classifier).astype(np.float32))
                    pred = np.mean(scores, axis=0).argmax(axis=1)
                    rows.append(dict(dataset=dataset, target=target, session=case["session"],
                                     protocol=protocol, q=budget, **metrics(test["y"], pred)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["A", "B"], help="A = BCI IV 2a, B = BCI IV 2b")
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 10), default=[1])
    parser.add_argument("--budgets", type=int, nargs="+", choices=[5, 10, 20], default=[10])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (ROOT / "cache" / f"{args.dataset}01T.npz").is_file():
        parser.error("Run download_data.py and preprocess.py first.")
    with threadpool_limits(limits=2):
        frame = replay(args.dataset, args.subjects, args.budgets)
    print(frame.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
