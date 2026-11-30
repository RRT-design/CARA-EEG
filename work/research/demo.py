"""Exercise the CARA correction and weighting on synthetic feature vectors."""

import numpy as np

from cara2 import calibration_statistics, coordinate
from exp4 import BankN


def main():
    rng = np.random.default_rng(7)

    def sample(count, shift):
        y = np.tile([0, 1], count // 2)
        x = rng.normal(size=(count, 8))
        x[:, 0] += 1.8 * (2 * y - 1) + shift
        return x, y

    sources = [sample(40, shift) for shift in (-0.6, 0.4, 1.0)]
    x_cal, y_cal = sample(10, 0.8)
    x_test, y_test = sample(80, 0.8)
    bank = BankN(sources, alpha=0.01, dims=[8], gains=[1.0])
    models, labels, fitted, leverage = calibration_statistics(bank, x_cal, y_cal, 0.1)
    classifier, weights = coordinate(models, labels, fitted, leverage, tau=0.5, gamma=0.01)
    prediction = (bank.transform(x_test) @ classifier).argmax(axis=1)
    print("Synthetic feature example (5 calibration trials per class)")
    print("Weights (pooled, 3 sources, zero):", np.round(weights, 3))
    print("First prediction:", prediction[0])
    print(f"Synthetic test accuracy: {np.mean(prediction == y_test):.1%}")


if __name__ == "__main__":
    main()
