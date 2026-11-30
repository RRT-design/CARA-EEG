"""Build the three-channel 2a covariances needed for cross-dataset transfer."""

from cross_dataset import three_record


if __name__ == "__main__":
    for subject in range(1, 10):
        for split in ("T", "E"):
            three_record("A", subject, split)
    print("Prepared all 18 three-channel BCI IV 2a recordings.")
