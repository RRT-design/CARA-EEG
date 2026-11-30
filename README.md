# CARA · Calibrate a motor imagery decoder with a few trials

**Coordinating Source Models for Motor Imagery Decoding with Limited Calibration**

CARA helps calibrate an EEG decoder for a new user with **5, 10, or 20 labeled trials per class**. It adapts models trained on previous users using those few trials, checks how useful the adapted models are, then combines them into one linear classifier.

[Read the paper (PDF)](paper/CARA.pdf) · [Reproduce the experiments](REPRODUCE.md) · [Download the accuracy table](results/accuracy_by_condition.csv)

## How it works

```mermaid
flowchart LR
    S["Previous users<br/>Individual and pooled models"] --> A["1 · Correct each model<br/>with the new user's trials"]
    T["New user<br/>A few labeled EEG trials"] --> A
    A --> B["2 · Score the corrected models<br/>with adjusted calibration residuals"]
    B --> C["3 · Combine them<br/>with weights anchored to the pooled model"]
    C --> D["One linear classifier<br/>for later EEG trials"]
```

The method uses four EEG feature views: tangent-space covariance, filter-bank CSP, delay-embedded covariance, and band power. Settings are selected with source users. The target test trials are reserved for evaluation.

## What the paper reports

![Mean accuracy for CARA versus the strongest baseline by mean accuracy in each protocol. Fresh session 71.21 versus 67.25 percent, calibration reuse 66.83 versus 63.78 percent, and cross-dataset transfer 72.61 versus 71.19 percent.](figures/results-overview.png)

| Evaluation | What changes | CARA | Best baseline |
| --- | --- | ---: | ---: |
| Fresh session | Calibrate on early trials and test on later trials from the same session | **71.21%** | 67.25% (wTL) |
| Calibration reuse | Calibrate on an earlier recording and keep the same test trials | **66.83%** | 63.78% (wTL) |
| Cross-dataset transfer | Train the source models on one dataset and calibrate on the other | **72.61%** | 71.19% (FBCSP) |

Each row averages six dataset or direction × calibration budget conditions from BCI Competition IV 2a and 2b. The within-dataset tasks have different class counts. The cross-dataset protocol uses left/right imagery only. CARA leads in 15 of the 18 individual conditions. All benchmarks in the paper are offline.

The paper reports median CPU calibration updates of **122 ms (2a)** and **11.8 ms (2b)** at 10 trials per class on an Intel Core i9-14900HX with two threads. These timings exclude EEG acquisition.

[Detailed method diagram](paper/fig1_method_fixed.pdf) · [Accuracy by user and budget](paper/fig2_performance.pdf) · [Calibration cost and transfer](paper/fig4_freshness.pdf) · [Model weights and ablations](paper/fig3_mechanism.pdf)

## Run a small example

With Python 3.13, run the core ridge correction and anchored weighting on generated features. This example requires no EEG and prints the learned weights and a prediction.

```bash
python -m pip install -r requirements.txt
python work/research/demo.py
```

To run CARA on real EEG, start with [one held-out BCI IV 2a user](REPRODUCE.md#replay-one-held-out-user). The guide also covers the full grid, baselines, and timing.

| Where | What you will find |
| --- | --- |
| [paper/](paper/) | PDF, LaTeX source, and the tables and figures used to compile it |
| [work/research/](work/research/) | CARA, preprocessing, evaluation, baseline, and timing scripts |
| [work/results/cara4_v1/](work/results/cara4_v1/) | Frozen top-20 settings for each within-dataset target and budget |
| [results/](results/) | Accuracy values extracted from Tables I and II, with protocol and budget labels |

## Citation

Ziang Chen, Yuqi Wang, Tong Lian, Yutong He, Zhenxuan Wu, Yuqi Liu, and Xuanwu Wang. “Coordinating Source Models for Motor Imagery Decoding with Limited Calibration.” Manuscript.

Raw recordings are available from the [BNCI Horizon 2020 dataset catalog](https://bnci-horizon-2020.eu/database/data-sets) under the original dataset terms. The authors have not specified a separate repository license.
