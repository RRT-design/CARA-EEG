# Coordinating Source Models for Motor Imagery Decoding with Limited Calibration

Ziang Chen, Yuqi Wang, Tong Lian, Yutong He, Zhenxuan Wu, Yuqi Liu, and Xuanwu Wang

[Paper PDF](paper/CARA.pdf) · [Reproduction guide](REPRODUCE.md) · [Accuracy tables](results/accuracy_by_condition.csv)

## Method

CARA adapts each source classifier using a few labeled trials from a new user, scores the adapted models, and combines them into one linear decoder.

[![CARA pipeline with shared residual correction, risk adjustment, and anchored model fusion](figures/fig1-method.png)](paper/fig1_method_fixed.pdf)

**Figure 1.** CARA pipeline and an example at 10 calibration trials per class.

## Results

We compare CARA with ten baselines on BCI Competition IV 2a and 2b using 5, 10, and 20 labeled trials per class. The figures are from the paper. Select any figure to open its vector PDF.

[![Accuracy by user and calibration budget, method ranks, and paired comparisons](figures/fig2-performance.png)](paper/fig2_performance.pdf)

**Figure 2.** Decoding accuracy across users, calibration budgets, and evaluation protocols.

[![Fresh versus reused calibration, CPU calibration time, and cross-dataset transfer accuracy](figures/fig3-calibration-and-transfer.png)](paper/fig4_freshness.pdf)

**Figure 3.** Calibration reuse, runtime, and cross-dataset transfer.

[![Source weights, effects of averaging settings, scalp coefficient maps, and ablations](figures/fig4-model-analysis.png)](paper/fig3_mechanism.pdf)

**Figure 4.** Source weights, spatial patterns, and component ablations.

## Reproduction

The [reproduction guide](REPRODUCE.md) starts with an example that runs without EEG and then describes the benchmark runs. The [experiment code](work/research/) includes preprocessing and baseline scripts. Download the recordings from the [BNCI dataset catalog](https://bnci-horizon-2020.eu/database/data-sets).
