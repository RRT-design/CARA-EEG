<h1 align="center">Coordinating Source Models for Motor Imagery Decoding with Limited Calibration</h1>

<p align="center">Ziang Chen, Yuqi Wang, Tong Lian, Yutong He, Zhenxuan Wu, Yuqi Liu, and Xuanwu Wang</p>

<p align="center">
  <a href="paper/CARA.pdf">Paper</a> ·
  <a href="work/research/exp4.py">Code</a> ·
  <a href="REPRODUCE.md">Reproduction</a> ·
  <a href="results/accuracy_by_condition.csv">Results CSV</a>
</p>

CARA (calibration-anchored residual aggregation) uses a few labeled trials from a new user to correct classifiers trained on previous users. It scores the corrected classifiers and combines them into one linear decoder for later trials.

[![CARA pipeline with shared residual correction, risk adjustment, and anchored model fusion](figures/fig1-method.png)](paper/fig1_method_fixed.pdf)

*Fig. 1. CARA pipeline at 10 calibration trials per class.*

## Quick start

Use Python 3.13 in a [virtual environment](REPRODUCE.md#reproduce-cara). From the repository root, run the synthetic demo:

```bash
python -m pip install -r requirements.txt
python work/research/demo.py
```

The demo prints the weights assigned to the pooled model, individual source models, and zero prior. To reproduce a benchmark run, [download and preprocess BCI IV 2a and 2b](REPRODUCE.md#download-and-preprocess-bci-iv-2a-and-2b), then run the [held-out-user example](REPRODUCE.md#replay-one-held-out-user).

## Results

We compare CARA with ten baselines at 5, 10, and 20 labeled trials per class. The three protocols cover fresh-session calibration, calibration reuse on the same test trials, and cross-dataset transfer. Click a figure to open the corresponding vector PDF.

[![Accuracy by user and calibration budget, method ranks, and paired comparisons](figures/fig2-performance.png)](paper/fig2_performance.pdf)

*Fig. 2. Decoding accuracy across users, calibration budgets, and evaluation protocols.*

[![Fresh versus reused calibration, CPU calibration time, and cross-dataset transfer accuracy](figures/fig3-calibration-and-transfer.png)](paper/fig4_freshness.pdf)

*Fig. 3. Calibration reuse, runtime, and cross-dataset transfer.*

[![Source weights, effects of averaging settings, scalp coefficient maps, and ablations](figures/fig4-model-analysis.png)](paper/fig3_mechanism.pdf)

*Fig. 4. Source weights, spatial patterns, and component ablations.*

## Citation

```bibtex
@unpublished{chen_cara,
  title  = {Coordinating Source Models for Motor Imagery Decoding with Limited Calibration},
  author = {Chen, Ziang and Wang, Yuqi and Lian, Tong and He, Yutong and
            Wu, Zhenxuan and Liu, Yuqi and Wang, Xuanwu},
  note   = {Manuscript},
  url    = {https://github.com/RRT-design/CARA-EEG}
}
```
