"""Extract Tables I–II and draw a summary chart from the reported values."""

import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROTOCOLS = {
    "fresh": ("Fresh session", ("2a", "2b")),
    "reuse": ("Calibration reuse", ("2a", "2b")),
    "cross": ("Cross-dataset transfer", ("2a to 2b", "2b to 2a")),
}
METHODS = {"CSP-LDA", "FBCSP", "MDM", "TSLDA", "EA-CSP-LDA", "RA-MDM",
           "RPA", "MDWM", "wTL", "EEGNet", "CARA"}


def extract_rows():
    def read_table(file, method_col):
        for line in (ROOT / "paper" / file).read_text(encoding="utf-8").splitlines():
            cells = line.rstrip("\\").split("&")
            if len(cells) < 14:
                continue
            method = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cells[method_col]).strip()
            if method in METHODS:
                values = [float(re.search(r"\d+\.\d+", cell).group()) for cell in cells[method_col + 1:]]
                yield method, values

    rows = []
    averages = {name: {} for name in PROTOCOLS}

    def save(protocol, method, values, average):
        for index, accuracy in enumerate(values):
            rows.append([protocol, PROTOCOLS[protocol][1][index // 3],
                         (5, 10, 20)[index % 3], method, accuracy])
        averages[protocol][method] = average

    for method, values in read_table("table_main.tex", 1):
        save("fresh", method, values[:3] + values[5:8], values[10])
    for method, values in read_table("table_reuse.tex", 0):
        save("reuse", method, values[:6], values[6])
        save("cross", method, values[7:13], values[13])
    assert len(rows) == len({tuple(row[:4]) for row in rows}) == 198
    assert all(set(per_method) == METHODS for per_method in averages.values())
    return rows, averages


def draw(averages):
    ink, accent, muted = "#152d40", "#067969", "#4a657a"
    fig, ax = plt.subplots(figsize=(9.6, 3.8), facecolor="#f4f8fa")
    ax.set_facecolor("#f4f8fa")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.53, 2.56)
    for index, (key, (label, _)) in enumerate(PROTOCOLS.items()):
        y = 2 - index
        stats = averages[key]
        baseline = max(METHODS - {"CARA"}, key=lambda name: stats[name])
        a, b = stats["CARA"], stats[baseline]
        ax.barh(y + 0.13, a, height=0.19, color=accent, zorder=3)
        ax.barh(y - 0.13, b, height=0.19, color="#9bb0bf", zorder=3)
        ax.text(a + 1.45, y + 0.13, f"{a:.2f}%  CARA", va="center",
                color=accent, fontsize=11, fontweight="bold")
        ax.text(b + 1.45, y - 0.13, f"{b:.2f}%  {baseline}", va="center", color=ink, fontsize=11)
    ax.set_yticks([2, 1, 0], [label for label, _ in PROTOCOLS.values()], color=ink, fontsize=11)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=muted, fontsize=9)
    ax.tick_params(axis="both", length=0, pad=10)
    ax.grid(axis="x", color="#dde6ec")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.04, 0.92, "Mean accuracy across three calibration protocols",
             color=ink, weight="bold", fontsize=18)
    fig.text(0.04, 0.84, "BCI Competition IV 2a and 2b · Best baseline shown for each protocol",
             color=muted, fontsize=10)
    fig.subplots_adjust(left=0.225, right=0.97, bottom=0.17, top=0.77)
    output = ROOT / "outputs" / "results-overview.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=155, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    rows, averages = extract_rows()
    with (ROOT / "results" / "accuracy_by_condition.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["protocol", "dataset_or_direction", "trials_per_class", "method", "mean_accuracy_pct"])
        writer.writerows(rows)
    draw(averages)
