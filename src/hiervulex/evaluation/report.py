"""Tables and figures written to the results directory."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
# colour and dash follow the entity, so a system looks the same in every figure
STYLE = {
    "HierVulEx": ("#257de0", "-"), "CVSS-only": ("#f47230", (0, (1, 1.2))), "CVSS+EPSS (cal.)": ("#00b894", "--"),
    "XGBoost": ("#f2a600", "-."), "SecureBERT-CVE": ("#ee7fac", (0, (5, 1))), "RAG-LLM": ("#008a17", (0, (3, 1, 1, 1))),
    "Single-Agent": ("#6a4ce2", (0, (1, 2.5))), "Flat Multi-Agent": ("#ec4647", (0, (6, 2, 2, 2))),
    "SW-UCB": ("#257de0", "-"), "Static baseline": ("#f47230", (0, (1, 1.2))), "Thompson Sampling": ("#00b894", "--"),
    "Discounted UCB": ("#f2a600", "-."), "DQN policy": ("#ee7fac", (0, (3, 1, 1, 1))),
    "Isolation Forest": ("#257de0", "-"), "Threshold baseline": ("#f47230", (0, (1, 1.2))), "Statistical baseline": ("#00b894", "--"),
    "With integrity check": ("#257de0", "-"), "Without integrity check": ("#f47230", "--"),
    "Analyst (recorded)": ("#666666", "-"), "Static CVSS": ("#f47230", "-"),
}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round", "savefig.bbox": "tight", "pdf.fonttype": 42})


def mean_std(values, digits: int = 3) -> str:
    values = np.asarray(values, dtype=float)
    return f"{np.mean(values):.{digits}f}±{np.std(values, ddof=1):.{digits}f}"


class Report:
    """Writes every table as CSV and LaTeX and every figure as PDF and PNG, with its source data."""

    def __init__(self, cfg, experiment: str) -> None:
        self.directory = cfg.work("results", experiment, "x").parent
        self.directory.mkdir(parents=True, exist_ok=True)

    def table(self, name: str, frame: pd.DataFrame, caption: str) -> None:
        frame.to_csv(self.directory / f"{name}.csv", index=False)
        latex = frame.to_latex(index=False, caption=caption, label=f"tab:{name}", escape=True)
        (self.directory / f"{name}.tex").write_text(latex.replace("±", "$\\pm$"), encoding="utf-8")
        print(f"\n{caption}\n{frame.to_string(index=False)}")

    def raw(self, name: str, frame: pd.DataFrame) -> None:
        frame.to_parquet(self.directory / f"{name}.parquet", index=False)

    def _save(self, name: str, figure, data: pd.DataFrame) -> None:
        data.to_csv(self.directory / f"{name}.csv", index=False)
        figure.savefig(self.directory / f"{name}.pdf")
        figure.savefig(self.directory / f"{name}.png", dpi=300)
        plt.close(figure)

    def roc(self, name: str, labels: np.ndarray, scores: dict[str, np.ndarray]) -> None:
        from sklearn.metrics import roc_auc_score, roc_curve
        figure, axis = plt.subplots(figsize=(4.4, 4.2))
        rows = []
        for system, values in scores.items():
            fpr, tpr, _ = roc_curve(labels, values)
            colour, dash = STYLE[system]
            axis.plot(fpr, tpr, color=colour, linestyle=dash, label=f"{system} ({roc_auc_score(labels, values):.3f})",
                      zorder=3 if system == "HierVulEx" else 2)
            rows.append(pd.DataFrame({"system": system, "fpr": fpr, "tpr": tpr}))
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8)
        axis.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
        axis.legend(loc="lower right", title="AUC-ROC in parentheses", title_fontsize=8)
        self._save(name, figure, pd.concat(rows))

    def lines(self, name: str, x: np.ndarray, series: dict[str, np.ndarray], xlabel: str, ylabel: str,
              marker: tuple[float, str] | None = None, errors: dict[str, np.ndarray] | None = None,
              level: tuple[float, str] | None = None) -> None:
        figure, axis = plt.subplots(figsize=(5.0, 3.2))
        frame = {xlabel: x}
        for label, values in series.items():
            colour, dash = STYLE[label]
            if errors is None:
                axis.plot(x, values, color=colour, linestyle=dash, label=label, linewidth=1.8)
            else:
                axis.errorbar(x, values, yerr=errors[label], color=colour, linestyle=dash, label=label, marker="o",
                              markersize=5, capsize=2, elinewidth=1)
                frame[f"{label} (std)"] = errors[label]
            frame[label] = values
        if marker:
            axis.axvline(marker[0], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
            axis.annotate(marker[1], (marker[0], 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                          textcoords="offset points", color=MUTED, fontsize=8)
        if level:
            axis.axhline(level[0], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
            axis.annotate(level[1], (0, level[0]), xycoords=("axes fraction", "data"), xytext=(4, 3),
                          textcoords="offset points", color=MUTED, fontsize=8)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        if len(series) > 1:
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=min(len(series), 3))
        self._save(name, figure, pd.DataFrame(frame))

    def sensitivity(self, name: str, panels: list[tuple[str, list[float], list[float], list[float], float]]) -> None:
        """One panel per parameter: values, mean F1, standard deviation and the operating point."""
        figure, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.8), sharey=True, squeeze=False)
        rows = []
        for axis, (label, values, mean, std, chosen) in zip(axes[0], panels):
            axis.errorbar(values, mean, yerr=std, color=STYLE["HierVulEx"][0], marker="o", markersize=5, capsize=2, elinewidth=1)
            axis.axvline(chosen, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
            axis.annotate(f"operating point {chosen:g}", (chosen, 0), xycoords=("data", "axes fraction"), xytext=(4, 6),
                          textcoords="offset points", color=MUTED, fontsize=8)
            axis.set(xlabel=label)
            rows.append(pd.DataFrame({"parameter": label, "value": values, "f1": mean, "std": std}))
        axes[0, 0].set_ylabel("F1")
        self._save(name, figure, pd.concat(rows))

    def bars(self, name: str, categories: list[str], series: dict[str, list[int]], ylabel: str) -> None:
        figure, axis = plt.subplots(figsize=(5.4, 3.0))
        width = 0.8 / len(series)
        for i, (label, values) in enumerate(series.items()):
            left = np.arange(len(categories)) - 0.4 + width * (i + 0.5)
            bars = axis.bar(left, values, width * 0.9, color=STYLE[label][0], label=label)
            axis.bar_label(bars, fontsize=7, color=INK, padding=1)
        axis.grid(axis="x", visible=False)
        axis.set_xticks(np.arange(len(categories)), [c.capitalize() for c in categories])
        axis.set_ylabel(ylabel)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=min(len(series), 4))
        self._save(name, figure, pd.DataFrame({"category": categories, **series}))

    def confusion(self, name: str, matrix: pd.DataFrame, xlabel: str, ylabel: str) -> None:
        figure, axis = plt.subplots(figsize=(3.6, 3.4))
        values = matrix.to_numpy()
        ramp = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0d3b70"])
        axis.imshow(values, cmap=ramp, vmin=0)
        for (row, column), value in np.ndenumerate(values):
            axis.text(column, row, str(int(value)), ha="center", va="center",
                      color="white" if value > 0.45 * values.max() else INK)
        axis.set_xticks(range(len(matrix.columns)), [c.capitalize() for c in matrix.columns])
        axis.set_yticks(range(len(matrix.index)), [c.capitalize() for c in matrix.index])
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.grid(False)
        self._save(name, figure, matrix.reset_index())
