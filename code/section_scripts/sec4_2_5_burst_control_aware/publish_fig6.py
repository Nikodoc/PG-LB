"""Render the six-line Fig. 6 in the original 166 by 67 mm monochrome style."""
import csv
import importlib.util
import json
import os
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
EXPERIMENT = OUTPUT.parents[2]
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/revision_reviewer1_fig6_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    spec = importlib.util.spec_from_file_location(
        "paper_figures", EXPERIMENT / "reporting/publish_monochrome.py"
    )
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    publisher.UI_LANGUAGE = "zh"
    publisher.ZH_LABELS.update({"Greedy (CPU)": "Greedy（CPU）", "Greedy (DPU)": "Greedy（DPU）"})

    chinese = "/Applications/Microsoft Word.app/Contents/Resources/DFonts/STZHONGS.ttf"
    english = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
    font_manager.fontManager.addfont(chinese)
    font_manager.fontManager.addfont(english)
    chinese_family = font_manager.FontProperties(fname=chinese).get_name()
    plt.rcParams.update({
        "font.family": ["Times New Roman", chinese_family],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": .2 / 25.4 * 72,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "figure.facecolor": "white",
    })

    with (OUTPUT / "burst_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    method_order = ("Local", "P2C", "Greedy", "UCF-MAS", "P2C-DPU", "Greedy-DPU")
    rows.sort(key=lambda row: method_order.index(row["policy"]))
    names = ("平均端到端时延", "T类业务吞吐量", "关键业务失败率")
    figure, axes = plt.subplots(1, 3, figsize=(166 / 25.4, 67 / 25.4))
    panels = []
    for index, (ax, metric, title) in enumerate(zip(axes, publisher.STANDARD, names)):
        cases, series = publisher.draw(ax, "04_burst", rows, metric, small=True, legend=False)
        ax.set_ylim(top=max(max(line["y"]) for line in series) * 1.06)
        for line in ax.lines:
            line.set_linewidth((.3 if "PG-LB" in line.get_label() else .2) / 25.4 * 72)
            line.set_markersize(3.1)
            line.set_markeredgewidth(.2 / 25.4 * 72)
        ax.grid(False)
        ax.tick_params(direction="in", width=.2 / 25.4 * 72, length=2.5, pad=2)
        ylabel = publisher.ui(metric[1]).replace("平均端到端时延", "平均时延").replace(
            "T类业务吞吐量", "T类吞吐量"
        ).replace("关键业务失败率", "关键失败率")
        ax.set_ylabel(ylabel, labelpad=2)
        ax.set_xlabel("突发强度系数")
        ax.text(.5, -.40, f"({chr(97 + index)}) {title}", transform=ax.transAxes,
                ha="center", va="center", fontsize=7.5)
        panels.append(dict(metric=metric[0], cases=cases, series=series))

    handles, labels = axes[0].get_legend_handles_labels()
    legend_order = (0, 3, 1, 4, 2, 5)
    legend = figure.legend(
        [handles[i] for i in legend_order],
        [labels[i] for i in legend_order],
        loc="upper center",
        bbox_to_anchor=(.52, .995),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1,
        handlelength=1.9,
        columnspacing=1.0,
        borderpad=.4,
        labelspacing=.3,
    )
    legend.get_frame().set_linewidth(.2 / 25.4 * 72)
    figure.subplots_adjust(left=.081, right=.992, top=.755, bottom=.28, wspace=.45)
    figure.savefig(OUTPUT / "图6_统一换表口径.svg")
    figure.savefig(OUTPUT / "图6_统一换表口径.png", dpi=300)
    plt.close(figure)

    (OUTPUT / "figure_data.json").write_text(
        json.dumps(dict(width_mm=166, height_mm=67, panels=panels), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
