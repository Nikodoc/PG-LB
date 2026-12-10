"""Replot the manuscript's frozen experiment results as monochrome vectors.

This publisher never runs simulations or imports the original publisher (which
clears its output directory and rewrites paired_effects.json on import).
Run from any directory with the experiment's existing .venv Python.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/paper_monochrome_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

UI_LANGUAGE = "en"
ZH_LABELS = {
    "Mean E2E latency (ms)": "平均端到端时延/ms",
    "Throughput (work/ms)": "T类业务吞吐量/(work/ms)",
    "Critical failure rate (%)": "关键业务失败率/%",
    "Changed table entries / cycle": "策略表项更新数量/(个/周期)",
    "Migrated-request ratio (%)": "请求迁移比例/%",
    "Scheduling oscillation": "调度震荡指标",
    "Harmful candidates (%)": "有害候选比例/%",
    "Eligible alternatives": "通过门控的候选动作数/个",
    "Sum of audited gains": "审计收益总和",
    "Control latency (ms)": "控制时延/ms",
    "Max messages handled by one endpoint / cycle": "单节点最大控制消息数/(条/周期)",
    "Offered load (%)": "负载水平/%",
    "Number of nodes": "服务节点数量/个",
    "Burst multiplier": "突发负载强度系数",
    "Neighbor-summary delay (ms)": "邻居摘要延迟/ms",
    "Distributed / fresh-central performance (%)": "相对即时状态集中式性能/%",
    "Latency attainment": "时延性能比",
    "Throughput attainment": "吞吐量性能比",
    "Reliability attainment": "可靠性性能比",
    "Fresh-central reference": "即时状态集中式基准",
    "Full gate": "完整门控",
    "No uncertainty": "无不确定性约束",
    "No gate": "无门控",
    "Distributed PG-LB": "分布式PG-LB",
    "Central PG-LB (fresh state)": "集中式PG-LB（即时状态）",
    "Central PG-LB (1-ms budget)": "集中式PG-LB（1 ms预算）",
    "Local (CPU)": "本地处理（CPU）",
    "Local": "本地处理",
    "Greedy (CPU)": "贪心（CPU）",
    "Greedy (DPU)": "贪心（DPU）",
    "P2C (CPU)": "P2C（CPU）",
    "P2C (DPU)": "P2C（DPU）",
    "PG-LB (DPU)": "PG-LB（DPU）",
}

def ui(text):
    return ZH_LABELS.get(text, text) if UI_LANGUAGE == "zh" else text

EXPERIMENT = next(
    (p for p in Path(__file__).resolve().parents if (p / "ucf").is_dir() and (p / "release_bundle").is_dir()),
    Path(__file__).resolve().parents[1],
)
RELEASE = EXPERIMENT / "release_bundle/UCF-MAS_完整方案仿真_五组实验"
SCHEDULING = RELEASE / "results/final_experiment1_control_aware/01_scheduling/summary.csv"
STYLE = {
    "Greedy": ("--", "*", "white"),
    "Greedy-DPU": ("-", "*", "black"),
    "Local": (":", "s", "white"),
    "P2C": ("--", "^", "white"),
    "P2C-DPU": ("-", "^", "black"),
    "UCF-MAS": ("-", "o", "black"),
    "full": ("-", "o", "black"),
    "no_uncertainty": ("--", "^", "white"),
    "no_gate": ("-.", "s", "white"),
    "Distributed-PG-LB": ("-", "o", "black"),
    "Central-Fresh": ("--", "^", "white"),
    "Central-Budgeted": ("-.", "D", "white"),
}
PUBLICATION_NAMES = {"P2C-DPU": "P2C", "Greedy-DPU": "Greedy", "UCF-MAS": "PG-LB"}
GATE_NAMES = {"full": "Full gate", "no_uncertainty": "No uncertainty", "no_gate": "No gate"}
ARCH_NAMES = {
    "Distributed-PG-LB": "Distributed PG-LB",
    "Central-Fresh": "Central PG-LB (fresh state)",
    "Central-Budgeted": "Central PG-LB (1-ms budget)",
}
STANDARD = [
    ("mean_latency_ms", "Mean E2E latency (ms)", 1.0, "mean_latency"),
    ("throughput_work_per_ms", "Throughput (work/ms)", 1.0, "throughput"),
    ("critical_failure", "Critical failure rate (%)", 100.0, "critical_failure"),
]
STABILITY = [
    ("table_updates_per_cycle", "Changed table entries / cycle", 1.0, "table_updates"),
    ("migration_fraction", "Migrated-request ratio (%)", 100.0, "migration_fraction"),
    ("oscillation", "Scheduling oscillation", 1.0, "oscillation"),
]
GATE = [
    ("harmful_rate_all", "Harmful candidates (%)", 100.0, "harmful_candidates"),
    ("eligible", "Eligible alternatives", 1.0, "eligible_alternatives"),
    ("net_gain", "Sum of audited gains", 1.0, "audited_gain"),
]
ARCH = STANDARD + [
    ("control_latency_ms", "Control latency (ms)", 1.0, "control_latency"),
    ("max_control_messages_per_node", "Max messages handled by one endpoint / cycle", 1.0, "control_messages"),
]
XLABEL = {
    "01_scheduling": "Offered load (%)", "02_cpu_dpu": "Offered load (%)",
    "03_scale": "Number of nodes", "04_burst": "Burst multiplier",
    "05_uncertainty": "Neighbor-summary delay (ms)", "06_architecture": "Number of nodes",
}

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def case_number(case):
    return float(case.rsplit("_", 1)[1])

def label(group, policy, sample):
    if group in ("01_scheduling", "03_scale", "04_burst"):
        return f"{PUBLICATION_NAMES.get(policy, policy)} ({sample['path']})"
    return ARCH_NAMES.get(policy, GATE_NAMES.get(policy, policy))

def metric_series(group, rows, metric):
    key, _, multiplier, _ = metric
    cases = sorted({r["case"] for r in rows}, key=case_number)
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    if group == "06_architecture": policies = list(ARCH_NAMES)
    result = []
    for policy in policies:
        sample = next(r for r in rows if r["policy"] == policy)
        ys, counts = [], []
        for case in cases:
            values = [float(r[key]) * multiplier for r in rows if r["case"] == case and r["policy"] == policy]
            if not values or not np.all(np.isfinite(values)):
                raise ValueError(f"Missing or nonfinite plotted metric: {group}/{case}/{policy}/{key}")
            ys.append(float(np.mean(values)))
            counts.append(len(values))
        result.append({"policy": policy, "label": label(group, policy, sample), "y": ys, "n": counts})
    return cases, result

def draw(ax, group, rows, metric, small=False, legend=True):
    cases, series = metric_series(group, rows, metric)
    x = np.array([case_number(c) for c in cases])
    bar = group == "02_cpu_dpu"
    width = float(np.min(np.diff(x))) * .34 if len(x) > 1 else .34
    for i, s in enumerate(series):
        if bar:
            ax.bar(x + (i - .5) * width, s["y"], width=width,
                   facecolor="white" if s["policy"] == "CPU" else "0.78",
                   edgecolor="black", linewidth=.8,
                   hatch="///" if s["policy"] == "CPU" else "",
                   label=ui(s["label"]), zorder=3)
        else:
            ls, marker, fill = STYLE[s["policy"]]
            ax.plot(x, s["y"], color="black", linestyle=ls, marker=marker,
                    markerfacecolor=fill, markeredgecolor="black", markeredgewidth=.8,
                    markersize=4.7 if small else 6.2,
                    linewidth=(1.6 if small else 2.0) if s["policy"] == "UCF-MAS" else (1.2 if small else 1.6),
                    label=ui(s["label"]), zorder=4)
    ax.set_xlabel(ui(XLABEL[group]))
    ax.set_ylabel(ui(metric[1]))
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    if bar:
        ax.grid(False)
    else:
        ax.grid(True, color="0.84", linestyle=":", linewidth=.55)
    ax.margins(x=.035)
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015, 1, .2),
                  mode="expand", ncol=1 if group == "06_architecture" else 3 if len(series)>4 else 2,
                  borderaxespad=0, frameon=False, handlelength=2.8, columnspacing=1.1)
    return cases, series

def relative_data(rows):
    cases = sorted({r["case"] for r in rows}, key=case_number)
    output = {"Latency attainment": [], "Throughput attainment": [], "Reliability attainment": []}
    counts = []
    for case in cases:
        pairs = {}
        for r in rows:
            if r["case"] == case:pairs.setdefault(r["seed"], {})[r["policy"]] = r
        vals = {k: [] for k in output}
        for pair in pairs.values():
            d, c = pair["Distributed-PG-LB"], pair["Central-Fresh"]
            vals["Latency attainment"].append(100 * float(c["mean_latency_ms"]) / float(d["mean_latency_ms"]))
            vals["Throughput attainment"].append(100 * float(d["throughput_work_per_ms"]) / float(c["throughput_work_per_ms"]))
            vals["Reliability attainment"].append(100 * (1-float(d["critical_failure"])) / (1-float(c["critical_failure"])))
        for k in output:output[k].append(float(np.mean(vals[k])))
        counts.append(len(pairs))
    return cases, output, counts

def validate_table(group, rows, metrics, table_path):
    headings = {"mean_latency_ms": "Mean E2E (ms)", "throughput_work_per_ms": "T work/ms",
                "critical_failure": "Critical failure (%)", "table_updates_per_cycle": "Updates / cycle",
                "migration_fraction": "Migration (%)", "oscillation": "Oscillation",
                "harmful_rate_all": "Harmful / all (%)", "eligible": "Eligible", "net_gain": "Net gain",
                "control_latency_ms": "Control latency (ms)",
                "max_control_messages_per_node": "Max messages/endpoint/cycle"}
    table = {(r["Scenario"], r["Method"]):r for r in read_csv(table_path)}
    checked = 0
    for metric in metrics:
        cases, series = metric_series(group, rows, metric)
        for s in series:
            for case, value in zip(cases, s["y"]):
                cached = float(table[(case, s["label"])][headings[metric[0]]].split(" +/- ")[0])
                if abs(cached - value) > .00050001:
                    raise ValueError(f"Published table mismatch: {group}/{case}/{s['label']}/{metric[0]}")
                checked += 1
    return checked

def main():
    global UI_LANGUAGE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["en", "zh"], default="en")
    p.add_argument("--output", type=Path)
    p.add_argument("--preview-dir", type=Path)
    args = p.parse_args()
    UI_LANGUAGE = args.language
    suffix = "_zh" if UI_LANGUAGE == "zh" else ""
    out = args.output or EXPERIMENT/("results/publication_monochrome_20261012"+suffix)
    previews = args.preview_dir or Path("/private/tmp/paper_monochrome_preview"+suffix)
    (out/"svg").mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
        "axes.linewidth": .8, "axes.edgecolor": "black", "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "hatch.linewidth": .6, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "path", "pdf.fonttype": 42,
        "svg.hashsalt": "paper-monochrome-20261012",
    })
    if UI_LANGUAGE == "zh":
        # Embed Chinese glyph outlines in SVG and actual font subsets in PDF.
        # Keep Latin numerals/units in the journal's Times New Roman face.
        # FreeType opens the first TTC face (Black), so extract the Regular face.
        font_collection = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
        if font_collection.exists():
            from fontTools.ttLib import TTCollection
            from matplotlib import font_manager
            font_path = Path("/private/tmp/paper_monochrome_fonts/SongtiSC-Regular.ttf")
            font_path.parent.mkdir(parents=True, exist_ok=True)
            collection = TTCollection(str(font_collection))
            regular = next(f for f in collection.fonts
                           if f["name"].getDebugName(6) == "STSongti-SC-Regular")
            regular.save(str(font_path))
            font_manager.fontManager.addfont(str(font_path))
        plt.rcParams.update({"font.family": ["Times New Roman", "Songti SC"],
                             "axes.unicode_minus": False})
    groups = []
    for g in XLABEL:
        if g == "01_scheduling":
            source = SCHEDULING
            table = RELEASE/"results/publication_final_experiment1_control_aware/01_scheduling_table.csv"
        elif g == "06_architecture":
            source = EXPERIMENT/"results/architecture_comparison/06_architecture/summary.csv"
            table = RELEASE/"results/publication/06_architecture_table.csv"
        else:
            source = EXPERIMENT/f"results/final_delivery/{g}/summary.csv"
            table = RELEASE/f"results/publication/{g}_table.csv"
        metrics = STANDARD + STABILITY if g == "01_scheduling" else GATE if g == "05_uncertainty" else ARCH if g == "06_architecture" else STANDARD
        rows = read_csv(source)
        verified = validate_table(g, rows, metrics, table)
        groups.append((g, source, table, rows, metrics, verified))
    manifest = {"format": "Pure-vector monochrome SVG and multipage PDF", "language": UI_LANGUAGE, "error_bars": False,
                "aggregation": "Per-case, per-policy arithmetic seed mean; original publication definitions retained",
                "plotting_sources": [str(RELEASE/"reporting/publish.py"), str(EXPERIMENT/"reporting/publish_architecture.py")],
                "sources": [], "figures": []}
    # PDF pages use precisely the same plotted Figure objects as the SVGs.
    pdf_name = "中文黑白矢量结果图全集.pdf" if UI_LANGUAGE == "zh" else "黑白矢量结果图全集.pdf"
    with PdfPages(out/pdf_name, metadata={"Title": "中文黑白实验结果图" if UI_LANGUAGE == "zh" else "Monochrome experiment figures", "Author":""}) as pdf:
        for g, source, table, rows, metrics, verified in groups:
            manifest["sources"].append({"group":g,"csv":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                                         "publication_table":str(table),"verified_values":verified})
            for metric in metrics:
                stem = f"{g}_{metric[3]}"
                fig, ax = plt.subplots(figsize=(6.5,4.6))
                cases, series = draw(ax,g,rows,metric)
                fig.tight_layout(pad=.8)
                fig.savefig(out/"svg"/f"{stem}.svg", bbox_inches="tight")
                fig.savefig(previews/f"{stem}.png",dpi=150,bbox_inches="tight")
                pdf.savefig(fig,bbox_inches="tight")
                plt.close(fig)
                manifest["figures"].append({"file":f"svg/{stem}.svg","metric":metric[0],"x":[case_number(c)for c in cases],"series":series})
            if g == "06_architecture":
                cases, ys, counts = relative_data(rows)
                fig, ax = plt.subplots(figsize=(6.5,4.6))
                for name, ls, marker in zip(ys,["-","--","-."],["o","^","D"]):
                    ax.plot([case_number(c) for c in cases],ys[name],color="black",linestyle=ls,marker=marker,
                            markerfacecolor="black" if marker=="o" else "white",linewidth=1.6,label=ui(name))
                ax.axhline(100,color="black",linestyle=":",linewidth=1,label=ui("Fresh-central reference"))
                ax.set_xlabel(ui("Number of nodes"));ax.set_ylabel(ui("Distributed / fresh-central performance (%)"))
                ax.set_xticks([case_number(c)for c in cases]);ax.grid(True,color="0.84",linestyle=":",linewidth=.55)
                ax.legend(loc="lower left",bbox_to_anchor=(0,1.015,1,.2),mode="expand",
                          ncol=2,borderaxespad=0,frameon=False,handlelength=2.8)
                fig.tight_layout(pad=.8)
                stem="06_architecture_relative_performance"
                fig.savefig(out/"svg"/f"{stem}.svg",bbox_inches="tight")
                fig.savefig(previews/f"{stem}.png",dpi=150,bbox_inches="tight")
                pdf.savefig(fig,bbox_inches="tight");plt.close(fig)
                manifest["figures"].append({"file":f"svg/{stem}.svg","x":[case_number(c)for c in cases],"series":ys,"n":counts})
        # Manuscript-ready composites retain the paper's exact panel ordering.
        composite = [("fig5_1_scheduling", "01_scheduling", STANDARD+STABILITY),
                     ("fig5_2_cpu_dpu", "02_cpu_dpu", STANDARD),
                     ("fig5_3_burst", "04_burst", STANDARD)]
        with plt.rc_context({"font.size":9,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8.5}):
            for stem, g, metrics in composite:
                rows = next(x[3]for x in groups if x[0]==g)
                nr = 3 if len(metrics)==6 else 2
                fig = plt.figure(figsize=(7.1,8.8 if nr==3 else 6.1))
                grid = fig.add_gridspec(nr,4)
                axes=[]
                for i,metric in enumerate(metrics):
                    if len(metrics)==3 and i==2:ax=fig.add_subplot(grid[1,1:3])
                    else:ax=fig.add_subplot(grid[i//2,(i%2)*2:(i%2)*2+2])
                    draw(ax,g,rows,metric,small=True,legend=False)
                    ax.text(.5,-.26,f"({chr(97+i)})",transform=ax.transAxes,ha="center",va="top",fontsize=10)
                    axes.append(ax)
                handles, labels = axes[0].get_legend_handles_labels()
                fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.997),ncol=3 if len(handles)>4 else len(handles),
                           frameon=False,handlelength=2.8)
                fig.subplots_adjust(left=.1,right=.985,top=.9 if nr==3 else .89,bottom=.12,hspace=.65,wspace=1.4)
                fig.savefig(out/"svg"/f"{stem}.svg",bbox_inches="tight")
                fig.savefig(previews/f"{stem}.png",dpi=160,bbox_inches="tight")
                pdf.savefig(fig,bbox_inches="tight");plt.close(fig)
                manifest["figures"].append({"file":f"svg/{stem}.svg","paper_figure":stem.split("_")[0],
                                             "panels":[f"{g}_{m[3]}.svg"for m in metrics]})
    # Save exact plotted values and source digests for traceability.
    (out/"source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"plotted_values.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["figure","method","x","mean","n"])
        for entry in manifest["figures"]:
            if isinstance(entry.get("series"),list):
                for s in entry["series"]:
                    for x,y,n in zip(entry["x"],s["y"],s["n"]):writer.writerow([entry["file"],s["label"],x,y,n])
    print(json.dumps({"output":str(out),"svg_count":len(manifest["figures"]),
                      "pdf_pages":len(manifest["figures"]),"table_values_verified":sum(x[5]for x in groups)},ensure_ascii=False))

if __name__ == "__main__":main()
