# PG-LB: DPU-Accelerated Predictive-Gated Load Balancing (Code & Data Archive)

Complete simulation code, trained model artifacts, calibration parameters, and experiment datasets for the paper:
**"A Traffic Load Balancing and Scheduling Method for Distributed Service Clusters Based on DPU Acceleration and Predictive Gating"** (*基于DPU加速和预测门控的分布式服务集群流量均衡调度方法*).

All paths and filenames in this repository are ASCII-only and contain **only source code and structured data** (no manuscript documents or rendered figures).

---

## Repository Structure

```text
pglb-dpu-load-balancing/
├── README.md
├── .gitignore
├── requirements.txt
├── code/
│   ├── core_base/                           # Base simulation framework (alpha=0.20), architecture, external baselines, tests, reporting
│   ├── core_control_aware/                  # Control-aware core used in final manuscript (alpha=0.30, 1 ms budget, 0.32 ms table programming)
│   └── section_scripts/                     # Standalone scripts grouped by paper section
│       ├── sec4_2_2_mechanism/              # Table 2 internal prediction & gating variants
│       ├── sec4_2_3_dpu_instrumented/       # Fig 5 load-0.88 per-node CPU/DPU instrumentation
│       ├── sec4_2_4_enumeration/            # Table 4 four-node 25-action exact enumeration & verification
│       ├── sec4_2_5_burst_control_aware/    # Fig 6 control-aware burst load sweep
│       ├── sec4_2_6_gating_ablation/        # Table 5 audit summary & Table 6 closed-loop gating ablations
│       ├── sec4_2_7_timing_sensitivity/     # Table 7 frontend/delivery & table-programming sensitivity
│       └── legacy_burst_dpu/                # Pre-control-aware burst DPU baseline scripts
└── data/
    ├── artifacts/                           # Offline training trajectories, 3-member GRU weights, 3 calibrations, logs
    ├── sec4_2_1_fig4_scheduling/            # Fig 4: 6 loads x 8 methods (control-aware + fixed external baselines)
    ├── sec4_2_2_table2_mechanism/           # Table 2: Same-DPU-path prediction & gating mechanism comparison
    ├── sec4_2_3_fig5_cpu_dpu/               # Fig 5: Matched-policy CPU vs DPU execution + per-node stats
    ├── sec4_2_4_table3_table4_architecture/ # Table 3 (8/16/24-node architecture) & Table 4 (4-node enumeration)
    ├── sec4_2_5_fig6_burst/                 # Fig 6: Burst intensity 1.00-1.75 x 8 methods (1 ms budget)
    ├── sec4_2_6_table5_table6_gating/       # Table 5 (candidate audit) & Table 6 (closed-loop gating ablation)
    ├── sec4_2_7_table7_timing_sensitivity/  # Table 7: Frontend/delivery (80-120%) & table programming (0.28-0.36 ms)
    └── legacy_baseline_five_groups/         # Initial 5-group baseline audit metadata & pre-control-aware runs
```

---

## Paper Section to Code & Data Mapping

| Paper Section / Artifact | Calibration | Code | Data Directory |
|---|---|---|---|
| **Sec 4.1 / Table 1** (Training, Model, Calibration) | `calibration_alpha30_control` (alpha=0.30)<br>`calibration_narrow` (alpha=0.20) | `code/core_base/experiments/{collect,train,freeze,calibrate}.py`<br>`code/core_control_aware/experiments/refit_calibration.py` | `data/artifacts/` |
| **Sec 4.2.1 / Fig 4** (Overall Scheduling) | `calibration_alpha30_control` | `code/core_control_aware/`<br>`code/core_base/experiments/{external_baselines,complete_external_baselines,analyze_external_baselines}.py` | `data/sec4_2_1_fig4_scheduling/` |
| **Sec 4.2.2 / Table 2** (Prediction & Gating) | `calibration_alpha30_control` | `code/section_scripts/sec4_2_2_mechanism/mechanism_study.py`<br>`complete_external_baselines.py` | `data/sec4_2_2_table2_mechanism/` |
| **Sec 4.2.3 / Fig 5** (Matched CPU vs DPU) | `calibration_narrow` | `code/core_base/experiments/dpu.py`<br>`code/section_scripts/sec4_2_3_dpu_instrumented/instrumented.py` | `data/sec4_2_3_fig5_cpu_dpu/` |
| **Sec 4.2.4 / Table 3** (Architecture Comparison) | `calibration_narrow` | `code/core_base/experiments/architecture.py` | `data/sec4_2_4_table3_table4_architecture/table3_architecture_comparison/` |
| **Sec 4.2.4 / Table 4** (4-Node Enumeration) | `calibration_alpha30_control` | `code/section_scripts/sec4_2_4_enumeration/{enumerate_case,recalculate}.py` | `data/sec4_2_4_table3_table4_architecture/table4_four_node_enumeration/` |
| **Sec 4.2.5 / Fig 6** (Burst Robustness) | `calibration_alpha30_control` | `code/section_scripts/sec4_2_5_burst_control_aware/`<br>`complete_external_baselines.py` | `data/sec4_2_5_fig6_burst/` |
| **Sec 4.2.6 / Table 5** (Candidate Audit) | `calibration_narrow` | `code/core_base/experiments/uncertainty.py`<br>`code/section_scripts/sec4_2_6_gating_ablation/{summarize_gate,summarize_existing}.py` | `data/sec4_2_6_table5_table6_gating/table5_candidate_audit/` |
| **Sec 4.2.6 / Table 6** (Closed-Loop Ablation) | Burst 1.75: `calibration_alpha30_control`<br>Burst 2.00: `calibration_narrow` | `code/section_scripts/sec4_2_6_gating_ablation/{run_gate_control_aware,paired_effects,run_gate}.py` | `data/sec4_2_6_table5_table6_gating/table6_*` |
| **Sec 4.2.7 / Table 7** (Timing Sensitivity) | Frontend/Delivery: `calibration_narrow`<br>Programming: `calibration_alpha30_control` | `code/section_scripts/sec4_2_7_timing_sensitivity/`<br>`complete_external_baselines.py` | `data/sec4_2_7_table7_timing_sensitivity/` |

---

## Notes on the Two Core Code Versions

- `code/core_base/`: Base discrete-event simulator and experiment suite (`alpha = 0.20`), used for matched CPU/DPU execution (Fig 5), architecture comparison (Table 3), candidate audit (Table 5), burst-2.00 ablation (Table 6), frontend/delivery sensitivity (Table 7), and as the driver for external baselines and unit tests.
- `code/core_control_aware/`: Extends `core_base` across 6 files (`ucf/config.py`, `experiments/common.py`, `experiments/scheduling.py`, `experiments/refit_calibration.py`, `run.py`, `reporting/publish.py`) with `alpha = 0.30`, the DPU per-entry transfer/programming latency model (`0.04 ms + 0.32 ms`), `1 ms` activation timeout rollback, and `P2C-DPU` / `Greedy-DPU` baselines.

## Quick Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run architecture tests (reads data/artifacts/model_release & calibration_narrow)
(cd data && PYTHONPATH=../code/core_base ../.venv/bin/python -m unittest discover -s ../code/core_base/tests -p "test_architecture.py" -v)

# Run simulator & mechanism tests (note: 3 GRU weight tests expect artifacts/model -> model_release)
(cd data && PYTHONPATH=../code/core_base ../.venv/bin/python -m unittest discover -s ../code/core_base/tests -p "test_mechanisms.py" -v)
```

## Data Scope & Simulation Disclaimer

- All per-seed metrics, configurations, provenance records, control-timing logs, compiled/matched tables, paired bootstrap summaries, offline training trajectories, trained GRU weights, and calibrations are included.
- Large per-request/per-decision raw logs (`requests.csv`, `decisions.csv`, `timeseries.csv`, totaling >600 MB) are excluded to keep the repository lightweight; the simulator is deterministic and byte-reproducible given the archived seeds and configs (see `data/legacy_baseline_five_groups/audit_metadata/reproducibility.json`).
- All training trajectories, CPU/DPU latencies, and control overheads are generated by synthetic discrete-event simulation rather than physical DPU hardware measurements.
