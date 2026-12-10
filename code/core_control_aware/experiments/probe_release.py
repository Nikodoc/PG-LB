"""One held-out development probe; excluded from release summaries."""
from experiments.common import standard_job


def main():
    base = ("development", "load_88", {"load": .88, "duration": 1200., "warmup": 240.})
    for name in ("Greedy", "UCF-MAS"):
        row = standard_job((*base, name, 26010, "artifacts/model_release",
                            "artifacts/calibration_alpha20", "results/probe_warmup"))
        print(name, row["critical_failure"], row["mean_latency_ms"],
              row["throughput_work_per_ms"], flush=True)


if __name__ == "__main__":
    main()
