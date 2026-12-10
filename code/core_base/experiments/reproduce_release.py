"""Byte-check one predictive and one heuristic release run."""
import hashlib
from pathlib import Path

from experiments.common import standard_job
from ucf.export import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = Path("results/final_delivery/01_scheduling/load_88")
    replay_root = Path("results/reproduction")
    config = {"load": .88, "duration": 1200., "warmup": 240.}
    checks = []
    for name in ("Greedy", "UCF-MAS"):
        standard_job(("01_scheduling", "load_88", config, name, 28000,
                      "artifacts/model_release", "artifacts/calibration_narrow",
                      str(replay_root)))
        for filename in ("metrics.json", "requests.csv", "timeseries.csv"):
            left = original / name / "28000" / filename
            right = replay_root / "01_scheduling" / "load_88" / name / "28000" / filename
            checks.append({"policy": name, "file": filename,
                           "original_sha256": digest(left),
                           "replay_sha256": digest(right),
                           "identical": left.read_bytes() == right.read_bytes()})
        if name == "UCF-MAS":
            for filename in ("decisions.csv", "compiled_tables.csv"):
                left = original / name / "28000" / filename
                right = replay_root / "01_scheduling" / "load_88" / name / "28000" / filename
                checks.append({"policy": name, "file": filename,
                               "original_sha256": digest(left),
                               "replay_sha256": digest(right),
                               "identical": left.read_bytes() == right.read_bytes()})
    if not all(row["identical"] for row in checks):
        raise AssertionError("release replay mismatch")
    write_json("results/final_delivery/reproducibility.json",
               {"status": "VERIFIED", "checks": checks})


if __name__ == "__main__":
    main()
