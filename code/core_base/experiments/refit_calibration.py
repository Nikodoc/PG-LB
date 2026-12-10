"""Refit Sec. 4.2 finite-sample coefficients from existing independent audits."""
import argparse
import csv
from pathlib import Path

from ucf.calibration import Calibration
from ucf.config import Config
from ucf.export import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(Path(args.candidates).open()))
    floats = ("mean", "u", "risk", "risk_u", "ref_risk", "ref_u",
              "true_delta", "true_risk", "true_ref_risk", "support", "age")
    for row in rows:
        for key in floats:
            row[key] = float(row[key])
        row["horizon"] = int(row["horizon"])
        row["active"] = row["active"] == "True"
    config = Config()
    calibration = Calibration.fit(rows, config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    calibration.save(output / "calibration.json")
    write_json(output / "manifest.json", {
        "source": str(Path(args.candidates)),
        "candidate_count": len(rows),
        "state_count": len({row["state"] for row in rows}),
        "alpha": config.alpha,
        "uncertainty_floor": config.uncertainty_floor,
        "groups": calibration.groups,
    })


if __name__ == "__main__":
    main()
