import unittest
from dataclasses import replace
from pathlib import Path

from experiments.architecture import CentralPredictive, _fresh_neighbor_summaries
from ucf.calibration import Calibration
from ucf.config import Config, neighbors
from ucf.engine import Simulator
from ucf.predictor import Predictor
from ucf.workload import generate


class ArchitectureExperimentTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), nodes=4, duration=240., warmup=40.)
        self.sim = Simulator(self.config, generate(self.config, 93000), 93000)
        self.sim.run_until(self.config.activation_delay)
        self.sim.boundary(0)

    def test_fresh_central_summaries(self):
        _fresh_neighbor_summaries(self.sim)
        for source in range(self.config.nodes):
            for target in neighbors(source, self.config.nodes, self.config.degree):
                stamp, _ = self.sim.visible[source, target]
                self.assertEqual(stamp, self.sim.time)

    def test_central_actions_are_compilable(self):
        model_path = Path("artifacts/model_release")
        calibration_path = Path("artifacts/calibration_narrow/calibration.json")
        if not model_path.exists() or not calibration_path.exists():
            self.skipTest("release model artifacts are unavailable")
        policy = CentralPredictive(
            Predictor(model_path), Calibration.load(calibration_path), False,
        )
        actions = policy.actions(self.sim)
        self.sim.install(actions)
        self.assertEqual(len(actions), 2 * self.config.nodes)


if __name__ == "__main__":
    unittest.main()
