from pathlib import Path
import unittest

from experiments.stints_model_improvements.tests import test_report as fixtures
from experiments.stints_point_auxiliary import report, run, train


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ReportTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        train.base.write_json(self.root/"matrix.json", dict(expected_runs=30, seeds=list(run.SEEDS)))
        strength = {"baseline": {0.: .6}, "home": {.01: .65, .1: .8, 1.: .7},
                    "away": {.01: .68, .1: .69, 1.: .75}, "combined": {.01: .85, .1: .8, 1.: .65}}
        for spec in run.specifications():
            for seed in run.SEEDS:
                path = self.fixture.write_run(spec["experiment_name"], seed, stage="context",
                    dev=strength[spec["auxiliary_target"]][spec["alpha"]],
                    test=.75 if spec["auxiliary_target"] == "baseline" else .55)
                saved = train.base.read_json(path/"config.json")
                saved.update(spec, split_policy="random_stint_once_subset", variant="embedding_context",
                    uses_fixed_player_statistics=False, model_input_names=["away_ids", "context", "home_ids", "minutes"],
                    auxiliary_reduction="mean over active home/away targets", initial_multitask_sha256=f"seed-{seed}")
                train.base.write_json(path/"config.json", saved)
                metrics = train.base.read_json(path/"metrics.json")
                metrics["split_policy"] = saved["split_policy"]
                train.base.write_json(path/"metrics.json", metrics)
                destination = self.root/"shuffled"/spec["experiment_name"]/f"seed_{seed}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.rename(destination)

    def test_complete_report_selects_dev_weights_and_preserves_worse_test_results(self):
        result = report.run(self.root, repeats=50)
        self.assertEqual(result["run_count"], 30)
        self.assertEqual(result["test_evaluated_runs"], 30)
        selected = {row["auxiliary_target"]: row["alpha"] for row in result["selected"]}
        self.assertEqual(selected, dict(baseline=0., home=.1, away=1., combined=.01))
        self.assertTrue(all(row["paired_test"]["outcome_bce"]["delta"] > 0 for row in result["comparisons"]))
        self.assertGreater(Path(result["overview"]).stat().st_size, 10000)
        text = Path(result["results"]).read_text()
        self.assertIn("not literal outright-win probability", text)
        self.assertIn("average", text)

    def test_initialization_drift_and_statistics_inputs_are_rejected(self):
        path = self.root/"shuffled/home_a0p1/seed_42/config.json"
        saved = train.base.read_json(path)
        train.base.write_json(path, saved | dict(initial_multitask_sha256="drift"))
        with self.assertRaisesRegex(ValueError, "Initial weights"):
            report.run(self.root, repeats=5)
        train.base.write_json(path, saved | dict(uses_fixed_player_statistics=True))
        with self.assertRaisesRegex(ValueError, "statistics-free"):
            report.run(self.root, repeats=5)


if __name__ == "__main__":
    unittest.main()
