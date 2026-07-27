from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from src.cli.kaggle_stage2_resume import (
    audit_outputs,
    discover_resume_source,
    restore_stage2,
)


class KaggleStage2ResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_summary(
        self,
        root: Path,
        dataset: str,
        experiment: str,
        seed: int,
    ) -> None:
        run_dir = root / "outputs" / f"{dataset}_{experiment}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset": dataset,
                    "experiment": experiment,
                    "seed": seed,
                    "run_name": run_dir.name,
                    "test_acc": 0.9,
                    "test_macro_f1": 0.9,
                    "test_precision": 0.9,
                    "test_recall": 0.9,
                },
                handle,
            )

    def test_discovery_is_locked_to_input_hint(self) -> None:
        old_root = (
            self.root
            / "adaptive-fusion-stage2-resume-v10"
            / "adaptive_fusion_stage2"
        )
        v11_root = (
            self.root
            / "adaptive-fusion-stage2-resume-v11"
            / "adaptive_fusion_stage2"
        )
        self.write_summary(old_root, "Old", "cnn1d", 42)
        self.write_summary(v11_root, "Coffee", "cnn1d", 42)
        self.write_summary(v11_root, "Coffee", "cnn1d", 43)

        source = discover_resume_source(
            self.root,
            "adaptive-fusion-stage2-resume-v11",
        )

        self.assertEqual(source.root, v11_root)
        self.assertEqual(source.completed_summaries, 2)

    def test_restore_preserves_existing_working_files(self) -> None:
        source_root = (
            self.root
            / "adaptive-fusion-stage2-resume-v11"
            / "adaptive_fusion_stage2"
        )
        self.write_summary(source_root, "Coffee", "cnn1d", 42)
        run_root = self.root / "working" / "adaptive_fusion_stage2"
        destination_summary = (
            run_root / "outputs" / "Coffee_cnn1d_seed42" / "summary.json"
        )
        destination_summary.parent.mkdir(parents=True, exist_ok=True)
        destination_summary.write_text('{"keep": true}', encoding="utf-8")

        source = discover_resume_source(
            self.root,
            "adaptive-fusion-stage2-resume-v11",
        )
        manifest = restore_stage2(
            source,
            run_root,
            copy_cache=False,
            overwrite=False,
        )

        self.assertEqual(destination_summary.read_text(encoding="utf-8"), '{"keep": true}')
        self.assertGreaterEqual(manifest["preserved_existing_files"], 1)

    def test_notebook_restores_partial_source_before_audit(self) -> None:
        notebook_path = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "03_kaggle_stage2_commands_only.ipynb"
        )
        with notebook_path.open("r", encoding="utf-8") as handle:
            notebook = json.load(handle)

        cells_by_id = {cell.get("id"): cell for cell in notebook["cells"]}
        restore_source = "".join(cells_by_id["restore"]["source"])
        audit_source = "".join(cells_by_id["audit"]["source"])

        self.assertIn("kaggle_stage2_resume restore", restore_source)
        self.assertNotIn("--require-source-runs", restore_source)
        self.assertIn("EXPECTED_TOTAL_RUNS", audit_source)

    def test_audit_reports_only_missing_combinations(self) -> None:
        suite_path = self.root / "suite.yaml"
        suite = {
            "datasets": ["Coffee"],
            "seeds": [42, 43],
            "methods": [{"name": "cnn1d"}, {"name": "gaf_lightcnn"}],
        }
        suite_path.write_text(
            yaml.safe_dump(suite, sort_keys=False),
            encoding="utf-8",
        )
        output_root = self.root / "outputs"
        self.write_summary(self.root, "Coffee", "cnn1d", 42)
        self.write_summary(self.root, "Coffee", "cnn1d", 43)
        self.write_summary(self.root, "Coffee", "gaf_lightcnn", 42)

        report = audit_outputs(
            output_root=output_root,
            suite_path=suite_path,
            report_dir=self.root / "reports",
        )

        self.assertEqual(report["expected_unique_runs"], 4)
        self.assertEqual(report["observed_unique_runs"], 3)
        self.assertEqual(report["missing_unique_runs"], 1)
        self.assertFalse(report["complete"])


if __name__ == "__main__":
    unittest.main()
