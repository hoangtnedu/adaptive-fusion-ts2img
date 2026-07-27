from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tarfile
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


REQUIRED_SUMMARY_FIELDS = ("dataset", "experiment", "seed", "run_name")
REQUIRED_FINAL_METRICS = (
    "test_acc",
    "test_macro_f1",
    "test_precision",
    "test_recall",
)


@dataclass(frozen=True)
class ResumeSource:
    root: Path
    kind: str
    completed_summaries: int


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def summary_validation_errors(summary: dict[str, Any], path: Path) -> list[str]:
    errors = [
        f"missing:{field}"
        for field in REQUIRED_SUMMARY_FIELDS
        if summary.get(field) is None
    ]
    if summary.get("run_name") is not None and str(summary["run_name"]) != path.parent.name:
        errors.append(
            f"run_name-mismatch:{summary['run_name']!r}!={path.parent.name!r}"
        )
    try:
        int(summary.get("seed"))
    except (TypeError, ValueError):
        errors.append(f"invalid-seed:{summary.get('seed')!r}")
    for metric in REQUIRED_FINAL_METRICS:
        value = summary.get(metric)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            errors.append(f"invalid-metric:{metric}")
    return errors


def is_valid_summary(path: Path) -> bool:
    summary = read_json(path)
    return bool(summary) and not summary_validation_errors(summary, path)


def count_valid_summaries(stage2_root: Path) -> int:
    output_root = stage2_root / "outputs"
    if not output_root.is_dir():
        return 0
    return sum(is_valid_summary(path) for path in output_root.rglob("summary.json"))


def _matching_paths(paths: Iterable[Path], input_hint: str) -> list[Path]:
    paths = list(paths)
    if not input_hint:
        return paths
    hint = input_hint.casefold()
    return [path for path in paths if hint in str(path).casefold()]


def find_extracted_sources(input_root: Path, input_hint: str) -> list[ResumeSource]:
    roots = [
        path
        for path in input_root.rglob("adaptive_fusion_stage2")
        if path.is_dir() and (path / "outputs").is_dir()
    ]
    roots = _matching_paths(roots, input_hint)
    sources = [
        ResumeSource(
            root=path,
            kind="extracted-directory",
            completed_summaries=count_valid_summaries(path),
        )
        for path in roots
    ]
    return sorted(sources, key=lambda item: (-item.completed_summaries, str(item.root)))


def find_resume_bundles(input_root: Path, input_hint: str) -> list[Path]:
    bundles = list(input_root.rglob("stage2_resume_bundle.tar.gz"))
    return sorted(_matching_paths(bundles, input_hint), key=str)


def _safe_extract(bundle: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with tarfile.open(bundle, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if target != destination_resolved and destination_resolved not in target.parents:
                raise ValueError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination)


def extract_bundle(bundle: Path, destination: Path) -> ResumeSource:
    destination.mkdir(parents=True, exist_ok=True)
    _safe_extract(bundle, destination)
    roots = [
        path
        for path in destination.rglob("adaptive_fusion_stage2")
        if path.is_dir() and (path / "outputs").is_dir()
    ]
    if not roots:
        raise FileNotFoundError(
            f"Bundle does not contain adaptive_fusion_stage2/outputs: {bundle}"
        )
    roots.sort(key=lambda path: (-count_valid_summaries(path), str(path)))
    selected = roots[0]
    return ResumeSource(
        root=selected,
        kind=f"archive:{bundle}",
        completed_summaries=count_valid_summaries(selected),
    )


def discover_resume_source(
    input_root: Path,
    input_hint: str,
    extraction_root: Path | None = None,
) -> ResumeSource:
    if not input_root.is_dir():
        raise FileNotFoundError(f"Kaggle input root does not exist: {input_root}")

    extracted = find_extracted_sources(input_root, input_hint)
    if extracted:
        return extracted[0]

    bundles = find_resume_bundles(input_root, input_hint)
    if bundles:
        extraction_root = extraction_root or Path(
            tempfile.mkdtemp(prefix="adaptive_fusion_stage2_restore_")
        )
        return extract_bundle(bundles[0], extraction_root)

    available_roots = find_extracted_sources(input_root, "")
    available_bundles = find_resume_bundles(input_root, "")
    details = [str(item.root) for item in available_roots]
    details.extend(str(path) for path in available_bundles)
    available_text = "\n".join(f"  - {item}" for item in details) or "  (none)"
    raise FileNotFoundError(
        "No Stage 2 resume source matched input hint "
        f"{input_hint!r} under {input_root}.\nAvailable Stage 2 sources:\n{available_text}"
    )


def copy_tree(source: Path, destination: Path, overwrite: bool) -> tuple[int, int]:
    copied = 0
    preserved = 0
    if not source.exists():
        return copied, preserved

    for source_path in source.rglob("*"):
        relative = source_path.relative_to(source)
        destination_path = destination / relative
        if source_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
            continue
        if not source_path.is_file():
            continue
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if destination_path.exists() and not overwrite:
            preserved += 1
            continue
        shutil.copy2(source_path, destination_path)
        copied += 1
    return copied, preserved


def restore_stage2(
    source: ResumeSource,
    run_root: Path,
    copy_cache: bool,
    overwrite: bool,
) -> dict[str, Any]:
    run_root.mkdir(parents=True, exist_ok=True)
    folders = ["outputs"]
    if copy_cache:
        folders.append("cache")

    copied_total = 0
    preserved_total = 0
    folder_stats: dict[str, dict[str, int]] = {}
    for folder in folders:
        copied, preserved = copy_tree(
            source.root / folder,
            run_root / folder,
            overwrite=overwrite,
        )
        folder_stats[folder] = {"copied": copied, "preserved": preserved}
        copied_total += copied
        preserved_total += preserved

    manifest = {
        "source": {
            "root": str(source.root),
            "kind": source.kind,
            "completed_summaries": source.completed_summaries,
        },
        "destination": str(run_root),
        "copy_cache": copy_cache,
        "overwrite": overwrite,
        "copied_files": copied_total,
        "preserved_existing_files": preserved_total,
        "folders": folder_stats,
    }
    with (run_root / "restore_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def read_suite(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        suite = yaml.safe_load(handle) or {}
    if not isinstance(suite, dict):
        raise ValueError(f"Suite must be a mapping: {path}")
    return suite


def method_name(method: dict[str, Any]) -> str:
    if method.get("name"):
        return str(method["name"])
    override = method.get("override", {}) or {}
    experiment = override.get("experiment", {}) or {}
    if experiment.get("name"):
        return str(experiment["name"])
    return "method"


def expected_run_keys(suite: dict[str, Any]) -> set[tuple[str, str, str]]:
    datasets = [str(value) for value in suite.get("datasets", [])]
    seeds = [str(value) for value in suite.get("seeds", [])]
    methods = [method_name(value) for value in suite.get("methods", [])]
    if not methods:
        methods = ["adaptive_fusion_full"]
    return {
        (dataset, method, seed)
        for dataset in datasets
        for method in methods
        for seed in seeds
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit_outputs(output_root: Path, suite_path: Path, report_dir: Path) -> dict[str, Any]:
    suite = read_suite(suite_path)
    expected = expected_run_keys(suite)
    observed: dict[tuple[str, str, str], list[Path]] = {}
    valid_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []

    for summary_path in sorted(output_root.rglob("summary.json")):
        summary = read_json(summary_path)
        validation_errors = summary_validation_errors(summary, summary_path)
        if validation_errors:
            invalid_rows.append(
                {
                    "summary_path": str(summary_path),
                    "reason": " | ".join(validation_errors),
                }
            )
            continue
        key = (
            str(summary["dataset"]),
            str(summary["experiment"]),
            str(summary["seed"]),
        )
        observed.setdefault(key, []).append(summary_path)
        row = dict(summary)
        row["summary_path"] = str(summary_path)
        valid_rows.append(row)

    observed_keys = set(observed)
    missing_keys = sorted(expected - observed_keys)
    unexpected_keys = sorted(observed_keys - expected)
    duplicate_items = sorted(
        (key, paths) for key, paths in observed.items() if len(paths) > 1
    )

    missing_rows = [
        {"dataset": dataset, "experiment": experiment, "seed": seed}
        for dataset, experiment, seed in missing_keys
    ]
    unexpected_rows = [
        {"dataset": dataset, "experiment": experiment, "seed": seed}
        for dataset, experiment, seed in unexpected_keys
    ]
    duplicate_rows = [
        {
            "dataset": key[0],
            "experiment": key[1],
            "seed": key[2],
            "count": len(paths),
            "summary_paths": " | ".join(str(path) for path in paths),
        }
        for key, paths in duplicate_items
    ]

    summary_fields = sorted(
        {key for row in valid_rows for key in row},
        key=lambda key: (
            key not in {"dataset", "experiment", "seed"},
            key,
        ),
    )
    if valid_rows:
        write_csv(report_dir / "summary_all_runs.csv", valid_rows, summary_fields)
    else:
        write_csv(
            report_dir / "summary_all_runs.csv",
            [],
            ["dataset", "experiment", "seed", "summary_path"],
        )
    write_csv(
        report_dir / "missing_runs.csv",
        missing_rows,
        ["dataset", "experiment", "seed"],
    )
    write_csv(
        report_dir / "unexpected_runs.csv",
        unexpected_rows,
        ["dataset", "experiment", "seed"],
    )
    write_csv(
        report_dir / "duplicate_runs.csv",
        duplicate_rows,
        ["dataset", "experiment", "seed", "count", "summary_paths"],
    )
    write_csv(
        report_dir / "invalid_summaries.csv",
        invalid_rows,
        ["summary_path", "reason"],
    )

    missing_by_dataset: dict[str, int] = {}
    for dataset, _, _ in missing_keys:
        missing_by_dataset[dataset] = missing_by_dataset.get(dataset, 0) + 1

    report = {
        "output_root": str(output_root),
        "suite": str(suite_path),
        "expected_unique_runs": len(expected),
        "observed_unique_runs": len(observed_keys & expected),
        "missing_unique_runs": len(missing_keys),
        "unexpected_unique_runs": len(unexpected_keys),
        "duplicate_keys": len(duplicate_items),
        "invalid_summaries": len(invalid_rows),
        "missing_by_dataset": missing_by_dataset,
        "complete": (
            not missing_keys
            and not duplicate_items
            and not invalid_rows
            and len(expected) > 0
        ),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "progress_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def create_resume_archive(run_root: Path, archive_path: Path) -> Path:
    if not (run_root / "outputs").is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {run_root / 'outputs'}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(run_root, arcname=run_root.name)
    return archive_path


def print_json(value: dict[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Restore, audit, and archive resumable Kaggle Stage 2 experiments."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    restore = subparsers.add_parser(
        "restore",
        help="Restore a Stage 2 input dataset or resume bundle into writable Kaggle storage.",
    )
    restore.add_argument("--input-root", default="/kaggle/input")
    restore.add_argument("--input-hint", default="adaptive-fusion-stage2-resume-v11")
    restore.add_argument(
        "--run-root",
        default="/kaggle/working/adaptive_fusion_stage2",
    )
    restore.add_argument("--copy-cache", action=argparse.BooleanOptionalAction, default=True)
    restore.add_argument("--overwrite", action="store_true")
    restore.add_argument(
        "--require-source-runs",
        type=int,
        default=None,
        help=(
            "Optional lower bound for valid summaries in the source. "
            "Do not set this to the final suite size when restoring an incomplete "
            "resume dataset."
        ),
    )

    audit = subparsers.add_parser(
        "audit",
        help="Compare valid summary files against all dataset x method x seed combinations.",
    )
    audit.add_argument("--output-root", required=True)
    audit.add_argument("--suite", required=True)
    audit.add_argument("--report-dir", required=True)
    audit.add_argument("--require-complete", action="store_true")

    archive = subparsers.add_parser(
        "archive",
        help="Create stage2_resume_bundle.tar.gz from the writable run root.",
    )
    archive.add_argument("--run-root", required=True)
    archive.add_argument("--archive", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "restore":
        source = discover_resume_source(
            input_root=Path(args.input_root),
            input_hint=args.input_hint,
            extraction_root=Path(args.run_root).parent / "_stage2_bundle_extract",
        )
        print("Selected Stage 2 source:")
        print_json({**asdict(source), "root": str(source.root)})
        if (
            args.require_source_runs is not None
            and source.completed_summaries < args.require_source_runs
        ):
            raise RuntimeError(
                "Selected input contains fewer valid summaries than required: "
                f"{source.completed_summaries}/{args.require_source_runs} valid summaries. "
                "If Kaggle is still Adding data, wait and rerun. Otherwise remove or "
                "lower --require-source-runs, restore this partial source, and use the "
                "audit report to identify runs that must be resumed."
            )
        manifest = restore_stage2(
            source=source,
            run_root=Path(args.run_root),
            copy_cache=args.copy_cache,
            overwrite=args.overwrite,
        )
        print("Restore completed:")
        print_json(manifest)
        return

    if args.command == "audit":
        report = audit_outputs(
            output_root=Path(args.output_root),
            suite_path=Path(args.suite),
            report_dir=Path(args.report_dir),
        )
        print("Stage 2 audit:")
        print_json(report)
        if args.require_complete and not report["complete"]:
            raise SystemExit(2)
        return

    archive_path = create_resume_archive(
        run_root=Path(args.run_root),
        archive_path=Path(args.archive),
    )
    print(f"Created: {archive_path}")


if __name__ == "__main__":
    main()
