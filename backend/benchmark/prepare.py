"""Command line for preparing benchmark data.

    python -m benchmark.prepare <command> --help

Nothing here prints passage text, question wording or grades of single items.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from benchmark import (
    annotation,
    completion,
    diagnostics,
    pooling,
    questions,
    runner,
    workspace,
)
from benchmark.integrity import DatasetError
from benchmark.loader import load_labels
from benchmark.plan import DEFAULT_PLAN, load_test_plan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmark.prepare")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--public-dir", type=Path, default=runner.PUBLIC_DIR)
        sub.add_argument("--private-dir", type=Path, default=runner.DATA_DIR)
        sub.add_argument("--hash-record", type=Path)
        sub.add_argument("--allow-test", action="store_true")
        return sub

    def split_command(name, help_text):
        sub = command(name, help_text)
        sub.add_argument("--split", choices=workspace.SPLITS, required=True)
        return sub

    command("init", "create the private directories")
    command("validate", "check everything present")

    sub = split_command("check-drafts", "check private draft questions")
    sub.add_argument("--drafts", type=Path)
    sub.add_argument("--sources", type=Path, help="directory of <paper_id>.txt")

    sub = command("record", "add new private files to the hash record")
    sub.add_argument("--version", required=True)
    sub.add_argument("files", type=Path, nargs="+")

    sub = split_command("pool", "pool the top 20 of stored runs")
    sub.add_argument("--runs", type=Path, nargs="+", required=True)
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--writer-passages", type=Path)
    sub.add_argument("--supplementary-to", type=Path, metavar="LABELS")
    sub.add_argument("--allow-partial", action="store_true")
    sub.add_argument("--test-plan", type=Path,
                     help="committed plan; always read for the test split")

    sub = command("sheet", "make one annotator's blind sheet")
    sub.add_argument("--pool", type=Path, required=True)
    sub.add_argument("--annotator", required=True)
    sub.add_argument("--label-version", required=True)
    sub.add_argument("--exploratory", action="store_true",
                     help="annotate a partial pool; never official")

    sub = command("submit", "freeze a filled sheet as original annotations")
    sub.add_argument("sheet", type=Path)

    sub = split_command("agreement", "kappa and disagreements, before discussion")
    sub.add_argument("--label-version", required=True)
    # Default: every original file of the split, as a label version needs them all.
    sub.add_argument("--files", type=Path, nargs="+")

    sub = split_command("adjudicate", "write the joint adjudication file")
    sub.add_argument("--agreement", type=Path, required=True)
    sub.add_argument("--previous", type=Path, metavar="LABELS")

    sub = split_command("labels", "build a label version")
    sub.add_argument("--adjudication", type=Path, required=True)
    sub.add_argument("--annotation-version", required=True)

    sub = command("status", "planned test evaluations still outstanding")
    sub.set_defaults(split="test")
    sub.add_argument("--labels", type=Path, required=True)
    sub.add_argument("--test-plan", type=Path,
                     help="committed plan")

    command("splade-report", "non-zero dimensions of the SPLADE passage vectors") \
        .add_argument("--device", choices=("cpu", "mps", "cuda"))

    return parser


def _dataset(args):
    private = args.private_dir
    return runner.load_dataset(runner.DatasetPaths(
        public_dir=args.public_dir,
        private_dir=private,
        hash_record=args.hash_record or args.public_dir / "private_hashes.json",
        split=args.split,
        questions=private / args.split / "questions.json",
        dev_questions=private / "dev" / "questions.json",
    ), allow_test=args.allow_test)


def _labels(args, dataset, path):
    if path is None:
        return None
    return load_labels(
        path, dataset.corpus, dataset.questions,
        workspace.label_sources(args.private_dir, path), allow_test=args.allow_test,
    )


def _run(args) -> int:
    private = args.private_dir
    record = args.hash_record or args.public_dir / "private_hashes.json"

    if args.command == "init":
        for path in workspace.init(private):
            print(path)
    elif args.command == "validate":
        problems, checked = workspace.validate(
            args.public_dir, private, allow_test=args.allow_test
        )
        print("checked:", ", ".join(checked) or "nothing")
        for problem in problems:
            print("problem:", problem)
        return 1 if problems else 0
    elif args.command == "check-drafts":
        if args.split == "test" and not args.allow_test:
            raise DatasetError(["test drafts need --allow-test"])
        drafts = questions.load_drafts(
            args.drafts or private / args.split / "question_drafts.json"
        )
        if drafts.split != args.split:
            raise DatasetError(["the draft file is for the other split"])
        sources = args.sources and questions.read_sources(args.sources)
        problems = questions.check_drafts(drafts, sources)
        filled = sum(1 for q in drafts.questions if q.question.strip())
        print(f"{len(drafts.questions)} slots, {filled} drafted")
        for problem in problems:
            print("problem:", problem)
        return 1 if problems else 0
    elif args.command == "record":
        if not args.allow_test and any(
            "test" in f.resolve().relative_to(private.resolve()).as_posix()
            for f in args.files if f.resolve().is_relative_to(private.resolve())
        ):
            raise DatasetError(["recording a test file needs --allow-test"])
        for name in workspace.add_hashes(record, private, args.files, args.version):
            print("recorded", name)
    elif args.command == "pool":
        dataset = _dataset(args)
        writer = args.writer_passages
        plan_path = args.test_plan or (
            DEFAULT_PLAN if args.split == "test" else None
        )
        print(pooling.build_pool(
            dataset, args.runs, private, seed=args.seed,
            writer_passages=None if writer is None else workspace.read_json(writer),
            supplementary_to=_labels(args, dataset, args.supplementary_to),
            allow_partial=args.allow_partial,
            plan=None if plan_path is None else load_test_plan(plan_path),
        ))
    elif args.command == "sheet":
        pool = workspace.read_json(args.pool / "pool.json")
        if pool["split"] == "test" and not args.allow_test:
            raise DatasetError(["a test sheet needs --allow-test"])
        print(annotation.make_sheet(
            args.pool, private, args.annotator, args.label_version,
            exploratory=args.exploratory,
        ))
    elif args.command == "submit":
        sheet = workspace.read_json(args.sheet)
        if sheet["split"] == "test" and not args.allow_test:
            raise DatasetError(["a test sheet needs --allow-test"])
        print(annotation.submit(args.sheet, private))
    elif args.command == "agreement":
        if args.split == "test" and not args.allow_test:
            raise DatasetError(["test annotations need --allow-test"])
        path = annotation.freeze_agreement(
            args.files or workspace.original_files(private, args.split),
            private, args.split, args.label_version,
        )
        result = workspace.read_json(path)
        print(path)
        print(f"linear weighted kappa: {result['linear_weighted_kappa']}, "
              f"{result['judgments']} judgments, "
              f"{len(result['disagreements'])} disagreements")
    elif args.command == "adjudicate":
        dataset = _dataset(args)
        print(annotation.adjudication_template(
            dataset, private, args.agreement,
            previous=_labels(args, dataset, args.previous),
        ))
    elif args.command == "labels":
        print(annotation.build_labels(
            _dataset(args), private, args.adjudication, args.annotation_version,
            allow_test=args.allow_test,
        ))
    elif args.command == "status":
        if not args.allow_test:
            raise DatasetError(["benchmark status reads test labels: --allow-test"])
        dataset = _dataset(args)
        status = completion.benchmark_status(
            private, _labels(args, dataset, args.labels),
            load_test_plan(args.test_plan or DEFAULT_PLAN),
        )
        print(workspace.dump(status))
        return 0 if status["benchmark_complete"] else 1
    elif args.command == "splade-report":
        print(diagnostics.corpus_report(args.public_dir, private, args.device))

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run(_parser().parse_args(argv))
    except (DatasetError, runner.RunError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
