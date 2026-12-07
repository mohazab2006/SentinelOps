"""Command-line entry point for SentinelOps.

Subcommands:

* ``run`` — run an agent on seeded scenarios of one family and report the
  share of failed legitimate queries per seed.
* ``compare`` — run two agents on the same scenarios in parallel and report
  paired differences with bootstrap confidence intervals.
* ``report-detection`` — measure the detector and the diagnosis network on
  labelled tune-split runs, or (``--final``) on held-out test-split runs at
  the frozen alert threshold.
* ``tune-baseline`` — tune the rules baseline's thresholds on the tuning split.
* ``audit-explanations`` — check every SentinelOps action against the evidence
  it was taken on, and whether that evidence names the injected fault.
* ``experiment`` — run the report's experiments, save their runs, and draw
  every figure and table from them.
* ``incident`` — replay one scenario with several agents and draw how each
  handled its incident.
* ``serve`` — start the operations console API (and the built web console).

More subcommands (replay) are added as they are built.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from sentinelops import __version__
from sentinelops.agent.sentinel import ALERT_THRESHOLD
from sentinelops.baselines.tuning import format_tuning, tune
from sentinelops.detect import IsolationDetector, healthy_windows
from sentinelops.diagnose import fit_network
from sentinelops.eval.audit import audit, format_audit
from sentinelops.eval.dataset import Dataset, build_dataset
from sentinelops.eval.experiments import (
    EXPERIMENTS,
    ExperimentRun,
    load_runs,
    run_experiments,
    save_runs,
)
from sentinelops.eval.figures import FIGURES, draw_incident
from sentinelops.eval.harness import AGENTS, RunResult, make_agent, simulate, summarize
from sentinelops.eval.incident_data import record_incident
from sentinelops.eval.report import (
    detection_report,
    diagnosis_report,
    format_detection,
    format_diagnosis,
)
from sentinelops.eval.runner import comparison_jobs, run_jobs
from sentinelops.eval.splits import SPLIT_SEEDS, Split, split_of
from sentinelops.eval.stats import ALL_FAMILIES, METRICS, compare, format_comparison
from sentinelops.scenarios import FAMILIES, Scenario, generate
from sentinelops.scenarios.families import DEFAULT_HORIZON
from sentinelops.sim.topology import default_topology


def parse_seeds(text: str) -> list[int]:
    """Parse a seed list such as ``"0-4"``, ``"7"`` or ``"0,2,10-12"``.

    Ranges are inclusive. Order is kept and duplicates are dropped.

    Raises:
        argparse.ArgumentTypeError: If the text is not a valid seed list.
    """
    seeds: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        low, dash, high = part.strip().partition("-")
        try:
            first = int(low)
            last = int(high) if dash else first
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid seed list {text!r}") from None
        if first < 0 or last < first:
            raise argparse.ArgumentTypeError(f"invalid seed range {part.strip()!r} in {text!r}")
        for seed in range(first, last + 1):
            if seed not in seen:
                seen.add(seed)
                seeds.append(seed)
    return seeds


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="sentinelops",
        description="AI-assisted diagnosis and self-healing for simulated anycast DNS.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    run = commands.add_parser(
        "run",
        help="run an agent on seeded scenarios and report failed legitimate queries",
        description=(
            "Run an agent on seeded scenarios of one family. Each seed fixes the "
            "fault, the demand and the monitoring noise, so results are reproducible."
        ),
    )
    run.add_argument("--family", required=True, choices=FAMILIES, help="scenario family")
    run.add_argument("--agent", required=True, choices=tuple(AGENTS), help="agent to run")
    run.add_argument(
        "--seeds",
        type=parse_seeds,
        default=[0],
        metavar="LIST",
        help='seeds to run, e.g. "0-4" or "0,3,7-9" (default: 0)',
    )
    run.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help=f"ticks per run (default: {DEFAULT_HORIZON})",
    )
    run.add_argument(
        "--events",
        type=Path,
        metavar="DIR",
        help="also write each run's event log to DIR as JSON Lines",
    )
    run.set_defaults(subparser=run)

    comparison = commands.add_parser(
        "compare",
        help="compare two agents on the same scenarios, with confidence intervals",
        description=(
            "Run a candidate and a baseline agent on the same scenarios, in parallel, "
            "and report the paired difference of every metric with a 95% bootstrap "
            "confidence interval, per family and over all of them."
        ),
    )
    comparison.add_argument("--candidate", default="sentinel", choices=tuple(AGENTS))
    comparison.add_argument("--baseline", default="rules", choices=tuple(AGENTS))
    comparison.add_argument(
        "--split",
        type=Split,
        choices=(Split.TUNE, Split.TEST),
        default=Split.TUNE,
        help="split to run (default: tune); test also needs --final",
    )
    comparison.add_argument(
        "--seeds",
        type=parse_seeds,
        metavar="LIST",
        help="seeds per family, within the split (default: the whole split)",
    )
    comparison.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        metavar="FAMILY",
        help="scenario families to include (default: all)",
    )
    comparison.add_argument(
        "--workers", type=int, metavar="N", help="processes (default: one per CPU core)"
    )
    comparison.add_argument(
        "--final",
        action="store_true",
        help="allow the held-out test split (for the final results only)",
    )
    comparison.set_defaults(subparser=comparison)

    report = commands.add_parser(
        "report-detection",
        help="measure detection and diagnosis on labelled tune-split runs",
        description=(
            "Fit the detector on healthy runs and the diagnosis network on train-split "
            "runs, then score both on tune-split runs, tuning the alert threshold there. "
            "With --final, score held-out test-split runs instead, at the alert "
            "threshold frozen in the agent."
        ),
    )
    report.add_argument(
        "--tune-seeds",
        type=parse_seeds,
        default=parse_seeds("100-105"),
        metavar="LIST",
        help="tune-split seeds to score, per family (default: 100-105)",
    )
    report.add_argument(
        "--train-seeds",
        type=parse_seeds,
        default=parse_seeds("0-9"),
        metavar="LIST",
        help="train-split seeds to fit the network on, per family (default: 0-9)",
    )
    report.add_argument(
        "--healthy-seeds",
        type=parse_seeds,
        default=parse_seeds("0-4"),
        metavar="LIST",
        help="fault-free runs to fit the detector on (default: 0-4)",
    )
    report.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        metavar="FAMILY",
        help="scenario families to include (default: all)",
    )
    report.add_argument(
        "--final",
        action="store_true",
        help="score the held-out test split at the frozen threshold (final results only)",
    )
    report.add_argument(
        "--test-seeds",
        type=parse_seeds,
        metavar="LIST",
        help="test-split seeds to score with --final, per family (default: 1000-1005)",
    )
    report.set_defaults(subparser=report)

    baseline = commands.add_parser(
        "tune-baseline",
        help="tune the rules baseline's thresholds on the tuning split",
        description=(
            "Score the rules baseline with each threshold moved down and up from its "
            "default, then with every move that helped combined, on tune-split runs. "
            "The best setting is the one the 'rules_tuned' agent uses. The test split "
            "is never used."
        ),
    )
    baseline.add_argument(
        "--seeds",
        type=parse_seeds,
        default=list(SPLIT_SEEDS[Split.TUNE]),
        metavar="LIST",
        help="tune-split seeds per family (default: the whole tuning split)",
    )
    baseline.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        metavar="FAMILY",
        help="scenario families to include (default: all)",
    )
    baseline.add_argument(
        "--workers", type=int, default=None, metavar="N", help="processes (default: one per core)"
    )
    baseline.set_defaults(subparser=baseline)

    audit_cmd = commands.add_parser(
        "audit-explanations",
        help="check every SentinelOps action against the evidence it was taken on",
        description=(
            "Run SentinelOps on every scenario of a split and check each action it "
            "sends: is it recorded in an incident, does a fix rest on a diagnosis and "
            "probes, and does that diagnosis name the fault actually injected?"
        ),
    )
    audit_cmd.add_argument(
        "--split",
        type=Split,
        choices=(Split.TUNE, Split.TEST),
        default=Split.TUNE,
        help="split to run (default: tune); test also needs --final",
    )
    audit_cmd.add_argument(
        "--seeds",
        type=parse_seeds,
        metavar="LIST",
        help="seeds per family, within the split (default: the whole split)",
    )
    audit_cmd.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        metavar="FAMILY",
        help="scenario families to include (default: all)",
    )
    audit_cmd.add_argument(
        "--workers", type=int, default=None, metavar="N", help="processes (default: one per core)"
    )
    audit_cmd.add_argument(
        "--final",
        action="store_true",
        help="allow the held-out test split (for the final results only)",
    )
    audit_cmd.set_defaults(subparser=audit_cmd)

    experiment = commands.add_parser(
        "experiment",
        help="run the report's experiments and draw their figures and tables",
        description=(
            "Run the chosen experiments on every scenario family, save their runs as JSON "
            "in OUT/runs, and draw each one's figure (OUT/figures, PNG and PDF) and table "
            "(OUT/tables). Runs shared by two experiments are done once. With --replot, "
            "draw from the saved runs without running anything."
        ),
    )
    experiment.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help=f"experiments to run: {', '.join(EXPERIMENTS)}",
    )
    experiment.add_argument("--all", action="store_true", help="run every experiment")
    experiment.add_argument(
        "--split",
        type=Split,
        choices=(Split.TUNE, Split.TEST),
        default=Split.TUNE,
        help="split to run (default: tune); test also needs --final",
    )
    experiment.add_argument(
        "--seeds",
        type=parse_seeds,
        metavar="LIST",
        help="seeds per family, within the split (default: the whole split)",
    )
    experiment.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        metavar="FAMILY",
        help="scenario families to include (default: all)",
    )
    experiment.add_argument(
        "--workers", type=int, metavar="N", help="processes (default: one per CPU core)"
    )
    experiment.add_argument(
        "--out", type=Path, metavar="DIR", help="output folder (default: results/SPLIT)"
    )
    experiment.add_argument(
        "--replot", action="store_true", help="draw from the runs saved in OUT/runs"
    )
    experiment.add_argument(
        "--final",
        action="store_true",
        help="allow the held-out test split (for the final results only)",
    )
    experiment.set_defaults(subparser=experiment)

    incident = commands.add_parser(
        "incident",
        help="draw how each agent handled one scenario's incident",
        description=(
            "Replay one scenario with each agent and draw its incident: the share of "
            "legitimate queries failed over time, and every action each agent took "
            "(OUT/figures, PNG and PDF; numbers in OUT/tables)."
        ),
    )
    incident.add_argument("family", choices=FAMILIES, help="scenario family")
    incident.add_argument("seed", type=int, help="scenario seed (tune split, or test with --final)")
    incident.add_argument(
        "--agents",
        nargs="+",
        choices=list(AGENTS),
        default=["noop", "rules", "sentinel"],
        metavar="AGENT",
        help="agents to compare, in drawing order (default: noop rules sentinel)",
    )
    incident.add_argument(
        "--out", type=Path, metavar="DIR", help="output folder (default: results/SPLIT)"
    )
    incident.add_argument(
        "--final",
        action="store_true",
        help="allow a seed of the held-out test split (for the final results only)",
    )
    incident.set_defaults(subparser=incident)

    serve = commands.add_parser(
        "serve",
        help="start the operations console API",
        description="Serve the console API and, once built, the web console.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="interface (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    serve.add_argument(
        "--console",
        type=Path,
        default=Path("web/dist"),
        metavar="DIR",
        help="built web console to serve at / (default: web/dist, if it exists)",
    )
    serve.add_argument(
        "--results",
        type=Path,
        default=Path("results/tune"),
        metavar="DIR",
        help="output of `sentinelops experiment` for the evaluation view (default: results/tune)",
    )
    serve.set_defaults(subparser=serve)
    return parser


def _describe(scenario: Scenario) -> str:
    """Summarise a scenario's faults, e.g. ``"crash lon-1 @412"``."""
    return ", ".join(f"{f.kind} {f.target} @{f.onset}" for f in scenario.faults)


def _header(fault_width: int) -> str:
    """Column titles and a rule for the results table."""
    title = f"{'seed':>6}  {'faults':<{fault_width}}  {'failed':>8}  {'actions':>13}  digest"
    return f"{title}\n{'-' * len(title)}"


def _row(result: RunResult, scenario: Scenario, fault_width: int) -> str:
    """One table row: seed, faults, failed share, actions and event-log digest."""
    actions = f"{result.actions_issued} ({result.actions_failed} failed)"
    return (
        f"{result.seed:>6}  {_describe(scenario):<{fault_width}}  "
        f"{result.legit_failure_share:>8.3%}  {actions:>13}  {result.event_digest[:12]}"
    )


def _summary(results: Sequence[RunResult]) -> str:
    """Mean failed share over all runs, with the standard deviation if there are several."""
    shares = [r.legit_failure_share for r in results]
    spread = f" (sd {statistics.stdev(shares):.3%})" if len(shares) > 1 else ""
    return f"mean failed share over {len(shares)} run(s): {statistics.fmean(shares):.3%}{spread}"


def _run(args: argparse.Namespace) -> int:
    """Execute the ``run`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    try:
        make_agent(args.agent)  # fail fast, before any simulation, if it is unavailable
        topology = default_topology()
        scenarios = [generate(args.family, seed, topology, args.horizon) for seed in args.seeds]
        if args.events is not None:
            args.events.mkdir(parents=True, exist_ok=True)
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.error(f"cannot write event logs to {args.events}: {error.strerror}")

    fault_width = max(len("faults"), *(len(_describe(s)) for s in scenarios))
    print(f"family={args.family} agent={args.agent} horizon={args.horizon} ticks")
    print(_header(fault_width))
    results = []
    for scenario in scenarios:
        agent = make_agent(args.agent)  # a fresh agent per run: nothing carries over
        env = simulate(scenario, agent, topology)
        result = summarize(scenario, agent.name, env)
        results.append(result)
        print(_row(result, scenario, fault_width), flush=True)  # rows appear as runs finish
        if args.events is not None:
            path = args.events / f"{args.family}-{args.agent}-seed{scenario.seed}.jsonl"
            path.write_text(env.events.to_jsonl(), encoding="utf-8", newline="\n")
    print(_summary(results))
    return 0


def _seeds_in(split: Split, seeds: Sequence[int]) -> str | None:
    """An error message if any seed is outside ``split``, else ``None``."""
    outside = [seed for seed in seeds if split_of(seed) is not split]
    return f"seeds {outside} are not in the {split} split" if outside else None


def _report_detection(args: argparse.Namespace) -> int:
    """Execute the ``report-detection`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    if args.test_seeds is not None and not args.final:
        parser.error("--test-seeds needs --final: the test split is held out")
    split = Split.TEST if args.final else Split.TUNE
    scored = (args.test_seeds or parse_seeds("1000-1005")) if args.final else args.tune_seeds
    for which, seeds in ((split, scored), (Split.TRAIN, args.train_seeds)):
        if (problem := _seeds_in(which, seeds)) is not None:
            parser.error(problem)
    topology = default_topology()
    threshold = ALERT_THRESHOLD if args.final else None

    def labelled(seeds: Sequence[int], what: str) -> Dataset:
        scenarios = [generate(f, seed, topology) for f in args.families for seed in seeds]
        print(f"labelling {len(scenarios)} {what} runs ...", file=sys.stderr, flush=True)
        return build_dataset(scenarios, topology)

    data = labelled(scored, str(split))
    print("fitting the detector on healthy runs ...", file=sys.stderr, flush=True)
    detector = IsolationDetector(seed=0).fit(healthy_windows(topology, args.healthy_seeds))
    windows = data.windows
    detection = detection_report(
        detector.score(windows.features), windows.fault, windows.kind, threshold=threshold
    )
    network = fit_network(labelled(args.train_seeds, "train"))
    print("diagnosing ...", file=sys.stderr, flush=True)
    diagnosis = diagnosis_report(network, data, topology)

    seeds = ",".join(map(str, scored))
    print(f"{split} seeds {seeds} | families: {' '.join(args.families)}")
    print(
        f"detector fitted on {len(args.healthy_seeds)} healthy runs, network on "
        f"{len(args.train_seeds)} train seeds per family"
    )
    if threshold is not None:
        print(f"alert threshold frozen at {threshold} (tuned on the tune split)")
    print()
    print(format_detection(detection))
    print()
    print(format_diagnosis(diagnosis))
    return 0


def _audit_explanations(args: argparse.Namespace) -> int:
    """Execute the ``audit-explanations`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    if args.split is Split.TEST and not args.final:
        parser.error("the test split is held out; pass --final to use it for the final results")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    seeds = args.seeds if args.seeds is not None else list(SPLIT_SEEDS[args.split])
    if (problem := _seeds_in(args.split, seeds)) is not None:
        parser.error(problem)

    def progress(done: int, total: int) -> None:
        end = "" if done < total else "\n"
        print(f"\rauditing: {done}/{total} runs", end=end, file=sys.stderr, flush=True)

    runs = audit(args.families, seeds, workers=args.workers, progress=progress)
    families = " ".join(args.families)
    print(f"{args.split} split, {len(seeds)} seeds per family | families: {families}")
    print(format_audit(runs))
    return 0


def _tune_baseline(args: argparse.Namespace) -> int:
    """Execute the ``tune-baseline`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    if (problem := _seeds_in(Split.TUNE, args.seeds)) is not None:
        parser.error(problem)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    def progress(done: int, total: int) -> None:
        end = "" if done < total else "\n"
        print(f"\rtuning: {done}/{total} runs", end=end, file=sys.stderr, flush=True)

    rows = tune(args.families, args.seeds, workers=args.workers, progress=progress)
    print(f"tune seeds {len(args.seeds)} per family | families: {' '.join(args.families)}")
    print(format_tuning(rows))
    return 0


def _compare(args: argparse.Namespace) -> int:
    """Execute the ``compare`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    if args.candidate == args.baseline:
        parser.error("the candidate and the baseline must be different agents")
    if args.split is Split.TEST and not args.final:
        parser.error("the test split is held out; pass --final to use it for the final results")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    seeds = args.seeds if args.seeds is not None else list(SPLIT_SEEDS[args.split])
    if (problem := _seeds_in(args.split, seeds)) is not None:
        parser.error(problem)
    try:
        for name in (args.candidate, args.baseline):
            make_agent(name)  # fail fast if an agent is unavailable
    except ValueError as error:
        parser.error(str(error))
    topology = default_topology()
    scenarios = [generate(family, seed, topology) for family in args.families for seed in seeds]
    jobs = comparison_jobs(scenarios, (args.candidate, args.baseline))

    def progress(done: int, total: int) -> None:
        end = "" if done < total else "\n"
        print(f"\r{done}/{total} runs", end=end, file=sys.stderr, flush=True)

    print(f"running {len(jobs)} runs ...", file=sys.stderr, flush=True)
    results = run_jobs(jobs, workers=args.workers, progress=progress)
    print(
        f"{args.candidate} vs {args.baseline} | {args.split} split, {len(seeds)} seeds per family"
        f" | families: {' '.join(args.families)}"
    )
    for metric in METRICS:
        differences = compare(results, args.candidate, args.baseline, metric)
        print()
        overall = differences[ALL_FAMILIES]
        if overall.candidate_mean == overall.baseline_mean == 0.0:  # counts: never negative
            print(f"{metric}: 0 for both agents in every run")
            continue
        print(metric)
        table = format_comparison(
            differences, args.candidate, args.baseline, percent=metric == "failure_share"
        )
        print(table.rsplit("\n", 1)[0])  # the footnote once, below
    print()
    print("* the interval excludes 0: the difference is unlikely to be luck of the seeds")
    return 0


def _experiment(args: argparse.Namespace) -> int:
    """Execute the ``experiment`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    if args.all == bool(args.names):
        parser.error("name the experiments to run, or pass --all (not both)")
    unknown = [name for name in args.names if name not in EXPERIMENTS]
    if unknown:
        parser.error(f"unknown experiments {unknown}; valid: {', '.join(EXPERIMENTS)}")
    names = list(EXPERIMENTS) if args.all else list(dict.fromkeys(args.names))
    if args.split is Split.TEST and not args.final:
        parser.error("the test split is held out; pass --final to use it for the final results")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    seeds = args.seeds if args.seeds is not None else list(SPLIT_SEEDS[args.split])
    if (problem := _seeds_in(args.split, seeds)) is not None:
        parser.error(problem)
    out: Path = args.out if args.out is not None else Path("results") / args.split
    if args.replot:
        runs = {}
        for name in names:
            path = out / "runs" / f"{name}.json"
            if not path.is_file():
                parser.error(f"no saved runs at {path}; run the experiment first")
            runs[name] = load_runs(path)[1]
    else:

        def progress(name: str, done: int, total: int) -> None:
            end = "" if done < total else "\n"
            print(f"\r{name}: {done}/{total} runs", end=end, file=sys.stderr, flush=True)

        def save(name: str, done: list[ExperimentRun]) -> None:
            save_runs(out / "runs" / f"{name}.json", name, done)

        families = " ".join(args.families)
        print(
            f"{args.split} split, {len(seeds)} seeds per family | families: {families}",
            file=sys.stderr,
            flush=True,
        )
        runs = run_experiments(
            names, args.families, seeds, workers=args.workers, progress=progress, done=save
        )
    for name in names:
        for path in FIGURES[name](runs[name], out):
            print(path.as_posix())
    return 0


def _incident(args: argparse.Namespace) -> int:
    """Execute the ``incident`` subcommand."""
    parser: argparse.ArgumentParser = args.subparser
    split = split_of(args.seed)
    if split is Split.TEST and not args.final:
        parser.error("the test split is held out; pass --final to use it for the final results")
    if split is not Split.TUNE and split is not Split.TEST:
        parser.error(
            f"seed {args.seed} is not in the tune or test split (the models learn from train)"
        )
    agents = list(dict.fromkeys(args.agents))
    try:
        made = [make_agent(name) for name in agents]  # fail fast if one is unavailable
    except ValueError as error:
        parser.error(str(error))
    topology = default_topology()
    scenario = generate(args.family, args.seed, topology)
    if not scenario.faults:
        parser.error(f"{args.family} seed {args.seed} has no fault to draw")
    out: Path = args.out if args.out is not None else Path("results") / split
    series = []
    for name, agent in zip(agents, made, strict=True):
        print(f"replaying {args.family} {args.seed} with {name} ...", file=sys.stderr, flush=True)
        series.append(record_incident(scenario, agent, topology))
    for path in draw_incident(series, out):
        print(path.as_posix())
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Execute the ``serve`` subcommand."""
    import uvicorn

    from sentinelops.api.app import create_app

    if not args.console.is_dir():
        print(
            f"note: no built console at {args.console}; serving the API only "
            "(build it with `npm run build` in web/, or pass --console DIR)",
            file=sys.stderr,
        )
    app = create_app(
        static_dir=args.console, fit_models_at_startup=True, runs_dir=args.results / "runs"
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` on success. Invalid arguments exit with status 2.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "report-detection":
        return _report_detection(args)
    if args.command == "tune-baseline":
        return _tune_baseline(args)
    if args.command == "audit-explanations":
        return _audit_explanations(args)
    if args.command == "experiment":
        return _experiment(args)
    if args.command == "incident":
        return _incident(args)
    if args.command == "serve":
        return _serve(args)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
