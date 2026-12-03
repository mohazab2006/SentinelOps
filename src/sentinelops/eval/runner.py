"""Run many episodes in parallel, one process per CPU core.

Each episode is independent and deterministic in its scenario, so a list of
jobs can be spread over worker processes and the results put back in job
order: the output is identical to running the jobs one after the other (the
event-log digests prove it), only faster.

SentinelOps' models take minutes to fit. They are fitted once, in the parent
process, and sent to every worker when it starts, rather than fitted again in
each worker.

Read-only mappings (``MappingProxyType``) cannot be pickled by default, and the
topology, the diagnosis network and :class:`~sentinelops.eval.harness.RunResult`
all hold some; importing this module registers a reducer that sends them as
plain dictionaries and rebuilds the read-only view on arrival.
"""

from __future__ import annotations

import copyreg
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from types import MappingProxyType
from typing import Any, TypeVar

from sentinelops.agent.base import Agent
from sentinelops.agent.sentinel import SentinelAgent, SentinelModels, default_models
from sentinelops.eval.harness import RunResult, agent_class, make_agent, simulate, summarize
from sentinelops.scenarios import Scenario
from sentinelops.sim.env import EnvConfig
from sentinelops.sim.topology import default_topology

MAX_WORKERS = 61
"""Most worker processes a pool may have (the limit on Windows)."""

J = TypeVar("J")
R = TypeVar("R")


def _mapping_proxy(items: Mapping[Any, Any]) -> MappingProxyType[Any, Any]:
    """Rebuild a read-only mapping after unpickling."""
    return MappingProxyType(dict(items))


def _reduce_mapping_proxy(
    proxy: MappingProxyType[Any, Any],
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    return _mapping_proxy, (dict(proxy),)


copyreg.pickle(MappingProxyType, _reduce_mapping_proxy)


@dataclass(frozen=True, slots=True)
class Job:
    """One episode to run on the default topology.

    Attributes:
        scenario: The scenario.
        agent: Name of the agent (a key of :data:`~sentinelops.eval.harness.AGENTS`).
        config: Realism settings of the simulation; ``None`` uses the defaults.
    """

    scenario: Scenario
    agent: str
    config: EnvConfig | None = None


def comparison_jobs(
    scenarios: Iterable[Scenario], agents: Sequence[str], config: EnvConfig | None = None
) -> list[Job]:
    """One job per (scenario, agent), scenario by scenario, so every agent faces the same runs."""
    return [Job(scenario, agent, config) for scenario in scenarios for agent in agents]


_worker_models: SentinelModels | None = None


def _install_models(models: SentinelModels | None) -> None:
    """Worker start-up: keep the models fitted by the parent."""
    global _worker_models
    _worker_models = models


def uses_models(agent: str) -> bool:
    """Whether the agent called ``agent`` is SentinelOps or an ablation of it (needs its models)."""
    return issubclass(agent_class(agent), SentinelAgent)


def new_agent(name: str) -> Agent:
    """A fresh agent called ``name``.

    SentinelOps and its ablations get the models sent by the parent if there are any.
    """
    if _worker_models is not None and uses_models(name):
        agent: Agent = agent_class(name)(_worker_models)
        return agent
    return make_agent(name)


def run_job(job: Job) -> RunResult:
    """Run one job with a fresh agent (:func:`new_agent`) and score it."""
    env = simulate(job.scenario, new_agent(job.agent), default_topology(), config=job.config)
    return summarize(job.scenario, job.agent, env)


def run_parallel(
    fn: Callable[[J], R],
    jobs: Sequence[J],
    *,
    workers: int | None = None,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    progress: Callable[[int, int], None] | None = None,
) -> list[R]:
    """Apply ``fn`` to every job on a pool of processes; results are in job order.

    Args:
        fn: A module-level function (it is sent to the workers by name).
        jobs: Picklable jobs.
        workers: Processes to use; ``None`` uses one per CPU core, at most one
            per job. ``1`` runs everything in this process, without a pool.
        initializer: Called once in each worker (and once here if ``workers``
            is 1) with ``initargs``.
        initargs: Arguments of ``initializer``.
        progress: Called with ``(done, total)`` each time a job finishes.

    Raises:
        ValueError: If ``workers`` is below 1.
    """
    if workers is not None and workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    total = len(jobs)
    count = min(workers or os.cpu_count() or 1, max(total, 1), MAX_WORKERS)
    if count == 1:
        if initializer is not None:
            initializer(*initargs)
        results = []
        for done, job in enumerate(jobs, start=1):
            results.append(fn(job))
            if progress is not None:
                progress(done, total)
        return results
    slots: list[R | None] = [None] * total
    # "spawn" everywhere: the same start-up on Linux, macOS and Windows.
    with ProcessPoolExecutor(
        count, mp_context=get_context("spawn"), initializer=initializer, initargs=initargs
    ) as pool:
        futures = {pool.submit(fn, job): index for index, job in enumerate(jobs)}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                slots[futures[future]] = future.result()
                if progress is not None:
                    progress(done, total)
        except BaseException:  # a failed job or Ctrl+C: do not start the rest
            pool.shutdown(cancel_futures=True)
            raise
    return slots  # type: ignore[return-value]  # every slot is filled


def run_with_models(
    fn: Callable[[J], R],
    jobs: Sequence[J],
    agents: Iterable[str],
    *,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[R]:
    """:func:`run_parallel` for jobs that create agents with :func:`new_agent`.

    If any of ``agents`` is SentinelOps or an ablation of it, the default
    models are fitted here first (or reused if this process already has them)
    and sent to every worker.

    Args:
        fn: A module-level function that runs one job.
        jobs: Picklable jobs.
        agents: Names of the agents the jobs run.
        workers: As for :func:`run_parallel`.
        progress: As for :func:`run_parallel`.
    """
    needs_models = any(uses_models(agent) for agent in agents)
    models = default_models() if needs_models else None
    return run_parallel(
        fn,
        jobs,
        workers=workers,
        initializer=_install_models,
        initargs=(models,),
        progress=progress,
    )


def run_jobs(
    jobs: Sequence[Job],
    *,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[RunResult]:
    """Run episodes in parallel; results are in job order (see :func:`run_with_models`)."""
    agents = {job.agent for job in jobs}
    return run_with_models(run_job, jobs, agents, workers=workers, progress=progress)
