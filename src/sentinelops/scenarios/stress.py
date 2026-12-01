"""Stress variants: the same incident under harder conditions.

The proposal evaluates the agents not only on normal scenarios but also under
stress: noisier monitoring, readings that go missing, and faults that overlap.
:func:`stress` turns any scenario into a *stressed copy* using one of five named
variants. A variant changes only two things:

1. **Monitoring quality** - a :class:`~sentinelops.sim.telemetry.NoiseConfig`
   with more noise and/or more missing readings, passed to the environment
   through ``EnvConfig(noise=...)``. Faults and demand stay exactly the same,
   and every agent sees the same noisy readings, so the comparison between
   agents is still paired.
2. **Overlapping faults** - ``extra_faults`` adds faults of other kinds that
   start 30-89 ticks after the scenario's first fault. The shortest timed fault
   lasts 180 ticks, so the incidents always overlap, as in the ``mixed`` family.

The extra fault's random draw depends on the scenario but **not** on the
variant, so ``overlap`` and ``combined`` add the identical fault and differ
only in noise. The models are never trained or tuned on stressed runs, so the
results measure robustness.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from sentinelops.scenarios.families import (
    FAMILIES,
    MIXED_GAP_RANGE,
    Scenario,
    _draw_fault,
)
from sentinelops.sim.env import EnvConfig
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.telemetry import NoiseConfig
from sentinelops.sim.topology import Topology

MAX_EXTRA_FAULTS = 2
"""Most overlapping faults a variant may add."""

_EXTRA_FAULT_STREAM = 1000
"""Offset mixed into the seed of extra fault ``k``, away from ``generate``'s own stream."""


@dataclass(frozen=True, slots=True)
class StressVariant:
    """One way of making a scenario harder.

    Attributes:
        name: Short name, e.g. ``"noisy"``.
        noise: Monitoring noise and missing-reading rate for the run.
        extra_faults: Overlapping faults of other kinds to add (0-2).
    """

    name: str
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    extra_faults: int = 0

    def __post_init__(self) -> None:
        """Reject an impossible number of extra faults.

        Raises:
            ValueError: If ``extra_faults`` is outside 0-2.
        """
        if not 0 <= self.extra_faults <= MAX_EXTRA_FAULTS:
            raise ValueError(
                f"extra_faults must be in 0-{MAX_EXTRA_FAULTS}, got {self.extra_faults}"
            )


_NOISY = NoiseConfig(relative_cv=0.10, fraction_sd=0.03)
_MISSING = NoiseConfig(missing_prob=0.05)
_NOISY_AND_MISSING = NoiseConfig(relative_cv=0.10, fraction_sd=0.03, missing_prob=0.05)

STRESS_VARIANTS: Mapping[str, StressVariant] = MappingProxyType(
    {
        "none": StressVariant("none"),
        "noisy": StressVariant("noisy", _NOISY),
        "missing": StressVariant("missing", _MISSING),
        "overlap": StressVariant("overlap", extra_faults=1),
        "combined": StressVariant("combined", _NOISY_AND_MISSING, extra_faults=1),
    }
)
"""The named variants (read-only). ``none`` reproduces the normal run exactly."""


@dataclass(frozen=True, slots=True)
class StressedScenario:
    """A scenario together with the stress applied to it.

    Attributes:
        scenario: Same family, seed and horizon; extra faults added, sorted by onset.
        variant: The variant's name.
        config: Environment settings to run it with (``EnvConfig(noise=...)``).
    """

    scenario: Scenario
    variant: str
    config: EnvConfig


def _resolve(variant: StressVariant | str) -> StressVariant:
    if isinstance(variant, StressVariant):
        return variant
    if variant not in STRESS_VARIANTS:
        raise ValueError(
            f"unknown stress variant {variant!r}; valid variants: {', '.join(STRESS_VARIANTS)}"
        )
    return STRESS_VARIANTS[variant]


def _extra_fault(scenario: Scenario, faults: list[Fault], k: int, topology: Topology) -> Fault:
    """Draw extra fault number ``k``, overlapping the scenario's first fault."""
    rng = np.random.default_rng(
        [scenario.seed, FAMILIES.index(scenario.family), _EXTRA_FAULT_STREAM + k]
    )
    present = {fault.kind for fault in faults}
    kinds = [kind for kind in FaultKind if kind not in present]
    kind = kinds[int(rng.integers(len(kinds)))]
    first = min(faults, key=lambda fault: fault.onset)
    onset = first.onset + int(rng.integers(*MIXED_GAP_RANGE, endpoint=True))
    used_targets = frozenset(fault.target for fault in faults)
    fault = _draw_fault(kind, onset, rng, topology, used_targets)
    if fault.duration is not None and fault.onset + fault.duration >= scenario.horizon:
        raise ValueError(
            f"extra {kind} fault would last until tick {fault.onset + fault.duration}, "
            f"past the horizon {scenario.horizon}"
        )
    return fault


def stress(
    scenario: Scenario, variant: StressVariant | str, topology: Topology
) -> StressedScenario:
    """Make a stressed copy of ``scenario``.

    Args:
        scenario: The normal scenario.
        variant: A :class:`StressVariant` or the name of one in :data:`STRESS_VARIANTS`.
        topology: The network, for choosing extra fault targets.

    Returns:
        The stressed scenario and the environment settings to run it with. The
        same scenario and variant always give an equal result.

    Raises:
        ValueError: If the variant name is unknown, the scenario has no
            faults, no valid target is left for an extra fault, or a timed
            extra fault would not end before the horizon.
    """
    chosen = _resolve(variant)
    if not scenario.faults:
        raise ValueError("cannot stress a scenario without faults")
    faults = list(scenario.faults)
    for k in range(chosen.extra_faults):
        faults.append(_extra_fault(scenario, faults, k, topology))
    stressed = Scenario(
        family=scenario.family,
        seed=scenario.seed,
        horizon=scenario.horizon,
        faults=tuple(sorted(faults, key=lambda fault: fault.onset)),
    )
    return StressedScenario(stressed, chosen.name, EnvConfig(noise=chosen.noise))


def stress_many(
    scenarios: Iterable[Scenario], variant: StressVariant | str, topology: Topology
) -> list[StressedScenario]:
    """Apply :func:`stress` with the same variant to every scenario.

    Raises:
        ValueError: As for :func:`stress`.
    """
    return [stress(scenario, variant, topology) for scenario in scenarios]
