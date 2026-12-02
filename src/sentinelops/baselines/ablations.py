"""Ablations: SentinelOps with one of its parts replaced by a simpler one.

Each ablation is the full agent except for one part, so comparing it with the
full agent on the same scenarios measures what that part is worth:

* :class:`FixedProbeOrderAgent` runs its probes in a fixed order (the site's
  probes, then each server's) instead of the most informative probe first. The
  budget and the stopping rule stay the same: it still stops once it is sure
  enough to act or has used six probes.
* :class:`LocalForecastAgent` ranks actions by the failed queries they save at
  the incident's own site only. The full agent also counts the queries a site's
  traffic fails *elsewhere*: a withdrawal moves the site's traffic onto its
  neighbours, which may not have room for it.

Both take the same models as the full agent, so the only difference in a
paired comparison is the ablated part.
"""

from __future__ import annotations

import dataclasses

from sentinelops.agent.sentinel import SentinelAgent, SentinelConfig, SentinelModels
from sentinelops.diagnose.inference import Belief
from sentinelops.diagnose.probing import (
    DEFAULT_MAX_PROBES,
    ProbeChoice,
    StopReason,
    candidate_probes,
)
from sentinelops.plan.ranking import RankingConfig
from sentinelops.policy.rules import RuleSet
from sentinelops.sim.probes import ProbeRequest


def fixed_order_probe(
    belief: Belief,
    order: tuple[ProbeRequest, ...],
    *,
    probes_used: int,
    confidence: float,
    max_probes: int = DEFAULT_MAX_PROBES,
) -> ProbeChoice:
    """The next probe of a fixed order, with the full agent's budget and stopping rule.

    Args:
        belief: The current belief about the site.
        order: The probes to run, in order (:func:`candidate_probes` for the site).
        probes_used: Probes already spent on the incident.
        confidence: Best-hypothesis probability at which to stop and act.
        max_probes: The probe budget for one incident.

    Returns:
        Stop when confident or when the budget or the order is used up;
        otherwise the next probe in ``order``.
    """
    if belief.best()[1] >= confidence:
        return ProbeChoice(None, StopReason.CONFIDENT)
    if probes_used >= min(max_probes, len(order)):
        return ProbeChoice(None, StopReason.BUDGET)
    return ProbeChoice(order[probes_used], None)


class FixedProbeOrderAgent(SentinelAgent):
    """SentinelOps with probes in a fixed order instead of by expected information gain."""

    name = "fixed_probes"

    def _next_probe(self, belief: Belief, probes_used: int) -> ProbeChoice:
        assert self._topology is not None
        return fixed_order_probe(
            belief,
            candidate_probes(belief.site, self._topology),
            probes_used=probes_used,
            confidence=self._confidence(belief),
        )


class LocalForecastAgent(SentinelAgent):
    """SentinelOps that counts only the incident site's failed queries when ranking actions.

    Args:
        models: As for :class:`SentinelAgent`.
        config: As for :class:`SentinelAgent`; its ranking is made site-local.
        policy: As for :class:`SentinelAgent`.
    """

    name = "local_forecast"

    def __init__(
        self,
        models: SentinelModels | None = None,
        config: SentinelConfig | None = None,
        *,
        policy: RuleSet | None = None,
    ) -> None:
        """Store the settings, with a site-local ranking; call :meth:`reset` before acting."""
        config = config or SentinelConfig()
        ranking = dataclasses.replace(config.ranking or RankingConfig(), local_only=True)
        super().__init__(models, dataclasses.replace(config, ranking=ranking), policy=policy)
