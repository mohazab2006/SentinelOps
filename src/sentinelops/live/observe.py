"""Turn the lab's Prometheus metrics into the observations agents already understand.

An agent sees a real server exactly as it sees a simulated one: as an
:class:`~sentinelops.sim.telemetry.Observation`. One tick is one second, as in
the simulator, and amounts are queries per second averaged over
:data:`RATE_WINDOW`.

Two readings have no honest source here, so they are reported as missing:

* packet loss needs monitors outside the network, and the lab's only outside
  view is the traffic generator, which judges the agents and must not help them;
* a name that doesn't exist (NXDOMAIN) is counted as a normal reply, because
  from metrics alone it can't be told apart from a user's typo.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping

from sentinelops.sim.actions import ActionUpdate
from sentinelops.sim.telemetry import Observation, ServerTelemetry, SiteTelemetry
from sentinelops.sim.topology import Region, RegionId, Server, ServerId, Site, SiteId, Topology

SITE = SiteId("lab")
SERVERS = (ServerId("dns-1"), ServerId("dns-2"), ServerId("dns-3"))

SERVER_MEMORY_BYTES = 160 * 1024 * 1024
"""Memory limit of one DNS container, as set in ``live/compose.yaml``."""

OUTSTANDING_LIMIT = 2048
"""Queries the load balancer lets wait per server, as set in ``live/dnsdist.conf``."""

RATE_WINDOW = "5s"
"""Window that rates are averaged over: several one-second scrapes, so one can go missing."""

_SITE_QUERIES: Mapping[str, str] = {
    "qps": f"rate(dnsdist_queries[{RATE_WINDOW}])",
    "replies": f"rate(dnsdist_responses[{RATE_WINDOW}])",
    "servfail": f"rate(dnsdist_servfail_responses[{RATE_WINDOW}])",
    "timeouts": f"rate(dnsdist_downstream_timeouts[{RATE_WINDOW}])",
    "no_server": f"rate(dnsdist_no_policy[{RATE_WINDOW}])",
    "p95_ms": f"histogram_quantile(0.95, rate(dnsdist_latency_bucket[{RATE_WINDOW}]))",
    "waiting": "sum(dnsdist_server_outstanding)",
}
_SERVER_QUERIES: Mapping[str, str] = {
    # From the load balancer, so it is still reported when the server is down.
    "served": f"rate(dnsdist_server_responses[{RATE_WINDOW}])",
    "cpu": f'rate(process_cpu_seconds_total{{job="dns"}}[{RATE_WINDOW}])',
    "memory": 'process_resident_memory_bytes{job="dns"}',
}


class BlindError(Exception):
    """The metrics can't be read or are out of date, so nothing may be decided from them."""


def lab_topology() -> Topology:
    """The lab as agents see it: one site with three servers.

    ``capacity_qps`` is a placeholder until the lab is load tested. The rules
    don't use it.
    """
    region = RegionId("traffic")
    return Topology(
        sites={SITE: Site(SITE, "Lab", 0.0, 0.0, SERVERS, OUTSTANDING_LIMIT * len(SERVERS), 2)},
        servers={server: Server(server, SITE, 1000.0) for server in SERVERS},
        regions={region: Region(region, "Test traffic", 0.0, 0.0, 50.0)},
        preferences={region: (SITE,)},
    )


class Prometheus:
    """Reads current values from a Prometheus server.

    Args:
        url: Its address, e.g. ``"http://10.89.53.30:9090"``.
        timeout: Seconds to wait for each answer.
    """

    def __init__(self, url: str, timeout: float = 2.0) -> None:
        """Store the address; nothing is contacted yet."""
        self._url = url.rstrip("/")
        self._timeout = timeout

    def query(self, expression: str) -> dict[str, float]:
        """Evaluate ``expression`` now and return its values by ``server`` label.

        A value without that label is returned under ``""``. Values that are not
        finite numbers, such as a latency when nothing was answered, are left out.

        Raises:
            BlindError: If Prometheus can't be reached or refuses the query.
        """
        address = f"{self._url}/api/v1/query?{urllib.parse.urlencode({'query': expression})}"
        try:
            with urllib.request.urlopen(address, timeout=self._timeout) as response:
                result = json.load(response)["data"]["result"]
            values = {s["metric"].get("server", ""): float(s["value"][1]) for s in result}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise BlindError(f"can't read Prometheus: {error}") from error
        return {server: value for server, value in values.items() if math.isfinite(value)}


def observe(
    prometheus: Prometheus, tick: int, updates: tuple[ActionUpdate, ...] = ()
) -> Observation:
    """Read the lab once.

    Args:
        prometheus: Where to read from.
        tick: The tick to label the observation with.
        updates: Status changes of the agent's actions to pass on.

    Raises:
        BlindError: If the load balancer's metrics are missing or out of date.
    """
    if prometheus.query('up{job="balancer"}').get("") != 1.0:
        raise BlindError("no current metrics from the load balancer")
    site = {name: prometheus.query(q).get("") for name, q in _SITE_QUERIES.items()}
    server = {name: prometheus.query(q) for name, q in _SERVER_QUERIES.items()}

    replies, servfail = site["replies"], site["servfail"]
    timeouts, no_server = site["timeouts"], site["no_server"]
    ok = failed = None
    if (
        replies is not None
        and servfail is not None
        and timeouts is not None
        and no_server is not None
    ):
        ok = max(0.0, replies - servfail)
        failed = servfail + timeouts + no_server

    def one(name: ServerId) -> ServerTelemetry:
        memory = server["memory"].get(name)
        cpu = server["cpu"].get(name)
        return ServerTelemetry(
            cpu=None if cpu is None else min(1.0, cpu),
            mem=None if memory is None else min(1.0, memory / SERVER_MEMORY_BYTES),
            served_qps=server["served"].get(name),
        )

    return Observation(
        tick=tick,
        sites={
            SITE: SiteTelemetry(
                qps=site["qps"],
                p95_latency_ms=site["p95_ms"],
                loss=None,
                queue_depth=site["waiting"],
                ok_replies=ok,
                failed_replies=failed,
                announced=True,
                weight=1.0,
            )
        },
        servers={name: one(name) for name in SERVERS},
        action_updates=updates,
    )
