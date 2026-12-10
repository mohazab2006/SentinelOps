# Architecture

## Overview

SentinelOps is an agent that operates a simulated anycast DNS network. Every
simulated second it reads noisy telemetry from each site, decides whether
something is wrong (**detect**), works out the most likely cause (**diagnose**),
compares candidate repairs by simulating each one forward (**plan**), checks
whether operator policy lets it act (**authorise**), carries out the chosen
action (**execute**), confirms that service has really recovered (**verify**),
and then either returns traffic gradually (**restore**) or hands the incident to
an engineer with a written report (**escalate**). The same seeded incidents are
also given to a simple threshold-rule agent so the two can be compared fairly.

## Anycast DNS in 60 seconds

A DNS operator can announce the *same* service address from many sites at once.
This is called anycast. Internet routing sends each client to the nearest site
that is currently announcing the address. The set of clients a site serves is
its *catchment*.

If a site is broken, the operator can **withdraw** it: the site stops announcing
the address and its whole catchment moves to each client's next-nearest site.
That removes the broken site from the path, but the neighbour now carries its
own traffic plus the moved traffic. If the neighbour lacks the capacity, its
queue fills and it starts failing queries too. A good repair therefore depends
on the state of the *whole* network, not only the broken site.

## The simulated network

The simulator models six sites, each with two DNS servers behind a bounded
queue.

| Site ID | City | Servers |
|---|---|---|
| `ott` | Ottawa | `ott-1`, `ott-2` |
| `yyz` | Toronto | `yyz-1`, `yyz-2` |
| `lon` | London | `lon-1`, `lon-2` |
| `fra` | Frankfurt | `fra-1`, `fra-2` |
| `par` | Paris | `par-1`, `par-2` |
| `sin` | Singapore | `sin-1`, `sin-2` |

- **Time.** One tick is one simulated second. Rates are per tick, so a rate is
  the same number as queries per second (qps).
- **Servers.** Each server has a capacity: the most queries it can answer per
  tick when healthy.
- **Queues.** Each site has a queue with a fixed limit and a timeout. Queries
  that arrive when the queue is full are dropped; queries that wait longer than
  the timeout fail.
- **Client regions.** Demand comes from client regions (for example `na-east`
  or `eu-west`), each with a mean legitimate query rate. Every region has a
  routing preference list of sites, nearest first; its traffic goes to the first
  site on the list that is announcing.
- **Failed queries.** A query fails if it is *rejected* by a rate limit,
  dropped by queue *overflow*, *timed out* in the queue, or *lost* on the
  network path.

## The agent loop

```mermaid
flowchart LR
  T[Telemetry] --> D[Detect<br/>Isolation Forest] --> G[Diagnose<br/>Bayesian network + probes]
  G --> P[Plan<br/>forecast actions] --> A{Policy}
  A -- allow --> X[Execute] --> V[Verify] --> R[Restore gradually]
  A -- needs approval --> H[Human approves] --> X
  A -- block / unsure --> E[Escalate with handoff]
  V -- fails --> G
```

- **Detect** scores windows of site telemetry with an Isolation Forest trained
  on healthy behaviour and raises an alert when a site looks unusual.
- **Diagnose** keeps a probability for each possible fault using a Bayesian
  network, and chooses diagnostic probes that are expected to reduce
  uncertainty the most per second spent. "Healthy" stays one of the answers:
  if the probes find nothing wrong, the alert was false and the incident
  closes. Each server's own readings then rule out server faults that cannot
  be true: a server whose memory is normal is not leaking, and one that still
  answers queries is not down. Without this check, a site overloaded by a
  neighbour's traffic looked like a broken server. The agent probes until the
  likeliest fault reaches 90%, or 99% when its fix is a repair: a repair takes
  hundreds of ticks and a probe a few, and one DNS probe to a crashed server
  that times out by chance otherwise reads as dead hardware. A site whose
  alert was false is held quiet for a while, but only while its readings still
  look healthy to the network, so on noisy monitoring that keeps every site
  above the detector's threshold a real fault is still caught at once.
- **Plan** forecasts the network's queues over a short horizon for each candidate
  action and each plausible fault, and ranks actions by the failed queries they
  are expected to prevent minus a penalty for disruption. When several sites
  have incidents at once, the most urgent or costly one is planned first and
  each is planned with the others' faults and chosen actions in view.
- **Policy** is a rule-based system that decides, for each proposed action,
  whether it is allowed, blocked, or needs a human's approval. The simulator
  enforces it on every agent alike: a blocked action never runs, and one that
  needs approval waits until a human (or, in experiments, a scripted approver
  with a fixed delay) answers.
- **Verify** requires recovery checks to hold for several consecutive ticks;
  traffic then returns in steps and is rolled back if errors come back.
- **Escalate** produces a handoff report for an engineer when the agent cannot
  or may not fix the problem itself (`agent/handoff.py`), built only from the
  incident's evidence: its probes, action updates, latest checks and the
  actions the policy held back.

In the console, the person approving is the operator: approval requests appear
in the Approvals panel, and an answer reaches the simulator before its next
tick.

Each alerting site gets an **incident** that moves through these phases
(`agent/incident.py`), with every step and its reason kept for the console and
the handoff report:

```mermaid
stateDiagram-v2
  [*] --> Diagnosing: alert persists
  Diagnosing --> Planning: confident, or probing stops paying
  Planning --> Planning: waiting is best (plan again later)
  Planning --> AwaitingApproval: action needs approval
  Planning --> Executing
  AwaitingApproval --> Executing: approved
  AwaitingApproval --> Planning: rejected
  Executing --> Verifying: fix succeeded
  Executing --> Restoring: site withdrawn
  Executing --> Diagnosing: action failed
  Verifying --> Resolved: checks pass
  Verifying --> Diagnosing: checks fail
  Restoring --> Resolved: back at 100% and healthy
  Planning --> Resolved: site went quiet
  Planning --> Diagnosing: rate-limited site reads as a new fault
  Restoring --> Escalated: restores keep rolling back
  Diagnosing --> Escalated: fixes keep failing
```

A rate limit is a mitigation rather than a fix, so the agent keeps it and
watches the site, lifting it once the site is quiet. The queries a limit drops
look like an outage in the site's readings, so while it holds, the diagnosis
behind it stands; readings that come to point to a fault needing a restart or a
repair are checked with probes before anything is done. A withdrawn site first
gets the fix for its diagnosed fault (restart or repair the server, or repair
the site), then comes back gradually. A fault that returns
soon after a fix is not given the same fix again.

## Module map

All code lives in the `sentinelops` package under `src/`; `cli.py` is the
`sentinelops` command line (`run`, `report-detection`, `tune-baseline`,
`audit-explanations`, `compare`, `experiment`, `incident`, `serve`).

| Package | Modules | Responsibility | Owner |
|---|---|---|---|
| `sim` | `topology`, `traffic`, `site`, `telemetry`, `probes`, `actions`, `calendar`, `events`, `env` | Topology, routing, traffic, queues, telemetry, probes, actions, the event log and the simulation engine | Mohamed |
| `sim` (faults) | `faults` | Fault kinds and their effects on the network | Yassin |
| `scenarios` | `families`, `stress` | Seeded fault scenario families; stressed copies with noisier or missing readings and an overlapping fault | Yassin |
| `detect` | `features`, `isolation`, `thresholds` | Telemetry window features, Isolation Forest anomaly detection, alert threshold tuning | Yassin |
| `diagnose` | `bn`, `inference`, `probing` | Bayesian network diagnosis and probe selection | Mohamed |
| `plan` | `forecast`, `ranking` | Recovery forecasting and incident prioritisation | Mohamed |
| `policy` | `rules`, `presets`, `approvals` | Policy rules, autonomy presets and maintenance holds, approvals | Yassin |
| `verify` | `checklist`, `restore` | Recovery checks and gradual restoration with rollback | Yassin |
| `agent` | `base`, `incident`, `sentinel` | The agent interface and the SentinelOps agent that wires the loop together | Mohamed |
| `agent` (handoff) | `handoff` | Engineer handoff reports | Yassin |
| `baselines` | `rules_agent` | Threshold-rule baseline agent | Yassin |
| `baselines` (ablations) | `ablations` | SentinelOps with fixed probe order, or site-local forecasts | Mohamed |
| `baselines` (tuning) | `tuning` | Tuning the rules baseline's thresholds on the tuning split | Mohamed |
| `eval` | `harness`, `splits`, `dataset`, `report`, `runner`, `stats`, `experiments`, `figures` | Experiment harness, train/tune/test splits, labelled data, detection report, parallel runner, statistics, report experiments and figures | Mohamed |
| `eval` (audit) | `audit` | Explanation audit: each SentinelOps action checked against its incident record and the injected faults | Mohamed |
| `eval` (presets, incidents) | `presets`, `incident_data` | The autonomy-preset experiment; before-and-after incident series for figures and the console | Yassin |
| `api` | `app`, `schemas`, `evaluation` | Console API: live runs, operator controls (holds, chaos, playback), evaluation views | Mohamed |
| `web` | `src/` (React, TypeScript) | Operations console: live globe, operator controls, replay and evaluation views | Mohamed |

## Key interfaces

Modules talk to each other only through the types below. Value types are frozen
dataclasses, kinds are string enums, and mappings passed between modules are
read-only.

### Topology

The topology is the fixed description of the network: sites, servers, client
regions and each region's routing preferences.

```python
SiteId = NewType("SiteId", str)  # "ott", "yyz", "lon", "fra", "par", "sin"
ServerId = NewType("ServerId", str)  # "ott-1", "ott-2", ...
RegionId = NewType("RegionId", str)  # "na-east", "eu-west", ...


@dataclass(frozen=True, slots=True)
class Server:
    id: ServerId
    site: SiteId
    capacity_qps: float  # max queries served per tick when healthy


@dataclass(frozen=True, slots=True)
class Site:
    id: SiteId
    name: str  # "Ottawa"
    lat: float
    lon: float
    servers: tuple[ServerId, ...]  # exactly 2 in the default topology
    queue_limit: int  # max queued queries (bounded queue)
    timeout_ticks: int  # a query waiting longer than this fails (timeout)


@dataclass(frozen=True, slots=True)
class Region:
    id: RegionId
    name: str
    lat: float
    lon: float
    base_qps: float  # mean legitimate demand


@dataclass(frozen=True, slots=True)
class Topology:
    sites: Mapping[SiteId, Site]
    servers: Mapping[ServerId, Server]
    regions: Mapping[RegionId, Region]
    preferences: Mapping[RegionId, tuple[SiteId, ...]]  # anycast routing order, nearest first

    def site_of(self, server: ServerId) -> SiteId: ...
    def servers_at(self, site: SiteId) -> tuple[ServerId, ...]: ...


def default_topology() -> Topology: ...  # the 6-site demo network
```

### Faults

A fault is plain data describing what breaks, where, when and how badly. The
engine does not need to understand individual fault kinds: each tick it calls
`compute_effects`, which combines every active fault into one `FaultEffects`
summary. `clears` says which repair action resolves which fault.

```python
class FaultKind(StrEnum):
    CRASH = "crash"  # target: ServerId. Server down until RESTART completes.
    EXHAUSTION = "exhaustion"  # target: ServerId. Capacity decays as memory leaks; RESTART clears.
    HARDWARE = "hardware"  # target: ServerId. Server down; RESTART does NOT clear; REPAIR clears.
    PATH_LOSS = "path_loss"  # target: SiteId. Fraction `severity` of arrivals lost en route.
    SITE_OUTAGE = "site_outage"  # target: SiteId. Both servers down + loss 1.0; REPAIR clears.
    FLOOD = "flood"  # target: RegionId. Adds ATTACK queries from that region.
    BENIGN_SURGE = "benign_surge"  # target: RegionId. Adds LEGIT queries from that region.


@dataclass(frozen=True, slots=True)
class Fault:
    kind: FaultKind
    target: str  # ServerId | SiteId | RegionId depending on kind
    onset: int  # first tick the fault is active
    duration: int | None  # ticks; None = persists until cleared by an action
    severity: float  # in (0, 1]

    def active_at(self, tick: int) -> bool: ...


@dataclass(frozen=True, slots=True)
class FaultEffects:
    server_down: frozenset[ServerId]  # serve nothing this tick
    server_capacity_factor: Mapping[ServerId, float]  # multiplier in [0,1]; missing key = 1.0
    server_memory_pressure: Mapping[ServerId, float]  # extra memory use in [0,1]; missing = 0
    site_path_loss: Mapping[SiteId, float]  # fraction of arriving queries lost; missing = 0
    region_extra_legit_qps: Mapping[RegionId, float]
    region_extra_attack_qps: Mapping[RegionId, float]


class ClearingAction(StrEnum):  # the subset of agent actions that can clear a fault
    RESTART = "restart"
    REPAIR = "repair"


def compute_effects(
    faults: Sequence[Fault], tick: int, topology: Topology, cleared: AbstractSet[int]
) -> FaultEffects: ...


def validate_fault(fault: Fault, topology: Topology) -> None: ...


def clears(fault: Fault, action: ClearingAction, target: str, topology: Topology) -> bool: ...
```

When faults overlap, capacity factors multiply, packet losses combine as
`1 - (1 - a)(1 - b)`, and extra query rates add. Floods and benign surges are
deliberately given overlapping volumes, so traffic volume alone cannot tell an
attack from real demand.

### Scenarios

A scenario is a reproducible incident: a family name, a seed, a length in ticks
and the faults to inject.

```python
FAMILIES: tuple[str, ...] = (
    "crash",
    "exhaustion",
    "hardware",
    "path_loss",
    "site_outage",
    "flood",
    "benign_surge",
    "mixed",
)


@dataclass(frozen=True, slots=True)
class Scenario:
    family: str
    seed: int
    horizon: int  # total ticks, default 1800
    faults: tuple[Fault, ...]


def generate(family: str, seed: int, topology: Topology, horizon: int = 1800) -> Scenario: ...


def generate_many(
    family: str, seeds: Iterable[int], topology: Topology, horizon: int = 1800
) -> list[Scenario]: ...
```

### Observations

What an agent sees each tick. Any reading may be `None` (missing), as in real
monitoring. Whether a site is announcing, and its restore weight, are always
known exactly. Fields added later (probe results, the calendar) have defaults, so
code written against the first contract still works.

```python
@dataclass(frozen=True, slots=True)
class ServerTelemetry:
    cpu: float | None  # [0,1]; None = missing reading
    mem: float | None  # [0,1]
    served_qps: float | None


@dataclass(frozen=True, slots=True)
class SiteTelemetry:
    qps: float | None  # arrivals per tick at this site
    p95_latency_ms: float | None
    loss: float | None  # [0,1] observed loss
    queue_depth: float | None
    ok_replies: float | None  # per tick
    failed_replies: float | None  # per tick (rejected + overflow + timeout + lost)
    announced: bool  # control-plane state is always known (not noisy)
    weight: float  # current restore weight in [0,1]


@dataclass(frozen=True, slots=True)
class Observation:
    tick: int
    sites: Mapping[SiteId, SiteTelemetry]
    servers: Mapping[ServerId, ServerTelemetry]
    action_updates: tuple[ActionUpdate, ...]  # status changes since last tick
    probe_results: tuple[ProbeResult, ...] = ()  # probes that finished this tick
    calendar: SimTime = DEFAULT_START  # weekday and time, for maintenance holds
```

### Actions

Every agent chooses from the same set of operator actions. Actions take time,
pass through policy, and report their progress back through `action_updates`.

```python
class ActionKind(StrEnum):
    RESTART = "restart"  # target ServerId; takes time; may fail (hardware)
    RATE_LIMIT = "rate_limit"  # target SiteId; param `limit_qps`
    CLEAR_RATE_LIMIT = "clear_rate_limit"  # target SiteId
    WITHDRAW = "withdraw"  # target SiteId; stop announcing → traffic moves to next preference
    RESTORE = "restore"  # target SiteId; param `weight` in (0,1]
    REQUEST_REPAIR = "request_repair"  # target ServerId|SiteId; manual repair after a delay


@dataclass(frozen=True, slots=True)
class Action:
    kind: ActionKind
    target: str
    limit_qps: float | None = None
    weight: float | None = None


class ActionStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    BLOCKED = "blocked"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ActionUpdate:
    action_id: int
    action: Action
    status: ActionStatus
    tick: int
```

### Environment and agents

The environment takes a list of faults rather than a `Scenario`, so the
simulator does not depend on the scenario generator. Any object with this
`Agent` shape, SentinelOps or the baseline, can be run against it.

Agents send probes (`ProbeRequest`) alongside actions; a probe's
`ProbeResult` arrives in a later observation. With a `policy`, every action
passes the policy gate first, and approval requests wait in `env.approvals`
until the `approver` (experiments) or a person (console) answers them.

```python
class DnsEnv:
    approvals: ApprovalBook  # every approval request of the run; rebuilt by reset()

    def __init__(
        self,
        topology: Topology,
        faults: Sequence[Fault],
        horizon: int,
        seed: int,
        config: EnvConfig | None = None,
        *,
        policy: RuleSet | None = None,
        approver: ScriptedApprover | None = None,
    ) -> None: ...
    def reset(self) -> Observation: ...
    def step(self, actions: Sequence[Action | ProbeRequest]) -> Observation: ...
    @property
    def done(self) -> bool: ...


class Agent(Protocol):
    name: str

    def reset(self, topology: Topology) -> None: ...
    def act(self, obs: Observation) -> Sequence[Action | ProbeRequest]: ...


class PolicyAware(Protocol):  # agents that plan with the policy are told it
    def use_policy(self, policy: RuleSet | None) -> None: ...
```

## Ground truth vs observations

Agents never see the true fault. They see only what a real operator would:
noisy, sometimes missing telemetry, the results of the probes they choose to
run, and the status of their own actions. The true fault labels stay inside the
environment. They are used for exactly two things: building labelled training
data for the learned models, and scoring runs after they finish. This keeps the
problem realistic and the comparison fair, because no agent can shortcut
diagnosis by reading the answer.

## Determinism

Every run can be reproduced exactly from its scenario family and seed. All
randomness, including scenario generation, traffic noise and measurement noise,
comes from NumPy random generators derived from that seed and passed in
explicitly; no module uses global random state. The scenario generator mixes
the family into the seed, so seed 3 of the crash family and seed 3 of the flood
family are unrelated incidents.

## Evaluation (summary)

SentinelOps and the threshold-rule baseline are run on identical seeded
scenarios, with the same telemetry, the same action set and the same policy.
Seeds are split into disjoint training, tuning and test ranges; models and
thresholds are fixed using the first two, and results are reported only on the
held-out test seeds. The primary metric is the share of legitimate queries that
failed during a run. Because both agents face exactly the same incidents, the
difference between them is measured per scenario and summarised with paired 95%
bootstrap confidence intervals.

`sentinelops compare` runs both agents on every scenario of a split, spread
over one worker process per CPU core. Each run is deterministic in its
scenario, so the parallel results are identical to serial ones (the event-log
digests match); the models are fitted once and sent to the workers. For each
metric it reports the mean paired difference and its percentile-bootstrap
interval per family and over all scenarios. The test split needs `--final`, so
it cannot be used while tuning by accident.

Two ablations measure what single parts of SentinelOps are worth. Each is the
full agent with one part replaced, compared with the full agent on the same
scenarios. `fixed_probes` runs its probes in a fixed order (the site's probes,
then each server's) instead of the most informative one first, with the same
six-probe budget and confidence bar (a fixed order computes no expected gain,
so it has no minimum-gain stop). `local_forecast` ranks actions by the failed queries
they save at the incident's own site only, ignoring the queries a withdrawal
pushes onto the neighbouring sites.

`sentinelops experiment --all` runs the report's five experiments on every
family and draws every figure and table from them: SentinelOps against the
rules (`headline`), the same under noisy readings, missing readings and both
plus an overlapping fault, against the hand-set and the tuned rules (`stress`),
SentinelOps against its ablations
(`ablations`), and both agents under each autonomy preset with an operator who
answers after two minutes (`presets`), and SentinelOps against the rules with
thresholds tuned on the tuning split, the untuned rules and no agent, with the
time each took to clear faults and its actions (`baseline`). The tuned
thresholds come from `sentinelops tune-baseline` (`baselines/tuning.py`): each
threshold moved down and up from its default, then every move that helped
combined, scored on the tuning seeds only. An episode shared by two experiments is
run once. The runs are saved as JSON in `results/SPLIT/runs`, so `--replot`
redraws the figures (PNG and PDF) and the text tables, which list every number
a figure shows, without running anything again.

`sentinelops incident FAMILY SEED` draws one scenario's incident instead of a
comparison over many: it replays the scenario with no agent, the rules and
SentinelOps, records each run with `eval/incident_data.py` (which also notes
when each action was requested, not only how it ended) and draws the share of
legitimate queries failed over time above each agent's actions, with a text
table of the same numbers (`eval/figures.py`, `draw_incident`).

## The operations console

The console is a React and TypeScript page (`web/`) served by
`sentinelops serve` together with the API (`api/app.py`). The page only draws
what the server sends; it never computes anything about the simulation.

**Static data over HTTP.** `GET /api/topology` gives the sites and client
regions with their coordinates for the globe, and `GET /api/options` the
scenario families, agents, autonomy presets, chaos faults and the alert
threshold. `GET /api/health` is a liveness check. `GET /api/live` names the
run a reopened page can rejoin (see below), if there is one.

**A live run over a WebSocket.** Pressing **Start run** opens
`/ws/live?family=crash&seed=100&agent=sentinel&preset=balanced`. The server
plays that scenario tick by tick under the preset's policy and sends:

- `preparing` if the SentinelOps models are still being fitted (once per
  server start);
- `run_started` with a run number, the family, seed, agent, preset and horizon;
- one `tick` frame per simulated tick: every site's telemetry with the
  detector's score and status (a site turns red only after its alert has
  persisted), the tick's events, the agent's incidents, the approval requests
  waiting for the operator, the maintenance holds and the injected faults;
- `notice` in reply to an operator message it could not apply, and
  `run_finished` at the end (or a single `error`, and the socket closes, if
  the run's settings are invalid).

The operator's controls travel on the same socket: `decide` answers an
approval request, `hold` and `release` put a site or one server on
maintenance hold and take it off, `inject` starts a fault (chaos) at the next
tick, and `playback` pauses, resumes or changes the speed. The server applies
every message **between ticks**, before simulating the next one, so a run stays
deterministic given when each message arrives. A hold becomes a block rule in
the run's policy (`policy/presets.py`), so the agent still diagnoses the held
target but the environment stops any action on it, and the incident says
which hold did.

**Reloading the page.** The server keeps the latest run and every frame it
has sent. If the page goes away (a reload, a crashed tab), the run stops where
it was instead of ending; the reopened page asks `GET /api/live`, opens
`/ws/live?rejoin=true`, and gets `run_started`, the frames so far in
`catch_up` messages and the playback state, then the run carries on with its
injected faults, holds and waiting approvals intact. **Stop run** tells the
server to forget the run (`DELETE /api/live?run_id=N`), and starting a new
run replaces it. Only one page streams a run at a time. The page itself is
served with `Cache-Control: no-cache`, so a rebuilt console is picked up on
the next load.

**Replay.** The page keeps every `tick` frame it has received. Dragging the
timeline or clicking a marker (an injected fault, a hold, an incident, a
finished action) shows the frame of that tick in every panel, including the
site panel's readings, the agent's diagnosis, probes and actions. Replay
needs nothing from the server; controls used while replaying still act on
the live run.

**Servers.** Each `tick` frame also carries every server's own readings
(queries served, CPU and memory, from monitoring, never ground truth) and a
status read from them in `api/app.py`: down when it answers nothing while its
site has traffic, busy at 90% CPU or 85% memory, idle while its site is
withdrawn. So a crashed server and the sibling overloaded by its queries look
different on the globe and in the site table, and clicking a server opens its
own panel. Incidents still open on a site (the detector scores sites), but
each carries `suspect`, the server its most likely hypothesis names. When
every server of a site still announced is down, the globe draws the queries
still routed there as failing, until a withdrawal bounces them to the next
site.

**Evaluation view.** `GET /api/compare?family=crash&seed=100` replays one
scenario with no agent, the rules and SentinelOps, recording each run with
`eval/incident_data.py`, and returns their before-and-after incident series
over the same window (computed once per scenario and cached).
`GET /api/evaluation` reads the runs saved by `sentinelops experiment` and
returns the paired comparisons the report's figures show. Both use ground
truth, but only for runs that are already over, so they cannot help an agent.
