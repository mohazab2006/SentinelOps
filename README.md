# SentinelOps

**AI-assisted diagnosis and self-healing for a simulated anycast DNS network.**

[![CI](https://github.com/mohazab2006/SentinelOps/actions/workflows/ci.yml/badge.svg)](https://github.com/mohazab2006/SentinelOps/actions/workflows/ci.yml)

SentinelOps is an agent that watches a simulated global DNS service, works out
what has gone wrong when something breaks, repairs it when operator policy
allows, verifies that the repair worked, and hands the incident to an engineer
with a clear explanation when it cannot. It is a COMP 3106 (Introduction to
Artificial Intelligence) project at Carleton University, Fall 2026.

> **Status:** in active development — see [ROADMAP.md](ROADMAP.md) for
> milestone progress.

## Motivation

Operating anycast DNS means many sites announce the same service address and
each client is routed to its nearest site. When a site degrades, engineers
compare CPU, packet-loss and latency graphs, test the affected servers, decide
whether to restart a server or withdraw the site, and then confirm recovery.
Even routine incidents demand this attention, and the wrong move — withdrawing
a site whose neighbours cannot absorb its traffic — can widen an outage.
SentinelOps automates these repeated checks and permitted repairs, and is
evaluated on whether it reduces failed legitimate queries and operator
interventions compared with fixed threshold rules.

## Approach

| Stage | Method |
|---|---|
| Detect | Isolation Forest fitted on windows of healthy telemetry |
| Diagnose | Bayesian network over faults, symptoms and probe results; the next probe is chosen by expected entropy reduction per second |
| Plan | Forecast of bounded queues over a fixed horizon for each candidate action and plausible fault, ranked by expected reduction in failed legitimate queries minus a disruption penalty |
| Authorise | Rule-based autonomy policies that allow, block or require approval for each action |
| Verify | Sustained recovery checks, gradual traffic restoration and rollback if errors recur |

The environment is a discrete-time simulator of six sites (Ottawa, Toronto,
London, Frankfurt, Paris, Singapore) with two servers and a bounded queue each.
Seeded scenarios inject service crashes, resource exhaustion, hardware faults,
path loss, site outages and malicious query floods, alongside benign traffic
surges of similar volume.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) (it installs the right Python
version automatically).

```bash
git clone https://github.com/mohazab2006/SentinelOps.git
cd SentinelOps
uv sync
uv run sentinelops --help
```

Run an agent on seeded scenarios and see the share of legitimate queries that
failed (each seed fixes the fault, the demand and the monitoring noise):

```bash
uv run sentinelops run --family crash --agent noop --seeds 0-4
uv run sentinelops run --family crash --agent rules --seeds 0-4
uv run sentinelops run --family crash --agent sentinel --seeds 0-4
```

The `sentinel` agent fits its detector and diagnosis network on train-split
runs the first time it is used in a process, which takes about a minute and a half.

Families: `crash`, `exhaustion`, `hardware`, `path_loss`, `site_outage`,
`flood`, `benign_surge`, `mixed`. Add `--events DIR` to save each run's event
log as JSON Lines.

### Detection report

Measure the detector and the diagnosis network on labelled tune-split runs
(the test split stays held out for the final evaluation):

```bash
uv run sentinelops report-detection
```

It prints precision, recall, F1 and false-positive rate at the tuned alert
threshold, the same with benign surges counted as false alarms, recall per
fault kind, and how often the Bayesian network names the right fault given
symptoms, probe results or both.

### Comparing agents

Run SentinelOps and the threshold-rule baseline on the same tune-split
scenarios, in parallel, and compare them run by run:

```bash
uv run sentinelops compare --candidate sentinel --baseline rules
```

The same command measures what a part of SentinelOps is worth by comparing it
with an ablation: `fixed_probes` (probes in a fixed order) or `local_forecast`
(actions ranked by their effect on the incident's own site only):

```bash
uv run sentinelops compare --candidate sentinel --baseline fixed_probes
```

For every metric (failed-query share, failed queries, actions issued, failed
actions, approvals) it prints each agent's mean, the mean paired difference and
its 95% bootstrap confidence interval, per family and overall. `--seeds`,
`--families` and `--workers` narrow the run; the held-out test split needs
`--split test --final`.

### Report experiments and figures

Run every experiment behind the report and draw its figures and tables:

```bash
uv run sentinelops experiment --all
```

This writes the runs (`results/tune/runs/*.json`), one figure per experiment
as PNG and PDF (`results/tune/figures/`) and a text table of every number the
figures show (`results/tune/tables/`). Name experiments instead of `--all` to
run only some (`headline`, `stress`, `ablations`, `presets`), and add
`--replot` to redraw from the saved runs without running anything. The whole
tune split takes a few hours on a 12-core machine; `--seeds 100-119` halves it.

### Operations console

The console streams a live run to a globe: each site turns amber when the
detector flags one window and red once the alert persists. Pick a scenario,
an agent and an autonomy preset: the Incidents panel follows each incident the
SentinelOps agent opens (diagnosis, chosen action, timeline, and the engineer
handoff if it escalates), and the Approvals panel shows every action the
preset holds for a person, with Approve and Reject.

While a run plays, the Operator panel lets you:

- **Inject chaos**: pick a fault (crash, exhaustion, hardware, path loss, site
  outage, flood or benign surge) and its target; it starts at the next tick.
  The `calm` scenario has no scheduled faults, so every incident is one you
  injected.
- **Put a site on maintenance hold**: the agent may still detect and diagnose a
  fault there but must not act on it, and its incident says which hold stops
  it. Release the hold and it carries on.
- **Pause, resume or change speed.**

Every tick is kept, so the timeline under the globe replays the run: drag it,
press play, or click a marker (an injected fault, a hold, an opened incident, a
finished action) to jump there. Click a site on the globe or in the table for
its readings over the last 300 ticks, the agent's diagnosis and reasoning, and
its probes and actions, all at the replayed tick.

The **Evaluation** view replays the current scenario with no agent, the rule
baseline and SentinelOps and draws their failure rates over the same incident
window, and shows the saved results of `sentinelops experiment` (`serve
--results DIR`, default `results/tune`).

```bash
cd web && npm ci && npm run build && cd ..   # build the console once (Node 22)
uv run sentinelops serve                     # then open http://127.0.0.1:8000
```

`serve` fits the agent's models in the background when it starts (a few
minutes, depending on the machine); a SentinelOps run started before that says
so and waits.

For frontend work, run `uv run sentinelops serve` and `npm run dev` in `web/`
together; Vite proxies `/api` and `/ws` to the server.

## Development

```bash
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # type-check
```

Every push runs the same checks in GitHub Actions on Linux and Windows.

## Project layout

```
src/sentinelops/
  sim/        simulator: topology, routing, traffic, queues, faults, actions
  scenarios/  seeded fault scenario families
  detect/     anomaly detection
  diagnose/   Bayesian diagnosis and probe selection
  plan/       recovery forecasting and incident prioritisation
  policy/     autonomy policies and approvals
  verify/     recovery checks and gradual restoration
  agent/      the SentinelOps agent
  baselines/  threshold-rule baseline and ablations
  eval/       experiment harness and statistics
  api/        API for the operations console
web/          operations console (React, TypeScript, globe)
tests/        unit and integration tests
```

## Team

- **Mohamed Azab** — simulator, diagnosis, recovery planning, agent, evaluation, console
- **Yassin Koubeisy** — faults and scenarios, anomaly detection, policy engine, verification, baseline

## References

1. F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation Forest," *IEEE ICDM*, 2008.
2. I. Rish et al., "Adaptive Diagnosis in Distributed Systems," *IEEE Transactions on Neural Networks*, 16(5), 2005.
3. A. S. M. Rizvi, L. Bertholdo, J. Ceron and J. Heidemann, "Anycast Agility: Network Playbooks to Fight DDoS," *USENIX Security*, 2022.
