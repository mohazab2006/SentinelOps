# SentinelOps

**AI-assisted diagnosis and self-healing for a simulated anycast DNS network.**

Status: complete (COMP 3106, Fall 2026). See [ROADMAP.md](ROADMAP.md) for the
milestone history.

[![CI](https://github.com/mohazab2006/SentinelOps/actions/workflows/ci.yml/badge.svg)](https://github.com/mohazab2006/SentinelOps/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Console: React + TypeScript](https://img.shields.io/badge/console-React%20%2B%20TypeScript-257de0)

SentinelOps is an agent that watches a simulated global DNS service, works out
what has gone wrong when something breaks, repairs it when operator policy
allows, verifies that the repair worked, and hands the incident to an engineer
with a clear explanation when it cannot. It is a COMP 3106 (Introduction to
Artificial Intelligence) project at Carleton University, Fall 2026.

![A DDoS flood from Tokyo's clients hits Singapore; the agent diagnoses a flood at 97%](docs/images/console-attack.webp)

<sub>A DDoS flood, live in the operations console. The globe and the banner show the
simulator's ground truth, which the agent never sees: attack traffic from Tokyo's
clients overloading Singapore. The incident panel shows what the agent worked out
from telemetry alone: likely a flood (97%), planning its response.</sub>

## Highlights

- **Detects** anomalies per site with an Isolation Forest over windows of telemetry.
- **Diagnoses** the fault with a Bayesian network, choosing each probe by the
  information it is expected to give per second.
- **Plans** by forecasting every candidate action against every plausible fault,
  network-wide, before acting.
- **Acts only as allowed**: autonomy presets and maintenance holds decide what
  runs on its own, what waits for a person, and what is blocked.
- **Verifies** recovery, restores traffic gradually, rolls back if errors return,
  and writes an engineer handoff report when it gives up.
- **Shows its work** in a live operations console: inject faults, approve
  actions, replay any moment, and compare agents on the same incident.
- **Measured, not claimed**: paired comparisons against a threshold-rule
  baseline and two ablations, with bootstrap confidence intervals.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) (it installs the right Python
version automatically) and Node 22 for the console.

```bash
git clone https://github.com/mohazab2006/SentinelOps.git
cd SentinelOps
uv sync
cd web          # build the console once
npm ci
npm run build
cd ..
uv run sentinelops serve    # then open http://127.0.0.1:8000
```

The same commands work in PowerShell on Windows.

`serve` fits the agent's models in the background when it starts (a few
minutes, depending on the machine); a SentinelOps run started before that says
so and waits. The Run panel starts on a crash scenario (seed 100) with the
SentinelOps agent under the balanced preset: press **Start run** to watch it
detect, diagnose and restart the crashed server, or pick another scenario,
agent and autonomy preset first.

## The operations console

<table>
  <tr>
    <td width="50%"><img src="docs/images/console-healthy.webp" alt="All six sites healthy: the globe glows green and client traffic flows to each region's site"></td>
    <td width="50%"><img src="docs/images/console-failover.webp" alt="Singapore is down and withdrawn; its traffic bounces to Frankfurt and Toronto"></td>
  </tr>
  <tr>
    <td><b>All clear.</b> Every site healthy: the globe glows green and each client
    region's queries flow to the site anycast routes them to.</td>
    <td><b>Failover.</b> Singapore suffers a site outage and is withdrawn; its
    traffic visibly bounces off it to the next sites in each region's order.</td>
  </tr>
  <tr>
    <td><img src="docs/images/console-approval.webp" alt="The agent asks to restart yyz-1; Approve and Reject appear over the globe"></td>
    <td><img src="docs/images/console-evaluation.webp" alt="The same crash replayed with no agent, the rule baseline and SentinelOps"></td>
  </tr>
  <tr>
    <td><b>Approval.</b> Under the conservative preset the agent diagnoses a crash
    and asks to restart the server; approve or reject over the globe, or press
    A or R.</td>
    <td><b>Evaluation.</b> The same incident replayed with no agent, the rule
    baseline and SentinelOps, next to the saved experiment results.</td>
  </tr>
</table>

**Watching a run.** The globe streams every tick. Each site is a hexagonal pad
in its detector status (amber when the detector flags one window, red once the
alert persists) with one block per server on it, coloured by that server's own
readings: green healthy, amber busy (near-full CPU or memory, e.g. carrying a
crashed sibling's queries), red down, grey while its site is withdrawn; blue
while it is on hold and white while the agent probes or acts on it. Clicking a
pad opens the site, clicking a block opens that server. The
large numbers
over the map count healthy and alerting sites, open incidents and requests
waiting for you. The Incidents panel follows each incident the SentinelOps
agent opens (its diagnosis, chosen action, a six-step lifecycle bar from detect
to close, its timeline, and the engineer handoff if it escalates).

**Ground truth on the globe.** The globe also draws what is really happening,
which the agent never sees: each client region's queries following its anycast
route (bouncing off a withdrawn site to the next one), a DDoS flood as red
attack traffic from the region into the sites it overloads, a legitimate surge
in amber, and a red ring wherever a server or site has failed, with the failed
server's own block raised in red. The camera flies
to whatever was hit, and a banner names the fault, so you can check the agent's
diagnosis against it.

**Taking part.** While a run plays, the Operator panel lets you:

- **Inject chaos**: pick a fault (crash, exhaustion, hardware, path loss, site
  outage, flood or benign surge) and its target, and press **Inject**; it
  starts at the next tick.
  The `calm` scenario has no scheduled faults, so every incident is one you
  injected.
- **Put a site or a single server on maintenance hold**: the agent may still
  detect and diagnose a fault there but must not act on what is held, and its
  incident says which hold stops it ("not acting on lon-1: maintenance hold on
  lon-1: disk swap"). Pick the site or server, give a reason and press
  **Hold**. Holding one server leaves the agent free to fix the other. Press
  **Release** and it carries on.
- **Pause, resume or change speed.**

**Replay.** Every tick is kept, so the timeline under the globe replays the
run: drag it, press play, or click a marker (an injected fault, a hold, an
opened incident, a finished action) to jump there. Click a site on the globe or
in the table for its readings over the last 300 ticks, the agent's diagnosis
and reasoning, and its probes and actions, all at the replayed tick.

**Evaluation view.** Switch from **Operations** to **Evaluation** at the top
of the page. **Compare** (for example "Compare crash seed 100") replays the
current scenario with no agent, the rule baseline and SentinelOps and draws
their failure rates over the same incident window, with each agent's failure
share before, during and after the incident and when it recovered. Below, the
view shows the saved results of `sentinelops experiment` (`serve --results
DIR`, default `results/tune`).

**Keyboard.**

| Key | Action |
|---|---|
| <kbd>Space</kbd> | pause or resume the run |
| <kbd>←</kbd> <kbd>→</kbd> | step the replay (with <kbd>Shift</kbd>: 10 ticks) |
| <kbd>L</kbd> | back to live |
| <kbd>A</kbd> / <kbd>R</kbd> | approve or reject the oldest request |
| <kbd>Esc</kbd> | close the site panel |

For frontend work, run `uv run sentinelops serve` and `npm run dev` in `web/`
together; Vite proxies `/api` and `/ws` to the server.

## Why

Operating anycast DNS means many sites announce the same service address and
each client is routed to its nearest site. When a site degrades, engineers
compare CPU, packet-loss and latency graphs, test the affected servers, decide
whether to restart a server or withdraw the site, and then confirm recovery.
Even routine incidents demand this attention, and the wrong move (withdrawing
a site whose neighbours cannot absorb its traffic) can widen an outage.
SentinelOps automates these repeated checks and permitted repairs, and is
evaluated on whether it reduces failed legitimate queries and operator
interventions compared with fixed threshold rules.

## How it works

| Stage | Method |
|---|---|
| Detect | Isolation Forest fitted on windows of healthy telemetry |
| Diagnose | Bayesian network over faults, symptoms and probe results; the next probe is chosen by expected entropy reduction per second |
| Plan | Forecast of bounded queues over a fixed horizon for each candidate action and plausible fault, ranked by expected reduction in failed legitimate queries minus a disruption penalty |
| Authorise | Rule-based autonomy policies that allow, block or require approval for each action |
| Verify | Sustained recovery checks, gradual traffic restoration and rollback if errors recur |

The environment is a discrete-time simulator of six sites (Ottawa, Toronto,
London, Frankfurt, Paris, Singapore) with two servers and a bounded queue each,
serving eleven client regions over anycast. Seeded scenarios inject service
crashes, resource exhaustion, hardware faults, path loss, site outages and
malicious query floods, alongside benign traffic surges of similar volume.
[docs/architecture.md](docs/architecture.md) describes every module and the
contracts between them.

## Command line

### Running agents

Run an agent on seeded scenarios and see the share of legitimate queries that
failed (each seed fixes the fault, the demand and the monitoring noise):

```bash
uv run sentinelops run --family crash --agent noop --seeds 0-4
uv run sentinelops run --family crash --agent rules --seeds 0-4
uv run sentinelops run --family crash --agent sentinel --seeds 0-4
```

The `sentinel` agent fits its detector and diagnosis network on train-split
runs the first time it is used in a process, which takes a minute or two.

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

For the final numbers, `--final` scores held-out test-split runs instead, at
the alert threshold frozen in the agent (`--test-seeds`, default 1000-1005;
the report uses all twenty, `--test-seeds 1000-1019`), so the threshold is
never measured on the windows it was fitted to:

```bash
uv run sentinelops report-detection --final --test-seeds 1000-1019
```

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
run only some (`headline`, `stress`, `ablations`, `presets`, `baseline`), and add
`--replot` to redraw from the saved runs without running anything. The whole
tune split takes a few hours on a 12-core machine; `--seeds 100-119` halves it.

The `baseline` experiment compares SentinelOps with the rules baseline after its
thresholds were tuned on the tuning split, and also reports how long each
agent took to clear faults that need a fix and how many actions it took. To
redo that tuning (it only ever uses tuning seeds):

```bash
uv run sentinelops tune-baseline
```

To check that every SentinelOps action can be traced to its evidence, and
whether that evidence names the fault actually injected, audit its actions on
a split:

```bash
uv run sentinelops audit-explanations --split test --final
```

Per family it counts the actions, those recorded in an incident, the fixes,
the fixes that rest on a diagnosis and at least one probe, and the fixes whose
most likely hypothesis matches an injected fault active at that moment, then lists
the misses. The same runs report live detection: for each fault kind, how many
injected faults opened an incident while active, and how fast.

To see *how* the agents differ on one incident, replay a single scenario with
each of them:

```bash
uv run sentinelops incident hardware 100
```

This draws the share of legitimate queries failed over time for no agent, the
rules baseline and SentinelOps, with every action each one took below it
(`results/tune/figures/incident-hardware-100.png` and `.pdf`), and lists the
numbers and actions in `results/tune/tables/incident-hardware-100.txt`. In this
one the rules baseline restarts the broken server twice, withdraws London and
rate-limits Paris, failing 6.1% of queries; SentinelOps asks for a repair 17
seconds in and fails 0.9%. `--agents` picks other agents. It takes about a
minute and a half, most of it fitting the SentinelOps models.

## Real DNS lab (in progress)

Everything above runs in the simulator. [`live/`](live/README.md) is the next
step: real DNS, web and database servers in containers on one machine, which
are broken on purpose. Each fix is rehearsed on a copy of the broken server,
then waits for a person's approval. If one failure takes other servers down, the
copies also show which server is to blame. If no built-in fix works, a small AI
model on the same machine suggests one. The agents above aren't connected to it
yet, apart from the rules, which only watch. The version submitted for COMP 3106
is tagged `course-final`.

## Development

```bash
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # type-check
```

Every push runs the same checks in GitHub Actions on Linux and Windows. CI also
installs the project from scratch and runs this README's commands, from
`uv sync` to serving the console, so the instructions stay true. See
[ROADMAP.md](ROADMAP.md) for milestone progress.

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
  live/       programs that run inside the real-server lab
live/         the lab: real servers to break, and what it takes to repair them
web/          operations console (React, TypeScript, globe)
tests/        unit and integration tests
docs/         architecture notes and screenshots
```

## Team

- **Mohamed Azab** — simulator, diagnosis, recovery planning, agent, evaluation, console
- **Yassin Koubeisy** — faults and scenarios, anomaly detection, policy engine, verification, baseline

## License

MIT — see [LICENSE](LICENSE).

## References

1. F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation Forest," *IEEE ICDM*, 2008.
2. I. Rish et al., "Adaptive Diagnosis in Distributed Systems," *IEEE Transactions on Neural Networks*, 16(5), 2005.
3. A. S. M. Rizvi, L. Bertholdo, J. Ceron and J. Heidemann, "Anycast Agility: Network Playbooks to Fight DDoS," *USENIX Security*, 2022.
