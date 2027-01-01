# The lab

Three real DNS servers (CoreDNS) behind a load balancer (dnsdist), with a
traffic generator that plays the users. Prometheus collects metrics every
second, and the rules baseline watches them and says what it would do, without
doing it. All of it runs in containers on one machine. The servers exist to be broken, so the agent can later be tested on
real software instead of the simulator.

It is a test lab, not a production network. The containers share one machine
and its clock, there is one site, and nothing here copies hardware faults or
routing between sites. The SentinelOps agent is not connected yet.

## Run it

You need Docker. From the repository root:

```bash
docker compose -f live/compose.yaml up -d --build
docker compose -f live/compose.yaml logs -f traffic
```

Each line is one second of traffic:

```json
{"second": 7, "sent": 50, "ok": 50, "wrong": 0, "error": 0, "timeout": 0, "failed_share": 0.0}
```

Crash one DNS server and watch the timeouts appear, then stop once the load
balancer notices:

```bash
docker compose -f live/compose.yaml exec dns-1 sh -c 'kill -9 $(cat /run/lab/dns.pid)'
```

The rules first measure normal traffic for two minutes. After that, they propose
a restart about 15 seconds after a crash:

```bash
docker compose -f live/compose.yaml logs -f watcher
```

```json
{"unix_time": 1798767708.654, "event": "proposal", "action": "restart", "target": "dns-1"}
```

Nothing carries it out. Bring the server back yourself with:

```bash
docker compose -f live/compose.yaml restart dns-1
```

Stop and remove everything:

```bash
docker compose -f live/compose.yaml down
```

## How it stays contained

- The network is internal and no port is published, so the lab cannot reach
  the internet or your network, and your computer's own DNS is not involved.
- Containers run without root, without extra privileges, on a read-only file
  system and with memory limits (about 1.1 GB for all seven, of which they use
  under 250 MB).
- No container can control Docker.

## Files

| File | What it is |
|---|---|
| `compose.yaml` | The seven containers and their network |
| `Corefile`, `lab.test.zone` | DNS server config and its records |
| `dnsdist.conf` | Load balancer config |
| `prometheus.yaml` | What Prometheus collects |
| `Dockerfile` | Images for the DNS servers, the traffic generator and the watcher |
| `../src/sentinelops/live/keeper.py` | Keeps a container up after its DNS process dies |
| `../src/sentinelops/live/traffic.py` | Sends queries and checks every answer |
| `../src/sentinelops/live/observe.py` | Turns metrics into what an agent sees |
| `../src/sentinelops/live/watch.py` | Runs the rules in watch-only mode |

## What the metrics miss

- **Wrong answers.** A server that says a name doesn't exist looks healthy in
  the metrics. Only the traffic generator knows, and the agents don't see its
  results, because it judges them.
- **Packet loss.** Nothing outside the lab measures it, so it is reported as
  missing.
- **Tuning.** The rules use the thresholds set for the simulator. They still
  have to be tuned on real runs before any comparison.

## Test it

This starts a fresh lab, crashes a server, checks the result and removes the
lab. It replaces a lab that is already running.

```bash
SENTINELOPS_LAB=1 uv run pytest tests/live/test_lab.py
```

In PowerShell, run `$env:SENTINELOPS_LAB = "1"` first.
