# The lab

Three real DNS servers (CoreDNS) behind a load balancer (dnsdist), with a
traffic generator that plays the users. All of it runs in containers on one
machine. The servers exist to be broken, so the agent can later be tested on
real software instead of the simulator.

It is a test lab, not a production network. The containers share one machine
and its clock, there is one site, and nothing here copies hardware faults or
routing between sites. The agent is not connected yet.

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

Nothing repairs it by itself. Bring it back with:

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
  system and with memory limits (512 MB for all five).
- No container can control Docker.

## Files

| File | What it is |
|---|---|
| `compose.yaml` | The five containers and their network |
| `Corefile`, `lab.test.zone` | DNS server config and its records |
| `dnsdist.conf` | Load balancer config |
| `Dockerfile` | Image for the DNS servers and the traffic generator |
| `../src/sentinelops/live/keeper.py` | Keeps a container up after its DNS process dies |
| `../src/sentinelops/live/traffic.py` | Sends queries and checks every answer |

## Test it

This starts a fresh lab, crashes a server, checks the result and removes the
lab. It replaces a lab that is already running.

```bash
SENTINELOPS_LAB=1 uv run pytest tests/live/test_lab.py
```

In PowerShell, run `$env:SENTINELOPS_LAB = "1"` first.
