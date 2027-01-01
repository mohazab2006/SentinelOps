# The lab

Real servers that are broken on purpose, and the programs that repair them:
three DNS servers (CoreDNS) behind a load balancer, a website (nginx) and a
database (PostgreSQL). All of it runs in containers on one machine.

When a server fails, SentinelOps doesn't guess the cause:

1. The **responder** notices that the server gives wrong answers, or none.
2. It copies the broken server to a **spare** one and checks that the copy
   fails too.
3. It tries its fixes on the copy, gentlest first, until one works.
4. It proposes that fix, with what it saw, and a person approves or rejects it.
5. The **guard** carries it out on the real server, watches it, and undoes the
   fix if it didn't help.

It is a test lab, not a production system. The containers share one machine and
its clock, and nothing here copies hardware faults. No AI model is involved yet.

## Run it

You need Docker and about 1 GB of free memory. From the repository root:

```bash
python live/setup.py   # makes the keys, once
docker compose -f live/compose.yaml up -d --build
```

Break the database's settings, and wait about half a minute:

```bash
docker compose -f live/compose.yaml exec db-1 sabotage bad_config
docker compose -f live/compose.yaml exec guard ops list
```

```
#1 db-1: restore_config [waiting]
   problem: psql: error: connection to server at "10.89.53.42", port 5432 failed: ...
   on a copy, restart didn't help (psql: error: ...)
   on a copy, restore_config worked in 1.1s
```

Approve it, then see what happened:

```bash
docker compose -f live/compose.yaml exec guard ops approve 1
docker compose -f live/compose.yaml exec guard ops log
```

- `sabotage` can do `crash`, `hang`, `bad_config`, `bad_data` and
  `crash_on_bad_config`, on `dns-1`, `dns-2`, `dns-3`, `web-1` and `db-1`.
- `ops` can do `list`, `log`, `approve`, `reject`, `stop` and `resume`. After
  `stop`, no new fix starts.

Stop and remove everything. `-v` also removes the guard's log:

```bash
docker compose -f live/compose.yaml down -v
```

## The rules the guard follows

- It only touches servers listed in `services.toml`, and knows three fixes:
  `restart`, `restore_config` and `restore_data`. The last two can be undone.
- Nothing happens without an approval. It covers one exact fix, once, and has
  to come within five minutes.
- It leaves a server alone that is healthy, or that changed since the rehearsal.
- A fix that wasn't rehearsed can only be a restart. That happens when the copy
  works, as it does after a hang: a copy has the server's files, not its memory.
- One fix at a time, and at most three per server per hour.
- If the guard dies during a fix, it reports that on its next start and doesn't
  repeat it.

`restore_data` brings back the data the server started with, so anything stored
since then is lost. The proposal says so.

## How it stays contained

- Both networks are internal and no port is published, so the lab cannot reach
  the internet or your network.
- Spare servers, where anything may be tried, cannot reach the real ones.
- Each program only has the keys for its own job. The responder can look and
  propose, but holds no key that changes a real server or approves a fix.
- Containers run without root, without extra privileges, on a read-only file
  system and with memory limits. All fourteen together use about 700 MB.
- No container can control Docker.

The keys travel over plain HTTP inside the lab's own network. That would not be
good enough between real machines.

## Add a kind of server

Add its start command to `kinds.py`, a check to `checks.py`, a good config and
data to `templates/`, and its servers to `services.toml`, plus a real and a
spare container to `compose.yaml`. The responder, rehearsal and guard don't
change.

## Files

| File | What it is |
|---|---|
| `compose.yaml`, `Dockerfile` | The containers, their networks and images |
| `services.toml` | The servers, and what a healthy one answers |
| `templates/` | The good config and data of each kind of server |
| `setup.py` | Makes the keys |
| `drill.py` | Breaks everything in every way and reports what was repaired |
| `dnsdist.conf`, `prometheus.yaml` | Load balancer and metrics config |

The programs are in `../src/sentinelops/live/`:

| File | What it is |
|---|---|
| `helper.py` | Runs inside each server: starts it, copies it, applies and undoes fixes |
| `responder.py`, `rehearsal.py` | Notice a failure, try fixes on a copy, propose one |
| `guard.py`, `ops.py` | Apply the rules and approved fixes; the operator's command |
| `kinds.py`, `checks.py`, `services.py` | What the servers are and when they are healthy |
| `sabotage.py` | Breaks a server |
| `traffic.py` | Sends DNS queries and checks every answer |
| `observe.py`, `watch.py` | Run the simulator's rules on real metrics, in watch-only mode |

## What the metrics miss

- **Wrong answers.** A server that says a name doesn't exist looks healthy in
  the metrics. Only the traffic generator knows, and the agents don't see its
  results, because it judges them.
- **Packet loss.** Nothing outside the lab measures it, so it is reported as
  missing.
- **Tuning.** The rules use the thresholds set for the simulator. They still
  have to be tuned on real runs before any comparison.

## Test it

This starts a fresh lab, breaks servers of every kind, checks the repairs and
removes the lab. It replaces a lab that is already running.

```bash
SENTINELOPS_LAB=1 uv run pytest tests/live/test_lab.py
```

In PowerShell, run `$env:SENTINELOPS_LAB = "1"` first.

To break every kind of server in all five ways, start the lab with
`LAB_MAX_FIXES=99 LAB_STEADY=5`, then run `python live/drill.py`. It approves
every proposal by itself.

On 2026-12-31, one run repaired 15 of 15. A proposal came 15 to 52 seconds after
the fault. In the 9 cases with bad files, a restart was tried on the copy first
and didn't help. In the 3 hangs, the copy worked, so the restart was proposed
without a rehearsal.

Read this as "the parts work together", not as a success rate: the three fixes
were built with these faults in mind, each was tried once, and a server only had
to stay healthy for 5 seconds. Undoing a fix is covered by unit tests, but
wasn't needed in this run.
