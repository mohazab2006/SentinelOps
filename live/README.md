# The lab

Real servers that are broken on purpose, and the programs that repair them:
three DNS servers (CoreDNS) behind a load balancer, a website (nginx), the
backend of a small shop (Python) and a database (PostgreSQL). All of it runs in
containers on one machine.

Some of them need each other, so one failure spreads:

```
web-1 (website) --> app-1 (shop) --> db-1 (database)
                                 --> dns-1 (to find the database by name)
```

When a server fails, SentinelOps doesn't guess the cause:

1. The **responder** notices that the server gives wrong answers, or none.
2. It copies the broken server to a **spare** one and checks that the copy
   fails too.
3. It tries its fixes on the copy, gentlest first, until one works. If none
   does, it can ask a small **AI model** on the same machine which config line
   is wrong, and tries its suggestions the same way.
4. It proposes that fix, with what it saw, and a person approves or rejects it.
5. The **guard** carries it out on the real server, watches it, and undoes the
   fix if it didn't help.

When several fail at once, it first works out [which one is to
blame](#when-one-failure-causes-others).

It is a test lab, not a production system. The containers share one machine and
its clock, and nothing here copies hardware faults.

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
   this also brings back app-1 and web-1
```

Approve it, then see what happened:

```bash
docker compose -f live/compose.yaml exec guard ops approve 1
docker compose -f live/compose.yaml exec guard ops log
```

- `sabotage` can do `crash`, `hang`, `bad_config`, `bad_data`,
  `crash_on_bad_config` and `old_mistake`, on `dns-1`, `dns-2`, `dns-3`,
  `web-1`, `app-1` and `db-1`. DNS servers also have `bad_record`.
- `ops` can do `list`, `log`, `approve`, `reject`, `stop` and `resume`. After
  `stop`, no new fix starts.

Stop and remove everything. `-v` also removes the guard's log:

```bash
docker compose -f live/compose.yaml down -v
```

## When one failure causes others

If the database dies, the shop and the website fail too, but fixing those would
do nothing. `needs` in `services.toml` says who can't work without whom. That
is only a hint: two servers can break at the same time, and the one to blame can
look healthy. So SentinelOps tries the whole chain on copies:

1. It suspects the failing servers that need no other failing one.
2. It finds a fix for each suspect on its spare server, next to healthy copies of
   whatever that one needs.
3. It leaves the repaired copy running and puts copies of the other failing
   servers next to it. Those that work again were only victims, and nothing is
   proposed for them. Those that still fail have a problem of their own.

If another server fails while a proposal waits, the proposal is taken back and it
looks at all of them again.

`ops list` shows what it found:

```
   this also brings back app-1 and web-1
   web-1 will still be broken and come next
```

If two servers have to be fixed before the others work, the first line ends with,
for example, `, with dns-1 fixed too`.

### When the one to blame looks healthy

`bad_record` makes `dns-1` send the shop to a wrong database address. Every other
answer is right, so its own checks pass, and only the shop and the website fail:

```bash
docker compose -f live/compose.yaml exec dns-1 sabotage bad_record
```

When no fix works on the copy of the shop, SentinelOps tries fixes on copies of
the servers it needs, and sees whether the shop's copy recovers:

```
#1 dns-1: restore_data [waiting]
   problem: status 503 for /orders
   dns-1 looks healthy itself, but it is why app-1 fails
   ...
   this also brings back app-1 and web-1
   WARNING: anything stored since the good copy was made will be lost
```

### Does the map help?

`chains.py` breaks servers in 15 ways: 12 with one cause and 3 with two at the
same time. In 13 of them, a server fails that has no fault of its own. It approves
every proposal, to see what would come of it. One run of each version on
2027-01-01:

| Version | Repaired | Wrong fixes carried out |
|---|---|---|
| The map, and a healthy-looking server can be to blame | 15 of 15 | 0 |
| The map, but a healthy-looking server is never blamed | 14 of 15 | 0 |
| No map: every server on its own | 13 of 15 | 22, in 10 of the 15 |

A wrong fix is one on a server that had no fault, or the wrong one for its fault.
Nearly all were restarts of the shop or the website while something they need was
down.

We made up these failures ourselves, and ran each once, so this shows that the
method works here, not how often it would work elsewhere. Without the map, only
the failing server is copied, so a copy of the shop runs next to whatever the other
spare servers last held.

To run it, start the lab with `LAB_MAX_FIXES=99 LAB_STEADY=5`, and with
`LAB_TRUST_CHECKS=1` or `LAB_IGNORE_NEEDS=1` for the other two versions. Then:

```bash
python live/chains.py
```

### Limits

- People write the map. A need that is missing from it is not considered.
- Servers that look healthy are blamed one at a time. If two of them cause a
  failure together, no fix is found.
- For a server that looks healthy, only `restore_config` and `restore_data` are
  tried. The AI model is never asked about it, only about the one that fails.

## Add the AI model (optional)

Without it, a failure that no built-in fix repairs goes to a person. The model
is [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF)
(Apache 2.0, a 1.1 GB download), run by llama.cpp on the processor. Save
`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` in `live/models/`, then:

```bash
docker compose -f live/compose.yaml --profile ai up -d --build
docker compose -f live/compose.yaml exec web-1 sabotage old_mistake
```

`old_mistake` breaks the good copy as well, so none of the built-in fixes helps.
After one or two minutes, `ops list` shows a change like this:

```
#1 web-1: edit_config [waiting]
   problem: connection refused
   on a copy, restart didn't help (connection refused)
   on a copy, restore_config didn't help (connection refused)
   on a copy, restore_data didn't help (connection refused)
   on a copy, edit_config worked in 0.5s
   suggested by AI: change line 15 of nginx.conf
   -         listen 8008;
   + listen 8080;
   its reason, which nobody checked: ...
```

What keeps it in check:

- It can only suggest replacing one line of a config file, never a command. It
  has no internet and no keys.
- The new line must match a list of safe settings in `edits.py`. The model, the
  guard and the server's helper each apply that list. It rules out settings that
  run programs, publish other folders or let in other users.
- Like every fix, it has to work on a copy, be approved, and keep the real
  server healthy, or it is undone.
- It reads logs and configs that an attacker may have written, so its reason is
  shown as unchecked.

### How good it is

On 2026-12-31, the model got 15 config mistakes it had not been tuned on, each
once. It **repaired 8 of 15**: 4 of 5 for DNS, 2 of 5 for the website and 2 of 5
for the database.

It found a ninth change that worked on the copy but would have failed on the
real server, because it only let in the machine that runs the rehearsal. The
list of safe settings now rules that out. Another miss was ours: a running
database on the wrong port couldn't be copied. That is fixed too. The result
above is from before both fixes (commit `63c65a0`) and hasn't been measured
again, because these 15 cases are no longer unseen.

Keep in mind that the mistakes are single wrong lines in short files, we wrote
them ourselves, and the list of safe settings already narrows down what the model
can write. `cases.toml` has them all.

It was also measured before the website needed the shop, which made the website's
config a line longer. On 2027-01-01, with that line, the model repaired 5 of the 6
practice cases, and no longer the wrong port in `nginx.conf`, which it had
repaired before. To run them again:

```bash
docker compose -f live/compose.yaml --profile ai stop responder
docker compose -f live/compose.yaml --profile ai run --rm --no-deps -T responder \
  python -m sentinelops.live.bench dev < live/cases.toml
```

## The rules the guard follows

- It only touches servers listed in `services.toml`, and knows four fixes:
  `restart`, `restore_config`, `restore_data` and `edit_config`, the AI's
  one-line change. All but the restart can be undone.
- Nothing happens without an approval. It covers one exact fix, once, and has
  to come within five minutes.
- It leaves a server alone that is healthy, or that changed since the rehearsal.
- It doesn't touch a server while something that server needs is broken: that
  comes first.
- The one exception for a healthy-looking server is to cure a failing one that
  needs it, and only if that was rehearsed. Both then have to stay healthy, or
  the fix is undone.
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
  system and with memory limits. Without the AI model, all sixteen use about
  700 MB together; the model takes about 1 GB more.
- No container can control Docker.

The keys travel over plain HTTP inside the lab's own network. That would not be
good enough between real machines.

## Add a kind of server

Add its start command to `kinds.py`, a check to `checks.py`, its safe settings to
`edits.py`, a good config and data to `templates/`, and a real and a spare
container to `compose.yaml`. The responder, rehearsal and guard don't change.

In `services.toml`, a kind has its port, its spare server (`twin`) and the
questions a healthy one answers (`checks`). A server has its kind, its address
(`host`) and, if it can't work without others, their names:

```toml
app-1 = { kind = "app", host = "10.89.53.43", needs = ["dns-1", "db-1"] }
```

List only what it uses directly; the rest follows. Servers can't need each other
in a circle, and a server and everything it needs must each have a spare of their
own.

## Files

| File | What it is |
|---|---|
| `compose.yaml`, `Dockerfile` | The containers, their networks and images |
| `services.toml` | The servers, what a healthy one answers, and who needs whom |
| `templates/` | The good config and data of each kind of server |
| `setup.py` | Makes the keys |
| `cases.toml` | Config mistakes for measuring the AI model |
| `drill.py` | Breaks everything in every way and reports what was repaired |
| `chains.py` | Breaks servers that need each other and checks who gets blamed |
| `dnsdist.conf`, `prometheus.yaml` | Load balancer and metrics config |

The programs are in `../src/sentinelops/live/`:

| File | What it is |
|---|---|
| `helper.py` | Runs inside each server: starts it, copies it, applies and undoes fixes |
| `responder.py`, `rehearsal.py` | Notice a failure, find the one to blame, try fixes on copies, propose one |
| `guard.py`, `ops.py` | Apply the rules and approved fixes; the operator's command |
| `kinds.py`, `checks.py`, `services.py` | What the servers are and when they are healthy |
| `advisor.py`, `edits.py` | Ask the AI model; the list of changes it may suggest |
| `bench.py` | Measures the AI model on spare servers |
| `shop.py` | The shop's backend, which needs DNS and the database |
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

On 2026-12-31, before the servers needed each other, one run repaired 15 of 15.
A proposal came 15 to 52 seconds after the fault. In the 9 cases with bad files,
a restart was tried on the copy first and didn't help. In the 3 hangs, the copy worked, so the restart was proposed
without a rehearsal.

Read this as "the parts work together", not as a success rate: the three fixes
were built with these faults in mind, each was tried once, and a server only had
to stay healthy for 5 seconds.
