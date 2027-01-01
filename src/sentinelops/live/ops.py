"""The operator's command: see what is proposed, and approve or reject it."""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any

from sentinelops.live.guard import PORT
from sentinelops.live.rpc import RemoteError, call, read_key

URL = f"http://127.0.0.1:{PORT}"


def describe(proposal: dict[str, Any]) -> str:
    """A proposal as a person should read it before deciding."""
    evidence = proposal["evidence"]
    lines = [
        f"#{proposal['id']} {proposal['service']}: {proposal['fix']} [{proposal['status']}]",
        f"   problem: {evidence.get('problem', 'unknown')}",
    ]
    if proposal.get("symptom"):
        lines.append(
            f"   {proposal['service']} looks healthy itself, but it is why "
            f"{proposal['symptom']} fails"
        )
    if evidence.get("rehearsed"):
        for trial in evidence["trials"]:
            tried = trial.get("server", proposal["service"])
            where = "" if tried == proposal["service"] else f" of {tried}"
            outcome = (
                f"worked in {trial['seconds']}s"
                if trial["worked"]
                else f"didn't help ({trial['problem']})"
            )
            lines.append(f"   on a copy{where}, {trial['fix']} {outcome}")
    else:
        lines.append(f"   NOT REHEARSED: {evidence.get('why', 'no reason given')}")
    if recovers := evidence.get("recovers"):
        others = f", with {' and '.join(also)} fixed too" if (also := evidence.get("with")) else ""
        lines.append(f"   this also brings back {' and '.join(recovers)}{others}")
    if own := evidence.get("own_problem"):
        lines.append(f"   {' and '.join(own)} will still be broken and come next")
    if (edit := proposal.get("edit")) is not None:
        lines.append(f"   suggested by AI: change line {edit['line']} of {edit['file']}")
        lines.append(f"   - {edit['old']}")
        lines += [f"   + {line}" for line in edit["new"].split("\n")]
        lines.append(f"   its reason, which nobody checked: {evidence.get('ai_reason', 'none')}")
        if re.search(r"\btrust\b", edit["new"]):
            lines.append("   WARNING: this lets users in without a password")
        if failed := evidence.get("ai_failures"):
            lines.append(f"   {len(failed)} other suggestions didn't work")
    if proposal["fix"] == "restore_data":
        lines.append("   WARNING: anything stored since the good copy was made will be lost")
    if proposal["detail"]:
        lines.append(f"   result: {proposal['detail']}")
    # Some of this text comes from a broken server or the AI: keep it from steering the terminal.
    return "\n".join("".join(c if c.isprintable() else " " for c in line) for line in lines)


def main() -> None:
    """Run one operator command."""
    parser = argparse.ArgumentParser(prog="ops", description="Decide what SentinelOps may do.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show proposals").add_argument("--json", action="store_true")
    commands.add_parser("log", help="show what happened")
    for name in ("approve", "reject"):
        commands.add_parser(name, help=f"{name} a proposal").add_argument("id", type=int)
    commands.add_parser("stop", help="let no fix start")
    commands.add_parser("resume", help="allow fixes again")
    args = parser.parse_args()
    key = read_key("operator")
    try:
        if args.command in ("list", "log"):
            overview = json.loads(call(f"{URL}/overview", key))
            if args.command == "log":
                for line in overview["log"]:
                    when = time.strftime("%H:%M:%S", time.localtime(line["time"]))
                    print(when, line["service"] or "-", line["text"])
            elif args.json:
                print(json.dumps(overview))
            else:
                if overview["stopped"]:
                    print("STOPPED: no fix will start until you run: ops resume")
                print("\n".join(map(describe, overview["proposals"])) or "nothing proposed yet")
        else:
            body = {"id": args.id} if args.command in ("approve", "reject") else {}
            call(f"{URL}/{args.command}", key, json.dumps(body).encode())
            print("done")
    except RemoteError as error:
        raise SystemExit(f"refused: {error}") from error


if __name__ == "__main__":
    main()
