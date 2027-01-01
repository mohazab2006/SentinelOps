"""Measure how often the AI model finds a repair, on spare servers only.

Every case is a config mistake that the good copy has too. The built-in fixes
are tried first, as the responder does, and the model is only asked if none
works. Kinds run side by side because each has its own spare server; the model
answers them one at a time. Stop the responder first, or both will use the spares.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
import tomllib
from typing import Any

from sentinelops.live.advisor import Advisor, Broken
from sentinelops.live.rehearsal import RemoteServer, Stage, consult, rehearse
from sentinelops.live.rpc import RemoteError, read_key
from sentinelops.live.services import Service, load_services


def plant(snapshot: bytes, file: str, old: str, new: str) -> bytes:
    """Return a snapshot with a mistake in both the live and the good config.

    Raises:
        ValueError: If a config doesn't contain ``old`` exactly once.
    """
    buffer = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as source,
        tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as target,
    ):
        for member in source:
            content = source.extractfile(member) if member.isfile() else None
            if content is not None and member.name in (
                f"live/config/{file}",
                f"good/config/{file}",
            ):
                text = content.read().decode()
                if text.count(old) != 1:
                    raise ValueError(f"{member.name} doesn't contain {old!r} exactly once")
                data = text.replace(old, new).encode()
                member.size = len(data)
                content = io.BytesIO(data)
            target.addfile(member, content)
    return buffer.getvalue()


def run_case(
    service: Service, healthy: bytes, spare: RemoteServer, advisor: Advisor, case: dict[str, Any]
) -> dict[str, object]:
    """Plant one mistake on the spare server and see whether it gets repaired."""
    snapshot = plant(healthy, case["file"], case["old"], case["new"])
    stage = Stage(service, snapshot, spare)
    result: dict[str, object] = {"kind": service.kind, "mistake": case["new"].strip()}
    built_in = rehearse(stage)
    if not built_in.reproduced:
        return {**result, "outcome": "not broken"}
    if built_in.chosen is not None:
        return {**result, "outcome": f"built-in {built_in.chosen}"}
    # What the responder would see: the broken copy's own log and its users' problem.
    stage.reproduces()
    problem = service.problem(service.twin) or "unknown"
    broken = Broken.from_snapshot(service, problem, spare.snapshot())
    start = time.monotonic()
    advice = consult(stage, broken, advisor)
    found = advice.suggestion
    return {
        **result,
        "outcome": "repaired" if found else "not repaired",
        "answers": advice.answers,
        "same_as_before": found is not None and found.edit.new.strip() in case["lines"],
        "edit": found.edit.new.strip() if found else None,
        "failures": list(advice.failures),
        "seconds": round(time.monotonic() - start, 1),
    }


def main() -> None:
    """Run the cases given on standard input (``cases.toml``) and print a line for each."""
    parser = argparse.ArgumentParser(description="Measure the AI model on spare servers.")
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--model", default="http://10.89.55.10:8080")
    args = parser.parse_args()
    cases = [c for c in tomllib.load(sys.stdin.buffer)["case"] if c["split"] == args.split]
    look, change = read_key("read"), read_key("twin")
    services = load_services()
    by_kind: dict[str, Service] = {}
    for service in services.values():
        if any(case["kind"] == service.kind for case in cases):
            by_kind.setdefault(service.kind, service)
    advisor = Advisor(args.model)

    def run_kind(service: Service) -> list[dict[str, object]]:
        # Whatever an earlier kind left broken would make this one fail too.
        for need in (services[name] for name in service.needs):
            RemoteServer(need.twin, change).load(RemoteServer(need.host, look).snapshot())
        healthy = RemoteServer(service.host, look).snapshot()
        spare = RemoteServer(service.twin, change)
        good = Broken.from_snapshot(service, "", healthy).config
        results = []
        for case in cases:
            if case["kind"] != service.kind:
                continue
            case["lines"] = [line.strip() for line in good[case["file"]].split("\n")]
            try:
                result = run_case(service, healthy, spare, advisor, case)
            except RemoteError as error:
                result = {
                    "kind": service.kind,
                    "mistake": case["new"],
                    "outcome": f"error: {error}",
                }
            print(json.dumps(result), flush=True)
            results.append(result)
        return results

    # One kind after the other, because they need each other's spare servers.
    results = [result for service in by_kind.values() for result in run_kind(service)]
    repaired = sum(r["outcome"] == "repaired" for r in results)
    first = sum(r["outcome"] == "repaired" and r["answers"] == 1 for r in results)
    print(f"{repaired} of {len(results)} repaired, {first} with the first answer")


if __name__ == "__main__":
    main()
