import pytest
from fakes import Clock, FakeServer, FakeService

from sentinelops.live.advisor import Broken, Suggestion
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import Rehearsal, Stage, consult, rehearse
from sentinelops.live.rpc import RemoteError


def _rehearse(spare: FakeServer, clock: Clock | None = None) -> Rehearsal:
    clock = clock or Clock()
    service = FakeService(FakeServer(), spare)
    return rehearse(Stage(service, b"snapshot", spare, clock=clock, sleep=clock.sleep))


@pytest.mark.parametrize(
    ("cures", "chosen", "calls"),
    [
        (tuple(Fix), Fix.RESTART, ["load", "load", "restart"]),
        (
            (Fix.RESTORE_CONFIG,),
            Fix.RESTORE_CONFIG,
            ["load", "load", "restart", "load", "restore_config"],
        ),
        (
            (Fix.RESTORE_DATA,),
            Fix.RESTORE_DATA,
            ["load", "load", "restart", "load", "restore_config", "load", "restore_data"],
        ),
    ],
)
def test_chooses_the_least_drastic_fix_and_tries_each_on_a_fresh_copy(
    cures: tuple[Fix, ...], chosen: Fix, calls: list[str]
) -> None:
    spare = FakeServer(*cures)
    result = _rehearse(spare)
    assert result.chosen is chosen
    assert spare.calls == calls
    assert [trial.worked for trial in result.trials] == [False] * (len(result.trials) - 1) + [True]


def test_chooses_nothing_when_no_fix_helps() -> None:
    result = _rehearse(FakeServer())
    assert result.reproduced
    assert result.chosen is None
    assert [trial.problem for trial in result.trials] == ["no answer"] * 3


def test_a_copy_that_works_is_not_a_success() -> None:
    spare = FakeServer()
    spare.load = lambda snapshot: setattr(spare, "broken", False)
    result = _rehearse(spare)
    assert result == Rehearsal(reproduced=False)
    assert spare.calls == []


def test_a_fix_that_only_helps_for_a_moment_does_not_count() -> None:
    clock, spare = Clock(), FakeServer(Fix.RESTART, Fix.RESTORE_CONFIG)
    healthy_looks = 0

    def relapse_after_a_restart() -> None:
        nonlocal healthy_looks
        healthy_looks = 0 if spare.broken else healthy_looks + 1
        if spare.calls[-1] == "restart" and healthy_looks == 2:
            spare.broken = True

    clock.on_sleep = relapse_after_a_restart
    result = _rehearse(spare, clock)
    assert [trial.worked for trial in result.trials] == [False, True]
    assert result.chosen is Fix.RESTORE_CONFIG


def test_a_fix_the_spare_refuses_did_not_work() -> None:
    spare = FakeServer()
    spare.refuse = RemoteError(500, "disk full")
    assert [trial.problem for trial in _rehearse(spare).trials] == ["disk full"] * 3


def test_counts_every_answer_of_the_model_even_useless_ones() -> None:
    clock, spare = Clock(), FakeServer()
    spare.right_line = "port = 5432"
    service = FakeService(FakeServer(), spare)
    answers = iter([None, "port = 2", "port = 2", "port = 5432"])

    class Model:
        def suggest(self, *_: object) -> Suggestion:
            line = next(answers)
            if line is None:
                raise ValueError("cut off")
            return Suggestion(Edit("postgresql.conf", 1, "port = 1", line), "")

    stage = Stage(service, b"", spare, clock=clock, sleep=clock.sleep)
    advice = consult(stage, Broken(service, "no answer", {}, (), ()), Model())
    assert advice.suggestion is not None
    assert (advice.answers, len(advice.failures)) == (4, 1)
