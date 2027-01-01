import io
import json
import tarfile

import pytest
from fakes import FakeServer, FakeService

from sentinelops.live.advisor import Advisor, Broken, prompt
from sentinelops.live.bench import plant


def _snapshot(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


FILES = {
    "live/config/postgresql.conf": "port = 1\nwork_mem = 4MB\n",
    "good/config/postgresql.conf": "port = 1\nwork_mem = 4MB\n",
    "live/data/secret_table": "customer data",
    "state.json": json.dumps({"log": [f"line {n}" for n in range(50)]}),
}


def _broken() -> Broken:
    return Broken.from_snapshot(FakeService(FakeServer()), "no answer", _snapshot(FILES))


def _advisor(content: str, sent: list[dict]) -> Advisor:
    def ask(url: str, body: bytes) -> bytes:
        sent.append(json.loads(body))
        return json.dumps({"choices": [{"message": {"content": content}}]}).encode()

    return Advisor("http://model", ask)


def test_the_model_sees_the_config_and_recent_log_but_no_data() -> None:
    question = prompt(_broken(), ["port = 2: no answer"])[1]["content"]
    assert "postgresql.conf:2: work_mem = 4MB" in question
    assert "line 49" in question
    assert "line 10\n" not in question
    assert "port = 2: no answer" in question
    assert "customer data" not in question


def test_turns_an_answer_into_an_edit_of_the_real_line() -> None:
    sent: list[dict] = []
    answer = {"reason": "why", "line": "postgresql.conf:1", "new": "port = 5432\n"}
    suggestion = _advisor(json.dumps(answer), sent).suggest(_broken(), [])
    assert (suggestion.edit.old, suggestion.edit.new) == ("port = 1", "port = 5432")
    assert sent[0]["temperature"] == 0.0


@pytest.mark.parametrize(
    "content",
    [
        "I think you should",
        '{"reason": "cut off',
        '{"reason": "x", "line": "other:1", "new": "x"}',
        '{"reason": "x", "line": "postgresql.conf:99", "new": "x"}',
        '{"reason": "x", "line": "postgresql.conf:0", "new": "x"}',
        "[]",
    ],
)
def test_nonsense_is_an_error_not_an_edit(content: str) -> None:
    with pytest.raises(ValueError, match=r".+"):
        _advisor(content, []).suggest(_broken(), [])


def test_points_out_lines_the_log_names() -> None:
    logs = {
        'syntax error in file "/srv/live/config/postgresql.conf" line 2, near token': True,
        "in /srv/live/config/postgresql.conf:2": True,
        "listening on port 5432": False,
    }
    for log, named in logs.items():
        snapshot = _snapshot({**FILES, "state.json": json.dumps({"log": [log]})})
        broken = Broken.from_snapshot(FakeService(FakeServer()), "no answer", snapshot)
        question = prompt(broken, [])[1]["content"]
        assert ("is in postgresql.conf:1 or postgresql.conf:2." in question) is named
        sent: list[dict] = []
        answer = json.dumps({"reason": "", "line": "postgresql.conf:2", "new": "x"})
        _advisor(answer, sent).suggest(broken, [], 3, ["postgresql.conf:1"])
        assert sent[0]["temperature"] == pytest.approx(0.9)


def test_closed_lines_are_not_offered() -> None:
    sent: list[dict] = []
    answer = json.dumps({"reason": "", "line": "postgresql.conf:2", "new": "x"})
    _advisor(answer, sent).suggest(_broken(), [], 1, ["postgresql.conf:1"])
    schema = sent[0]["response_format"]["json_schema"]["schema"]["oneOf"]
    assert [s["properties"]["line"]["const"] for s in schema] == ["postgresql.conf:2"]
    assert schema[0]["properties"]["old"]["const"] == "work_mem = 4MB"


def test_the_benchmark_plants_a_mistake_in_both_copies_only() -> None:
    planted = plant(_snapshot(FILES), "postgresql.conf", "port = 1", "port = 12345")
    with tarfile.open(fileobj=io.BytesIO(planted)) as tar:
        found = {m.name: tar.extractfile(m).read().decode() for m in tar}
    for copy in ("live", "good"):
        assert found[f"{copy}/config/postgresql.conf"] == "port = 12345\nwork_mem = 4MB\n"
    assert found["live/data/secret_table"] == "customer data"
    with pytest.raises(ValueError, match="exactly once"):
        plant(_snapshot(FILES), "postgresql.conf", "nothing", "x")
