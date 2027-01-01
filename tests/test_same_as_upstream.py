"""Our two setup-check settings send exactly what the SR-Agents command line would send."""

import pytest
from sragents.infer.engines.direct import DirectEngine

from skillagent.client import RecordingClient
from skillagent.runner import connect
from skillagent.skills import Arm, present, skills
from skillagent.tasks import load_split


@pytest.mark.data
@pytest.mark.parametrize("name,tool", [("medcalcbench", True), ("logicbench", False)])
def test_requests_match(name, tool, serve):
    server = serve(lambda r: "ANSWER: 1" if len(r["messages"]) > 2 else
                   next((x for x in r["messages"][-1]["content"].splitlines()
                         if x.startswith("TOOL_CALL:")), "ANSWER: 1"))
    client, engine = connect(server.url), DirectEngine(temperature=0.7, max_tokens=4096)
    for task in load_split(name, "final")[::97]:
        skill = skills()[task.skill_id]
        for ours, theirs in ((Arm("a", "none", None, False), []),
                             (Arm("b", "notes", "supplied", tool), [skill])):
            server.requests.clear()
            engine.run(task.instance, theirs, client, "qwen3-4b")
            expected = [r | {"seed": 5} for r in server.requests]
            server.requests.clear()
            engine.run(task.instance, present(skill, ours),
                       RecordingClient(client, seed=5, thinking=False), "qwen3-4b")
            # Compared first, so that a failure does not print final test tasks.
            same = server.requests == expected
            assert same, f"{task.task_id}, arm {ours.name}: the requests differ"
