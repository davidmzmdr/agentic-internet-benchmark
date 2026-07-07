"""Representative multi-turn enterprise agent task templates.

Each task is a fixed PLAN of turns. A turn specifies how many input/output
words the model handles (so the mock backend can estimate tokens, and real
backends generate genuinely), which tool is called after the model step,
and whether a human approval gate occurs. Holding the plan fixed makes the
workload reproducible and comparable across serving backends.

The three templates span the workload space the article characterizes:
- support_resolution : medium depth, retrieval heavy
- transaction_flow   : adds a human approval gate and side-effecting calls
- research_summarize : high tool fan-out, long carried context
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Turn:
    # approximate words the model reads (prompt) and writes (generation)
    prompt_words: int
    gen_words: int
    tool: Optional[str] = None      # tool called after the model step
    approval: bool = False          # human approval gate after this turn


@dataclass
class Task:
    task_type: str
    turns: List[Turn] = field(default_factory=list)


def support_resolution():
    return Task("support_resolution", [
        Turn(120, 60, "kb_retrieval"),
        Turn(260, 70, "db_lookup"),
        Turn(380, 90, "kb_retrieval"),
        Turn(520, 110, "web_search"),
        Turn(680, 140, None),
    ])


def transaction_flow():
    return Task("transaction_flow", [
        Turn(140, 50, "db_lookup"),
        Turn(250, 60, "api_call"),
        Turn(360, 80, None, approval=True),
        Turn(470, 70, "api_call"),
        Turn(560, 120, None),
    ])


def research_summarize():
    return Task("research_summarize", [
        Turn(150, 80, "web_search"),
        Turn(320, 90, "web_search"),
        Turn(520, 100, "kb_retrieval"),
        Turn(740, 110, "web_search"),
        Turn(980, 120, "kb_retrieval"),
        Turn(1240, 130, "calculator"),
        Turn(1520, 220, None),
    ])


TASK_BUILDERS = {
    "support_resolution": support_resolution,
    "transaction_flow": transaction_flow,
    "research_summarize": research_summarize,
}


def build_suite(repeats=1):
    suite = []
    for _ in range(repeats):
        for builder in TASK_BUILDERS.values():
            suite.append(builder())
    return suite
