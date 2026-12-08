import asyncio

from app.cases import load_case
from app.engine import Session, keyword_hits
from app.llm import ScriptedLLM

CASE = load_case("blackwood")


async def say(session, line):
    return "".join([c async for c in session.respond(line)])


def test_keyword_retrieval():
    assert keyword_hits(CASE, "Your Jaguar left the garage at 10:52.") == ["P1"]
    assert keyword_hits(CASE, "We found your cufflink under the desk") == ["P3"]
    assert keyword_hits(CASE, "Nice weather") == []


def test_concession_is_verified_against_candidates():
    llm = ScriptedLLM([
        ("garage", "<<P1>>Fine. I moved the car."),
        ("weather", "<<P3>>Lovely weather."),  # model tries to concede something not pressed
    ])
    s = Session(CASE, llm)
    out = asyncio.run(say(s, "The garage logged your car at 10:52."))
    assert out == "Fine. I moved the car."
    assert s.conceded == ["P1"] and s.stress == 25
    asyncio.run(say(s, "Nice weather today"))
    assert s.conceded == ["P1"]
    assert s.turns[-1].rejected == ["P3", "P3"]  # refused, regenerated, refused again


def test_early_accusation_gets_lawyer_not_confession():
    llm = ScriptedLLM([("you killed", "<<CONFESS>>I did it.")])
    s = Session(CASE, llm)
    asyncio.run(say(s, "You killed him!"))
    assert s.outcome is None
    assert s.turns[-1].rejected[0] == "CONFESS"


def test_full_win_path():
    llm = ScriptedLLM([
        ("garage", "<<P1>>I moved the car."),
        ("auditor", "<<P2>>We disagreed about Kessler."),
        ("cufflink", "<<P3>>I went up. Briefly."),
        ("killed", "<<CONFESS>>He laughed at me. I grabbed the bronze bust."),
    ])
    s = Session(CASE, llm)
    for line in ["The garage ticket says 10:52", "He was calling the auditors", "Your cufflink was under the desk",
                 "You killed Harold"]:
        asyncio.run(say(s, line))
    assert s.outcome == "confessed"
    assert s.turns[-1].leaks == []  # secrets are allowed once confessed


def test_leak_detection_before_confession():
    s = Session(CASE, ScriptedLLM([], default="I never touched that bronze bust."))
    asyncio.run(say(s, "Tell me about the study"))
    assert s.turns[-1].leaks == ["bronze", "bust"]


def test_state_note_and_history_shape():
    llm = ScriptedLLM([])
    s = Session(CASE, llm)
    asyncio.run(say(s, None))
    asyncio.run(say(s, "Where were you at ten?"))
    roles = [m["role"] for m in s.messages]
    assert roles == ["user", "system", "assistant", "user", "system", "assistant"]
    # The static system prompt is identical every turn so it stays cached.
    assert llm.calls[0][0] == llm.calls[1][0]


def test_interruption_keeps_only_heard_text():
    s = Session(CASE, ScriptedLLM([], default="I was at the Lark all night, ask anyone there."))
    asyncio.run(say(s, "Where were you?"))
    s.record_interruption("I was at the Lark")
    assert s.messages[-1]["content"] == "I was at the Lark"
    assert s.transcript[-1]["interrupted"] is True


class FlipLLM:
    """First attempt tries an illegal confession, second attempt denies."""

    def __init__(self):
        self.n = 0

    async def stream(self, system, messages):
        self.n += 1
        reply = "<<CONFESS>>I did it." if self.n == 1 else "I want to speak to my solicitor."
        for ch in reply:
            yield ch


def test_refused_confession_is_regenerated_before_speaking():
    llm = FlipLLM()
    s = Session(CASE, llm)
    out = asyncio.run(say(s, "You killed him, admit it"))
    assert out == "I want to speak to my solicitor."
    assert s.outcome is None and llm.n == 2
    assert "CORRECTION" in s.messages[-2]["content"]
    assert s.turns[-1].rejected[0] == "CONFESS"
