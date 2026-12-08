import asyncio
import json

import httpx

from app.cases import load_case
from app.engine import Session, is_accusation, keyword_hits
from app.llm import OpenAICompatLLM, ScriptedLLM

CASE = load_case("blackwood")


async def say(s, line):
    return "".join([c async for c in s.respond(line)])


def test_whole_word_keywords():
    assert keyword_hits(CASE, "I don't care where you were") == []      # 'car' must not match 'care'
    assert keyword_hits(CASE, "the Kessler forgeries") == ["P2"]
    assert keyword_hits(CASE, "your cars") == ["P1"]


def test_accusation_detector():
    assert is_accusation("You killed him, didn't you")
    assert is_accusation("Vincent Marlowe, you're under arrest")
    assert not is_accusation("Who killed Harold?")


def test_server_mode_decides_and_model_only_performs():
    llm = ScriptedLLM([], default="<<P4>>Whatever you say, detective.")  # stray tags are ignored
    s = Session(CASE, llm, mode="server")
    asyncio.run(say(s, "Your Jaguar left the garage at 10:52"))
    assert s.conceded == ["P1"]
    assert "Admit ONLY this point" in s.messages[-2]["content"]
    asyncio.run(say(s, "You killed him"))           # first accusation with 1 concession: warning
    assert s.outcome is None
    asyncio.run(say(s, "You killed him, admit it"))  # second: lawyer
    assert s.outcome == "lawyered"


def test_server_mode_win():
    s = Session(CASE, ScriptedLLM([]), mode="server")
    for line in ["the garage ticket", "the auditors email", "your cufflink", "You killed Harold"]:
        out = asyncio.run(say(s, line))
        assert "<<" not in out
    assert s.outcome == "confessed"
    assert s.turns[-1].accepted == ["CONFESS"]


def test_openai_chat_folds_state_into_user_turn():
    msgs = [{"role": "user", "content": "hi"}, {"role": "system", "content": "STATE"},
            {"role": "assistant", "content": "hello"}]
    out = OpenAICompatLLM.to_chat("SYS", msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "hi\n\n(STATE)"


def test_openai_stream_parses_sse():
    chunks = ["<<P1", ">>Fine.", " I moved", " the car."]
    body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks)
    body += "data: [DONE]\n\n"

    def handler(request):
        sent = json.loads(request.content)
        assert sent["stream"] is True and sent["messages"][0]["role"] == "system"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    llm = OpenAICompatLLM(base_url="http://test/v1", model="gemma")
    llm.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    s = Session(CASE, llm, mode="model")
    out = asyncio.run(say(s, "your car left the garage"))
    assert out == "Fine. I moved the car."
    assert s.conceded == ["P1"]
