import json

from fastapi.testclient import TestClient

from app import server
from app.llm import ScriptedLLM


def make_llm():
    return ScriptedLLM([
        ("garage", "<<P1>>Fine. I moved the car."),
        ("auditor", "<<P2>>We disagreed about Kessler."),
        ("cufflink", "<<P3>>I went up. Briefly."),
        ("killed", "<<CONFESS>>He laughed at me."),
    ], default="Detective. Let's get this over with.")


def read_turn(ws):
    """Collect messages until the suspect's line is complete."""
    msgs, text = [], ""
    while True:
        m = json.loads(ws.receive_text())
        msgs.append(m)
        if m["type"] == "text":
            text += m["token"]
            if m["last"]:
                return text, msgs
        if m["type"] == "end":
            return text, msgs


def test_twiml_has_relay_and_case():
    c = TestClient(server.app)
    r = c.post("/twiml", data={"CallSid": "CA1"})
    assert r.status_code == 200
    assert "<ConversationRelay" in r.text and 'name="case" value="blackwood"' in r.text
    assert "dtmfDetection=\"true\"" in r.text


def test_signature_check():
    server.TWILIO_AUTH_TOKEN = "secret"
    try:
        url = f"https://{server.PUBLIC_HOST}/twiml"
        assert server.twilio_signature_ok(url, {"a": "1"}, None) is False
        import base64, hashlib, hmac
        sig = base64.b64encode(hmac.new(b"secret", (url + "a1").encode(), hashlib.sha1).digest()).decode()
        assert server.twilio_signature_ok(url, {"a": "1"}, sig)
    finally:
        server.TWILIO_AUTH_TOKEN = None


def test_full_call_over_websocket(monkeypatch):
    monkeypatch.setattr(server, "llm_factory", make_llm)
    monkeypatch.setattr(server.asyncio, "sleep", _no_sleep)
    c = TestClient(server.app)
    with c.websocket_connect("/relay") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CAtest", "customParameters": {"case": "blackwood"}}))
        text, msgs = read_turn(ws)
        assert msgs[0]["type"] == "config"  # switched to the suspect's voice
        assert text == "Detective. Let's get this over with."

        ws.send_text(json.dumps({"type": "dtmf", "digit": "9"}))
        text, msgs = read_turn(ws)
        assert msgs[0]["type"] == "config" and text.startswith("The evidence.")

        for line in ["The garage ticket says 10:52", "He was calling the auditors", "Your cufflink"]:
            ws.send_text(json.dumps({"type": "prompt", "voicePrompt": line, "last": True}))
            read_turn(ws)
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "You killed him", "last": True}))
        text, _ = read_turn(ws)
        assert text == "He laughed at me."
        end = json.loads(ws.receive_text())
        assert end["type"] == "end"
        assert "confessed" in json.loads(end["handoffData"])["epilogue"]

    summary = c.get("/api/calls/CAtest").json()
    assert summary["outcome"] == "confessed" and summary["conceded"] == ["P1", "P2", "P3"]
    assert "Vincent" not in json.dumps(c.get("/api/cases/blackwood").json()["pressure_points"])


async def _no_sleep(_):
    return None
