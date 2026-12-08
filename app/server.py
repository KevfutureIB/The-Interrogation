"""FastAPI server: Twilio webhooks, the ConversationRelay WebSocket, and the live case board."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from .cases import list_cases, load_case
from .engine import Session
from .llm import LLM, ScriptedLLM, default_mode, make_llm

log = logging.getLogger("interrogation")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

PUBLIC_HOST = os.getenv("PUBLIC_HOST", "localhost:8080")  # e.g. abc.ngrok.app or your-app.fly.dev
DEFAULT_CASE = os.getenv("CASE_ID", "blackwood")
NARRATOR = {"ttsProvider": os.getenv("NARRATOR_TTS", "Google"),
            "voice": os.getenv("NARRATOR_VOICE", "en-US-Chirp3-HD-Aoede")}
SUSPECT = {"ttsProvider": os.getenv("SUSPECT_TTS", "ElevenLabs"),
           "voice": os.getenv("SUSPECT_VOICE", "UgBBYS2sOqTuMpoF3BR0")}
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")

app = FastAPI(title="The Interrogation")
SESSIONS: dict[str, Session] = {}
def llm_factory() -> LLM:
    """Claude by default. OFFLINE=1 uses a canned suspect so the call flow can be tested without API keys."""
    if os.getenv("OFFLINE"):
        return ScriptedLLM([
            ("garage", "<<P1>>Fine. I stepped out. I moved the car. People do move their cars, detective."),
            ("auditor", "<<P2>>Harold could be dramatic. We disagreed about the Kessler attributions."),
            ("cufflink", "<<P3>>I... may have gone up to see him. He was alive when I left."),
            ("killed", "<<CONFESS>>He laughed at me, detective. I didn't mean to... I just swung."),
        ], default="I was at the Lark all night, detective. Ask anyone.", token_delay=0.02)
    return make_llm()


# ---------------------------------------------------------------- Twilio webhooks
def twilio_signature_ok(url: str, params: dict, signature: str | None) -> bool:
    if not TWILIO_AUTH_TOKEN:
        return True  # local development
    if not signature:
        return False
    payload = url + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(TWILIO_AUTH_TOKEN.encode(), payload.encode(), hashlib.sha1).digest()
    return hmac.compare_digest(base64.b64encode(digest).decode(), signature)


async def _verified_form(request: Request) -> dict:
    form = {k: str(v) for k, v in (await request.form()).items()}
    url = f"https://{PUBLIC_HOST}{request.url.path}"
    if request.url.query:
        url += "?" + request.url.query
    if not twilio_signature_ok(url, form, request.headers.get("X-Twilio-Signature")):
        raise HTTPException(403, "bad Twilio signature")
    return form


def _attr(s: str) -> str:
    return escape(s, quote=True)


@app.post("/twiml")
async def twiml(request: Request):
    await _verified_form(request)
    case = load_case(request.query_params.get("case", DEFAULT_CASE))
    greeting = (case.briefing + " Press nine any time to hear the evidence, or zero for a hint. "
                "Good luck, detective.")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect action="https://{PUBLIC_HOST}/connect-action">
    <ConversationRelay url="wss://{PUBLIC_HOST}/relay"
      welcomeGreeting="{_attr(greeting)}"
      welcomeGreetingInterruptible="dtmf"
      ttsProvider="{NARRATOR['ttsProvider']}" voice="{NARRATOR['voice']}"
      interruptible="any" ignoreBackchannel="true" dtmfDetection="true"
      hints="{_attr(','.join([case.suspect.name, 'Harold', 'Nora', 'Kessler', 'cufflink', 'Jaguar', 'Lark']))}">
      <Parameter name="case" value="{_attr(case.id)}"/>
    </ConversationRelay>
  </Connect>
</Response>"""
    return Response(xml, media_type="application/xml")


@app.post("/connect-action")
async def connect_action(request: Request):
    form = await _verified_form(request)
    try:
        data = json.loads(form.get("HandoffData") or "{}")
    except json.JSONDecodeError:
        data = {}
    epilogue = data.get("epilogue", "The line has gone quiet. Call back any time, detective.")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Google.{NARRATOR['voice']}">{escape(epilogue)}</Say>
  <Hangup/>
</Response>"""
    return Response(xml, media_type="application/xml")


# ---------------------------------------------------------------- ConversationRelay
def epilogue_for(session: Session) -> str:
    n, total = len(session.conceded), len(session.case.pressure_points)
    mins = max(1, round(session.summary()["elapsed_s"] / 60))
    if session.outcome == "confessed":
        return (f"Case closed. {session.case.suspect.name} confessed after {mins} minutes. "
                f"You broke {n} of his {total} lies. Fine work, detective.")
    return (f"{session.case.suspect.name} lawyered up. You broke {n} of {total} lies before you accused him. "
            "You need at least three before he'll crack. Call back and try again.")


class RelayConnection:
    def __init__(self, ws: WebSocket, llm: LLM):
        self.ws = ws
        self.llm = llm
        self.session: Session | None = None
        self.task: asyncio.Task | None = None
        self.voice: str = "narrator"

    async def send(self, msg: dict):
        await self.ws.send_text(json.dumps(msg))

    async def use_voice(self, who: str):
        if who == self.voice:
            return
        self.voice = who
        await self.send({"type": "config", "language": dict(NARRATOR if who == "narrator" else SUSPECT)})

    async def say(self, text: str, who: str):
        await self.use_voice(who)
        await self.send({"type": "text", "token": text, "last": True})

    def cancel_turn(self, heard: str | None = None):
        if self.task and not self.task.done():
            self.task.cancel()
        if self.session and (self.session._pending is not None or heard is not None):
            self.session.record_interruption(heard or "")

    async def run_turn(self, said: str | None):
        s = self.session
        await self.use_voice("suspect")
        try:
            async for chunk in s.respond(said):
                await self.send({"type": "text", "token": chunk, "last": False})
            await self.send({"type": "text", "token": "", "last": True})
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("turn failed")
            await self.send({"type": "text", "token": "I... I need a moment. Ask me again.", "last": True})
            return
        last = s.turns[-1]
        log.info("turn %d ttft=%.0fms total=%.0fms tags=%s leaks=%s stress=%d",
                 len(s.turns), last.ttft_ms or -1, last.total_ms, last.tags, last.leaks, s.stress)
        if s.outcome:
            # Let the final line play out before handing the call back for the epilogue.
            await asyncio.sleep(len(last.text.split()) / 2.6 + 1.5)
            await self.send({"type": "end", "handoffData": json.dumps({"epilogue": epilogue_for(s)})})

    def start_turn(self, said: str | None):
        self.cancel_turn()
        self.task = asyncio.create_task(self.run_turn(said))

    async def on_dtmf(self, digit: str):
        s = self.session
        if digit == "9":
            self.cancel_turn()
            text = "The evidence. " + " ".join(f"{e.title}: {e.detail}" for e in s.case.evidence)
            await self.say(text, "narrator")
        elif digit == "0":
            self.cancel_turn()
            held = [p for p in s.case.pressure_points if p.id not in s.conceded]
            if held:
                ev = s.case.evidence_by_id(held[0].evidence_id)
                claim = held[0].claim[0].lower() + held[0].claim[1:]
                hint = f"Hint. He claims {claim}. Confront him with this evidence: {ev.title}."
            else:
                hint = "Hint. He's out of lies. Accuse him."
            await self.say(hint, "narrator")
        elif digit == "*":
            self.cancel_turn()
            await self.say(f"Status. You've broken {len(s.conceded)} of {len(s.case.pressure_points)} lies. "
                           f"He seems {s.phase}.", "narrator")

    async def handle(self, msg: dict):
        kind = msg.get("type")
        if kind == "setup":
            case_id = (msg.get("customParameters") or {}).get("case", DEFAULT_CASE)
            self.session = Session(load_case(case_id), self.llm, call_sid=msg.get("callSid", "local"),
                                   mode=default_mode())
            SESSIONS[self.session.call_sid] = self.session
            log.info("call %s started, case %s", self.session.call_sid, case_id)
            self.start_turn(None)  # opening line queues behind the welcome greeting
        elif self.session is None:
            return
        elif kind == "prompt":
            if self.session.outcome:
                return
            said = (msg.get("voicePrompt") or "").strip()
            if said and msg.get("last", True):
                self.start_turn(said)
        elif kind == "interrupt":
            self.cancel_turn(msg.get("utteranceUntilInterrupt", ""))
        elif kind == "dtmf":
            await self.on_dtmf(str(msg.get("digit", "")))
        elif kind == "error":
            log.warning("relay error: %s", msg.get("description"))


@app.websocket("/relay")
async def relay(ws: WebSocket):
    await ws.accept()
    conn = RelayConnection(ws, llm_factory())
    try:
        while True:
            await conn.handle(json.loads(await ws.receive_text()))
    except WebSocketDisconnect:
        pass
    finally:
        conn.cancel_turn()


# ---------------------------------------------------------------- case board
@app.get("/health")
async def health():
    return {"ok": True, "cases": list_cases()}


@app.get("/api/calls")
async def calls():
    return [{k: v for k, v in s.summary().items() if k != "transcript"} for s in SESSIONS.values()]


@app.get("/api/calls/latest")
async def latest_call():
    if not SESSIONS:
        return JSONResponse({"error": "no calls yet"}, 404)
    return list(SESSIONS.values())[-1].summary()


@app.get("/api/calls/{sid}")
async def call(sid: str):
    if sid not in SESSIONS:
        raise HTTPException(404)
    return SESSIONS[sid].summary()


@app.get("/api/cases/{case_id}")
async def case_public(case_id: str):
    """Spoiler-free view of a case for the board: the lies and the evidence, never the truth."""
    if case_id not in list_cases():
        raise HTTPException(404)
    c = load_case(case_id)
    return {
        "id": c.id, "title": c.title, "suspect": c.suspect.name,
        "pressure_points": [{"id": p.id, "claim": p.claim, "evidence": c.evidence_by_id(p.evidence_id).title}
                            for p in c.pressure_points],
    }


@app.get("/", response_class=HTMLResponse)
async def board():
    return (Path(__file__).parent / "board.html").read_text()
