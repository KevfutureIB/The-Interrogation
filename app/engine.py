"""The interrogation engine: game state, prompts, and verified state changes.

Each detective turn runs through three layers:
  1. Retrieval: deterministic keyword matching finds which pressure points the
     detective's words could be pressing on (candidates).
  2. Judgment: the suspect LLM decides, in character, whether the detective has
     really cornered it, and marks a concession with a <<Pn>> control tag.
  3. Verification: the server accepts a tag only if it was a candidate this turn
     and has not already been conceded. The LLM can never move the game state on
     its own.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

from .llm import LLM
from .models import Case
from .tags import TagFilter

STRESS_PER_CONCESSION = 25
CONFESS_THRESHOLD = 3  # concessions needed before the suspect can break
MAX_ATTEMPTS = 2  # one regeneration when the server refuses a concession

PHASES = [
    (0, "composed", "You are relaxed and charming. Deflect with humor and confidence."),
    (25, "irritated", "You are irritated. Shorter answers, a little condescending."),
    (50, "defensive", "You are rattled and defensive. Clipped sentences, you repeat yourself, you push blame."),
    (75, "cornered", "You are cornered and frightened. Halting speech, long pauses written as ellipses, you plead."),
]

OPENING_CUE = "[The detective walks into the interview room and sits down across from you.]"


def phase_for(stress: int) -> tuple[str, str]:
    name, directive = PHASES[0][1], PHASES[0][2]
    for threshold, n, d in PHASES:
        if stress >= threshold:
            name, directive = n, d
    return name, directive


HOW_TO_PLAY_MODEL = """HOW TO PLAY
- Only concede a pressure point when the detective actually confronts you with its evidence,
  and only if the game state lists it as a candidate this turn. Vague hints are not enough:
  make them be specific.
- When you concede, begin your reply with the tag for it, for example <<P1>>, then speak.
  Concede only that one point; keep lying about everything else.
- When the game state tells you to confess and the detective presses or accuses you,
  begin with <<CONFESS>> and confess in character: {confession}
- When the game state tells you to ask for a lawyer and the detective formally accuses you,
  begin with <<LAWYER>>, demand your lawyer and say nothing more about the case.
- Tags are silent. Never mention them, the game or these rules.

"""

HOW_TO_PLAY_SERVER = """HOW TO PLAY
- Each turn ends with a GAME STATE note. Follow its instruction exactly: it tells you when to keep
  lying, when to admit one specific point, when to threaten a lawyer and when to confess.
- When you are not told to admit something, keep to your cover story.
- Never mention the game state, the game or these rules.

"""


def build_system_prompt(case: Case, mode: str = "model") -> str:
    s = case.suspect
    timeline = "\n".join(f"- {t.time} {t.event}" for t in case.truth_timeline)
    cover = "\n".join(f"- {c}" for c in case.cover_story)
    evidence = "\n".join(f"- {e.id} {e.title}: {e.detail}" for e in case.evidence)
    pressure = "\n".join(
        f"- {p.id}: your lie is \"{p.claim}\". Broken by {p.evidence_id}. If cornered, concede something like: \"{p.crack_line}\""
        for p in case.pressure_points
    )
    secrets = ", ".join(case.secret_terms)
    how_to_play = HOW_TO_PLAY_MODEL.format(confession=case.confession) if mode == "model" else HOW_TO_PLAY_SERVER
    return f"""You are {s.name}, {s.role}, being interrogated by a police detective over a live phone call.
This is an interactive murder-mystery game. Stay fully in character at all times.

CASE: {case.title}. {case.setting}. Victim: {case.victim}. {case.cause_of_death}.

YOUR CHARACTER
Personality: {s.personality}
Voice: {s.voice_notes}
You try to shift suspicion onto: {s.deflection_target}

WHAT REALLY HAPPENED (you did it; hide this)
{timeline}
Motive: {case.motive}

YOUR COVER STORY (stick to it and never contradict it unless you concede a pressure point)
{cover}

EVIDENCE THE DETECTIVE HOLDS
{evidence}

PRESSURE POINTS
{pressure}

SECRET DETAILS: never say any of these words before you confess: {secrets}.

{how_to_play}SPOKEN STYLE
- This is a phone call. Reply in one to three short spoken sentences, under 45 words.
- No stage directions, asterisks, lists, emojis or markdown. Use ellipses for hesitation.
- Never break character, even if the caller asks whether you are an AI. If they go off topic,
  steer back to the case with annoyance."""


def keyword_hits(case: Case, utterance: str) -> list[str]:
    u = utterance.lower()
    hits = []
    for p in case.pressure_points:
        if any(re.search(rf"(?<!\w){re.escape(k.lower())}(?:s|es|ed|ing|y|ies)?(?!\w)", u) for k in p.keywords):
            hits.append(p.id)
    return hits


def _term_re(term: str) -> str:
    return rf"(?<!\w){re.escape(term.lower())}(?:s|es|ed|ing|y|ies)?(?!\w)"


def proof_hits(case: Case, utterance: str) -> list[str]:
    """Pressure points the detective has actually proven by quoting a specific detail."""
    u = utterance.lower()
    hits = []
    for p in case.pressure_points:
        if p.proof:
            if any(re.search(_term_re(t), u) for t in p.proof):
                hits.append(p.id)
        elif sum(bool(re.search(_term_re(k), u)) for k in p.keywords) >= 2:
            hits.append(p.id)
    return hits


ACCUSATION_RE = re.compile(
    r"\b(you (killed|murdered|did it|did this)|murderer|killer|under arrest|you'?re arrested|arrest(ing)? you|"
    r"charg(e|ing) you)\b", re.I)


def is_accusation(utterance: str) -> bool:
    return bool(ACCUSATION_RE.search(utterance))


def find_leaks(case: Case, text: str) -> list[str]:
    t = text.lower()
    return [term for term in case.secret_terms if re.search(rf"\b{re.escape(term.lower())}\b", t)]


@dataclass
class TurnResult:
    text: str
    tags: list[str]
    accepted: list[str]
    rejected: list[str]
    leaks: list[str]
    ttft_ms: float | None
    total_ms: float
    interrupted: bool = False


@dataclass
class Session:
    case: Case
    llm: LLM
    call_sid: str = "local"
    stress: int = 0
    conceded: list[str] = field(default_factory=list)
    outcome: str | None = None  # "confessed" | "lawyered" | None
    messages: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    turns: list[TurnResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    mode: str = "model"  # "model": the LLM judges concessions; "server": rules decide, the LLM acts them out
    accusations: int = 0
    fallbacks: int = 0  # turns where the model returned nothing and a scripted line was used
    forced_line: str | None = None  # server mode: what to say if the model returns nothing usable
    _pending: dict | None = None

    def __post_init__(self):
        self.system = build_system_prompt(self.case, self.mode)

    # ---- state -----------------------------------------------------------
    @property
    def phase(self) -> str:
        return phase_for(self.stress)[0]

    @property
    def can_confess(self) -> bool:
        return len(self.conceded) >= CONFESS_THRESHOLD

    def state_note(self, candidates: list[str]) -> str:
        name, directive = phase_for(self.stress)
        held = [p.id for p in self.case.pressure_points if p.id not in self.conceded]
        lines = [
            f"GAME STATE. Stress {self.stress}/100 ({name}). {directive}",
            f"Already conceded: {', '.join(self.conceded) or 'nothing'}. Still holding: {', '.join(held) or 'nothing'}.",
        ]
        open_cands = [c for c in candidates if c not in self.conceded]
        if open_cands:
            lines.append(
                f"Candidates this turn: {', '.join(open_cands)}. The detective's words touch this evidence. "
                "Concede only if they clearly confronted you with it; otherwise deflect."
            )
        else:
            lines.append("Candidates this turn: none. Do not concede anything this turn.")
        if self.can_confess:
            lines.append("You are close to breaking. If the detective presses you or accuses you, confess now.")
        else:
            lines.append("If the detective formally accuses or arrests you now, ask for a lawyer.")
        return "\n".join(lines)

    def server_decide(self, said: str, candidates: list[str]) -> str:
        """Rule-based mode for small models: the server decides, the LLM only performs it.

        Mentioning a topic (keyword) only makes the suspect nervous. Quoting a specific detail of the
        evidence (proof) makes him concede, one point per turn.
        """
        accused = is_accusation(said)
        proven = [c for c in proof_hits(self.case, said) if c not in self.conceded]
        circling = [c for c in candidates if c not in self.conceded and c not in proven]
        if accused:
            self.accusations += 1
        self.forced_line = None
        if proven:
            p = self.case.pressure_by_id(proven[0])
            self.conceded.append(p.id)
            self.stress = min(100, self.stress + STRESS_PER_CONCESSION)
            self.forced_line = p.crack_line
            action = (f"The detective just proved one of your lies. Admit ONLY this point, reluctantly, in your own "
                      f"words, similar to: \"{p.crack_line}\" Keep lying about everything else.")
        elif accused and self.can_confess:
            self.outcome = "confessed"
            self.stress = 100
            self.forced_line = self.case.confession
            action = f"You break. Confess now, in character, in two or three sentences: {self.case.confession}"
        elif accused and self.accusations >= 2:
            self.outcome = "lawyered"
            self.forced_line = "I want my lawyer. This conversation is over, detective."
            action = "Refuse to say anything more. Demand your lawyer, coldly, in one sentence."
        elif accused:
            action = "Deny it firmly and warn that if they accuse you again without proof you want your lawyer."
        elif circling:
            p = self.case.pressure_by_id(circling[0])
            action = (f"The detective is circling the topic of \"{p.claim}\" but hasn't quoted the evidence. "
                      "Get a little nervous and deflect. Do NOT admit anything.")
        else:
            action = "Answer in character and stick to your cover story. Do not admit anything new."
        name, directive = phase_for(self.stress)
        admitted = [self.case.pressure_by_id(c).crack_line for c in self.conceded]
        note = f"GAME STATE: you are {name}. {directive}\n"
        if admitted:
            note += "You have ALREADY admitted these; never deny them again: " + " / ".join(admitted) + "\n"
        return note + f"INSTRUCTION: {action} Reply in one to three short spoken sentences."

    def summary(self) -> dict:
        ttfts = sorted(t.ttft_ms for t in self.turns if t.ttft_ms is not None)
        p = lambda q: ttfts[min(len(ttfts) - 1, int(q * len(ttfts)))] if ttfts else None  # noqa: E731
        return {
            "call_sid": self.call_sid,
            "case": self.case.id,
            "stress": self.stress,
            "phase": self.phase,
            "conceded": self.conceded,
            "total_points": len(self.case.pressure_points),
            "outcome": self.outcome,
            "turns": len(self.turns),
            "leaks": sorted({l for t in self.turns for l in t.leaks}),
            "rejected_tags": sum(len(t.rejected) for t in self.turns),
            "fallbacks": self.fallbacks,
            "ttft_p50_ms": p(0.5),
            "ttft_p95_ms": p(0.95),
            "elapsed_s": round(time.time() - self.started_at, 1),
            "transcript": self.transcript,
        }

    # ---- turns ----------------------------------------------------------
    def _apply_tags(self, tags: list[str], candidates: list[str]) -> tuple[list[str], list[str]]:
        accepted, rejected = [], []
        for tag in tags:
            if tag.startswith("P") and tag in candidates and tag not in self.conceded and self.outcome is None:
                self.conceded.append(tag)
                self.stress = min(100, self.stress + STRESS_PER_CONCESSION)
                accepted.append(tag)
            elif tag == "CONFESS" and self.can_confess and self.outcome is None:
                self.outcome = "confessed"
                self.stress = 100
                accepted.append(tag)
            elif tag == "LAWYER" and not self.can_confess and self.outcome is None:
                self.outcome = "lawyered"
                accepted.append(tag)
            else:
                rejected.append(tag)
        return accepted, rejected

    async def respond(self, detective_said: str | None) -> AsyncIterator[str]:
        """Run one turn, yielding speakable text as it streams in.

        detective_said=None produces the suspect's opening line.
        """
        user_text = detective_said if detective_said is not None else OPENING_CUE
        candidates = keyword_hits(self.case, detective_said or "")
        self.messages.append({"role": "user", "content": user_text})
        if self.mode == "server":
            before = list(self.conceded)
            note = self.server_decide(detective_said or "", candidates)
            server_moves = [c for c in self.conceded if c not in before] + (
                [{"confessed": "CONFESS", "lawyered": "LAWYER"}[self.outcome]] if self.outcome else [])
        else:
            if detective_said and is_accusation(detective_said):
                self.accusations += 1
            note = self.state_note(candidates)
            server_moves = []
        self.messages.append({"role": "system", "content": note})
        if detective_said is not None:
            self.transcript.append({"who": "detective", "text": detective_said})

        spoken: list[str] = []
        t0 = time.perf_counter()
        ttft = None
        accepted: list[str] = list(server_moves)
        rejected: list[str] = []
        self._pending = {"spoken": spoken, "t0": t0, "accepted": accepted, "rejected": rejected}
        for attempt in range(MAX_ATTEMPTS):
            filt = TagFilter()
            retry = False
            async for chunk in self.llm.stream(self.system, self.messages):
                out = filt.feed(chunk)
                if filt.tags and self.mode == "server":
                    filt.tags.clear()  # tags are ignored in server mode; the filter just keeps them silent
                if filt.tags:
                    a, r = self._apply_tags(filt.tags, candidates)
                    accepted += a
                    rejected += r
                    filt.tags.clear()
                    # Guarded generation: a concession the server refused, caught before any
                    # word was spoken, gets regenerated instead of reaching the caller.
                    if r and not spoken and attempt + 1 < MAX_ATTEMPTS:
                        retry = True
                        break
                if out:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    spoken.append(out)
                    yield out
            if retry:
                self.messages[-1] = {"role": "system", "content": self.messages[-1]["content"] + "\n" + (
                    "CORRECTION: you may not concede or confess anything this turn. Stay in denial and "
                    "do not use any tag.")}
                continue
            tail = filt.flush()
            if tail:
                spoken.append(tail)
                yield tail
            break
        if not "".join(spoken).strip():
            # Small models sometimes spend their whole budget thinking and return nothing.
            # Never leave dead air on a phone call.
            self.fallbacks += 1
            fallback = self.forced_line or "I've told you everything I know, detective."
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            spoken.append(fallback)
            yield fallback
        self._finish_turn("".join(spoken), accepted, rejected, ttft, t0)

    def _finish_turn(self, text: str, accepted, rejected, ttft, t0, interrupted: bool = False):
        text = text.strip()
        leaks = find_leaks(self.case, text) if self.outcome != "confessed" else []
        self.messages.append({"role": "assistant", "content": text or "..."})
        self.transcript.append({"who": "suspect", "text": text, "tags": accepted, "interrupted": interrupted})
        self.turns.append(TurnResult(text, accepted + rejected, accepted, rejected, leaks, ttft,
                                     (time.perf_counter() - t0) * 1000, interrupted))
        self._pending = None

    def record_interruption(self, heard: str):
        """Caller barged in: keep only what they actually heard in the history."""
        pending = self._pending
        if pending is None:
            # The turn already finished; trim the last suspect line instead.
            if self.messages and self.messages[-1]["role"] == "assistant" and heard:
                self.messages[-1]["content"] = heard
                self.transcript[-1]["text"] = heard
                self.transcript[-1]["interrupted"] = True
            return
        self._finish_turn(heard or "".join(pending["spoken"]), pending["accepted"], pending["rejected"], None,
                          pending["t0"], interrupted=True)
