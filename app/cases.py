"""Loading, validating and generating cases.

Generated cases go through a generate -> validate -> repair loop: the LLM drafts a
case as structured output, deterministic checks look for plot holes, and any
problems are sent back to the model to fix.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Case

CASES_DIR = Path(__file__).resolve().parent.parent / "cases"


def load_case(case_id: str) -> Case:
    path = CASES_DIR / f"{case_id}.json"
    return Case.model_validate_json(path.read_text())


def list_cases() -> list[str]:
    return sorted(p.stem for p in CASES_DIR.glob("*.json"))


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def validate_case(case: Case) -> list[str]:
    """Return a list of plot holes. Empty means the case is playable."""
    problems: list[str] = []

    ev_ids = [e.id for e in case.evidence]
    pp_ids = [p.id for p in case.pressure_points]
    if len(set(ev_ids)) != len(ev_ids):
        problems.append("Evidence ids are not unique")
    if len(set(pp_ids)) != len(pp_ids):
        problems.append("Pressure point ids are not unique")
    if len(case.pressure_points) < 3:
        problems.append("Need at least 3 pressure points for a satisfying interrogation")

    try:
        times = [_minutes(t.time) for t in case.truth_timeline]
        if times != sorted(times):
            problems.append("Truth timeline is not in chronological order")
    except ValueError:
        problems.append("Timeline times must be HH:MM")

    public_text = " ".join(
        [case.briefing, *case.cover_story, *(f"{e.title} {e.detail}" for e in case.evidence)]
    ).lower()
    for term in case.secret_terms:
        if re.search(rf"\b{re.escape(term.lower())}\b", public_text):
            problems.append(f"Secret term '{term}' appears in public information, so it can't count as a leak")

    for p in case.pressure_points:
        ev = case.evidence_by_id(p.evidence_id)
        if ev is None:
            problems.append(f"{p.id} points at missing evidence {p.evidence_id}")
            continue
        if not p.keywords:
            problems.append(f"{p.id} has no keywords")
            continue
        ev_text = f"{ev.title} {ev.detail}".lower()
        if not any(k.lower() in ev_text for k in p.keywords):
            problems.append(
                f"None of {p.id}'s keywords appear in evidence {ev.id}, so a detective can't realistically hit it"
            )

        if p.proof and not any(t.lower() in ev_text for t in p.proof):
            problems.append(f"None of {p.id}'s proof terms appear in evidence {ev.id}, so it can't be proven")

    if len(case.briefing.split()) > 70:
        problems.append("Briefing is too long to read aloud; keep it under 70 words")

    return problems


GEN_PROMPT = """You design murder-mystery cases for a phone interrogation game.
The caller is a detective questioning ONE suspect, who is the killer. The suspect
lies, and each lie is contradicted by one piece of evidence the detective holds.

Rules:
- 4 pieces of evidence, 4 pressure points (one per evidence item). One pressure point
  is the suspect blaming someone else, refuted by evidence.
- Each pressure point has `proof`: 3-6 lowercase specific details from its evidence (a time, a name,
  an object) that the detective must quote to make the suspect concede.
- Pressure point keywords are lowercase words a detective would say when confronting
  with that evidence; at least two must appear verbatim in the evidence title or detail.
- secret_terms are details only the killer knows (weapon, disposal spot, route).
  They must NOT appear in the briefing, the cover story or any evidence text.
- The briefing is read aloud by a narrator: under 60 words, names the suspect and
  lists the evidence items by short name.
- Timeline uses 24h HH:MM in chronological order.
- Keep it PG-13: no gore, no sexual content.
Theme for this case: {theme}"""


async def generate_case(client, theme: str, case_id: str, model: str, max_repairs: int = 2) -> Case:
    """Generate a fresh case with the Claude API, repairing plot holes the validator finds."""
    messages = [{"role": "user", "content": GEN_PROMPT.format(theme=theme) + f"\nUse id '{case_id}'."}]
    for attempt in range(max_repairs + 1):
        response = await client.messages.parse(
            model=model,
            max_tokens=16000,
            output_config={"effort": "medium"},
            messages=messages,
            output_format=Case,
        )
        case = response.parsed_output
        problems = validate_case(case)
        if not problems:
            return case
        if attempt == max_repairs:
            raise ValueError(f"Case still has plot holes after repairs: {problems}")
        messages += [
            {"role": "assistant", "content": case.model_dump_json()},
            {"role": "user", "content": "Fix these plot holes and return the full case:\n- " + "\n- ".join(problems)},
        ]
    raise AssertionError("unreachable")


def save_case(case: Case) -> Path:
    path = CASES_DIR / f"{case.id}.json"
    path.write_text(json.dumps(case.model_dump(), indent=2))
    return path
