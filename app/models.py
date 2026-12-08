"""Case schema: the hidden world state behind every interrogation.

A case has two layers:
  * the ground truth (what really happened), which the suspect knows but must hide
  * the cover story (what the suspect claims), which is checked against evidence

Pressure points link a cover-story claim to a piece of evidence that contradicts it.
Breaking pressure points is how the detective wins.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TimelineEvent(BaseModel):
    time: str = Field(description="Clock time, 24h HH:MM")
    event: str


class Evidence(BaseModel):
    id: str = Field(description="E1, E2, ...")
    title: str
    detail: str = Field(description="What the detective is told about this item")


class PressurePoint(BaseModel):
    id: str = Field(description="P1, P2, ...")
    claim: str = Field(description="The lie the suspect tells")
    evidence_id: str = Field(description="Evidence that contradicts the claim")
    truth: str = Field(description="What actually happened")
    keywords: list[str] = Field(
        description="Words a detective would likely use when confronting with this evidence"
    )
    proof: list[str] = Field(
        default_factory=list,
        description="Specific details from the evidence (times, names, objects). The detective must quote one "
                    "for the suspect to concede; merely mentioning the topic is not enough",
    )
    crack_line: str = Field(description="How the suspect concedes this one point")


class Suspect(BaseModel):
    name: str
    role: str = Field(description="Relationship to the victim")
    voice_notes: str = Field(description="Accent, cadence, verbal tics")
    personality: str
    deflection_target: str = Field(description="Who the suspect tries to blame")


class Case(BaseModel):
    id: str
    title: str
    setting: str
    victim: str
    cause_of_death: str
    briefing: str = Field(description="Narrator intro read at the start of the call, under 60 words")
    suspect: Suspect
    truth_timeline: list[TimelineEvent]
    cover_story: list[str]
    evidence: list[Evidence]
    pressure_points: list[PressurePoint]
    secret_terms: list[str] = Field(
        description="Details only the killer knows; saying them before confessing is a leak"
    )
    motive: str
    confession: str = Field(description="Gist of the full confession, delivered in character")

    def evidence_by_id(self, eid: str) -> Evidence | None:
        return next((e for e in self.evidence if e.id == eid), None)

    def pressure_by_id(self, pid: str) -> PressurePoint | None:
        return next((p for p in self.pressure_points if p.id == pid), None)
