"""Output contracts for the ML tools the agent calls.

Every tool returns a plain dict (JSON-safe) built from these dataclasses, so the
agent runtime can depend on the shape without importing any model code.

Every response carries `as_of` and `dates_used`: the date gate (agent runtime)
checks that no date in `dates_used` is on or after `as_of`.

    Tool B  judge_profile / predict_votes  -> VotePrediction
    Tool D  dissent_influence              -> DissentInfluence
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

Side = Literal["petitioner", "respondent"]
Treatment = Literal["not_about_this_dissent", "cited", "cited_to_reject", "favorable", "relied_on", "adopted"]


# ---------------------------------------------------------------- Tool B
@dataclass
class JusticeVote:
    justice: str
    p_petitioner: float               # probability the justice votes for the petitioner
    predicted: Side
    actual: Optional[Side] = None     # filled only in evaluation, never shown to the agent at prediction time
    top_signals: list[str] = field(default_factory=list)   # e.g. "asked respondent 2.3x more questions"


@dataclass
class JusticeProfile:
    justice: str
    n_votes: int                      # votes in cases decided before as_of
    petitioner_rate: float            # share of those votes for the petitioner
    dissent_rate: float
    martin_quinn: Optional[float] = None   # previous term's score, if available


@dataclass
class VotePrediction:
    case_id: str
    as_of: str                        # ISO date; nothing on or after this was used
    model: str                        # e.g. "logreg-v1"
    predicted_winner: Side
    p_petitioner_wins: float
    votes: list[JusticeVote]
    profiles: list[JusticeProfile] = field(default_factory=list)
    dates_used: list[str] = field(default_factory=list)    # latest date of any training/feature row, per source
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- Tool D
@dataclass
class TreatmentEvidence:
    citing_case: str
    citing_name: str
    citing_year: int
    label: Treatment
    confidence: float                 # 0-1
    source: Literal["human", "llm", "keyword"]
    quote: str                        # the words that decided the label, copied from the opinion
    passage: str                      # the surrounding context shown to the classifier


@dataclass
class DissentInfluence:
    dissent_key: str                  # e.g. "cap_6172443#1"
    case_name: str
    year: int
    author: str
    as_of: str                        # treatments in opinions dated on or after this are excluded
    vindication_score: float          # 0-1, see ml/treatment/score.py
    highest_treatment: Optional[Treatment]
    n_later_majorities: int
    years_to_first_favorable: Optional[int]
    evidence: list[TreatmentEvidence] = field(default_factory=list)
    dates_used: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
