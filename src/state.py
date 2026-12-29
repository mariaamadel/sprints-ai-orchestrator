"""Typed state, protocol messages and rubric models for the Sprints orchestrator.

Every model here is the contract between the orchestrator and its workers. The
state schema is the single object the LangGraph StateGraph carries, so a learner
thread can be checkpointed and resumed without the agents guessing at context.
"""
from __future__ import annotations

import datetime
import json
import operator
import os
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator

CHUNK_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
RETRIEVAL_BUDGET_MS = 1000
MAX_RAG_ATTEMPTS = 3
MAX_GRADING_ITERATIONS = 3
PASS_MARK = 60
TIER_ONE_PARTNERS = ("Fawry", "e& Egypt", "Swvl")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
CURRICULUM_DIR = os.path.join(DATA_DIR, "curriculum_docs")
LEARNER_CSV = os.path.join(DATA_DIR, "sprints_learner_db.csv")
LEARNER_DB = os.path.join(DATA_DIR, "sprints_learner.db")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_curriculum")


class LearnerProfile(BaseModel):
    """One row of sprints_learner_db, typed."""

    model_config = ConfigDict(extra="forbid")

    learner_id: str
    name: str
    bootcamp_track: str
    completed_modules: int = Field(ge=0)
    python_assignment_score: int = Field(ge=0, le=100)
    target_salary_egp: int = Field(gt=0)
    preferred_employers: list[str] = Field(default_factory=list)
    readiness_status: str


class GradeFeedback(BaseModel):
    """The Assessor's structured verdict on a Python submission.

    This is the output parser contract for the Assessor Agent. The model is
    strict on purpose: a score outside 0 to 100, fewer than two feedback points
    or a pass flag that disagrees with the score is a parsing error rather than
    a bad grade that reaches a learner.
    """

    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=0, le=100)
    feedback_points: list[str] = Field(min_length=2, max_length=6)
    pass_status: bool

    @field_validator("feedback_points")
    @classmethod
    def points_are_not_blank(cls, points: list[str]) -> list[str]:
        cleaned = [point.strip() for point in points]
        if any(not point for point in cleaned):
            raise ValueError("Every feedback point needs text.")
        return cleaned

    def consistent(self, pass_mark: int = PASS_MARK) -> bool:
        """Whether the pass flag agrees with the score."""
        return self.pass_status == (self.score >= pass_mark)


class AgentMessage(BaseModel):
    """The Agentic Protocol envelope used between orchestrator and workers.

    Every hop is recorded as one of these, so a verbose run reads as a trace of
    who asked whom for what, in order.
    """

    model_config = ConfigDict(extra="forbid")

    sender: str
    recipient: str
    intent: str
    content: str
    payload: dict[str, Any] = Field(default_factory=dict)
    thread_id: str = ""
    trace_id: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    )

    def line(self) -> str:
        """One line rendering for verbose logs."""
        body = json.dumps(self.payload, default=str)[:220] if self.payload else ""
        return f"[{self.sender} -> {self.recipient}] {self.intent}: {self.content[:160]} {body}".strip()


class PlacementRecommendation(BaseModel):
    """A placement proposal that a human has to sign off on."""

    model_config = ConfigDict(extra="forbid")

    learner_id: str
    learner_name: str
    employer: str
    tier_one: bool
    fit_score: int = Field(ge=0, le=100)
    rationale: list[str] = Field(min_length=2)
    status: Literal["proposed", "approved", "rejected", "auto_approved"] = "proposed"
    approved_by: str | None = None
    decision_note: str = ""


class AgentState(TypedDict, total=False):
    """The graph state carried for one learner thread."""

    messages: Annotated[list, add_messages]
    thread_id: str
    learner_id: str
    query: str
    original_query: str
    intent: str
    route_reason: str
    learner: dict
    retrieved_docs: list[dict]
    rag_attempts: int
    rag_sufficient: bool
    rag_reformulations: list[str]
    rag_latency_ms: list[float]
    rag_notes: Annotated[list, operator.add]
    answer: str
    code: str
    expected: str | None
    execution: dict
    grade: dict
    grade_attempts: int
    judge_notes: list[str]
    judge_approved: bool
    placement: dict
    approval: dict
    final_answer: str
    protocol_log: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]


VERBOSE = os.environ.get("SPRINTS_VERBOSE", "1") != "0"


def emit(
    state: AgentState,
    sender: str,
    recipient: str,
    intent: str,
    content: str,
    payload: dict | None = None,
) -> AgentMessage:
    """Build a protocol message and print it when verbose logging is on."""
    message = AgentMessage(
        sender=sender,
        recipient=recipient,
        intent=intent,
        content=content,
        payload=payload or {},
        thread_id=state.get("thread_id", ""),
        trace_id=f"{state.get('thread_id', 'thread')}:{len(state.get('protocol_log', [])) + 1}",
    )
    if VERBOSE:
        print(message.line())
    return message


def merge_protocol(state: AgentState, messages: list[AgentMessage]) -> list[dict]:
    """Serialise protocol messages for the state reducer."""
    return [message.model_dump() for message in messages]
