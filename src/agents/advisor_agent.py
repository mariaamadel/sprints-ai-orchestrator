"""The Advisor Agent: curriculum answers through agentic RAG, plus learner lookups.

Two jobs live here. The first is answering curriculum questions from the Chroma
index with citations, including the reflection step that decides whether the
retrieved context is good enough and reformulates the query if it is not. The
second is answering questions about a learner's own record through the ReAct
SQL agent, so "how many modules have I finished" is answered from the database
rather than from the curriculum.
"""
from __future__ import annotations

import re

from ..state import MAX_RAG_ATTEMPTS, LearnerProfile
from ..tools import rag_retriever
from ..tools.db_queries import ReActSQLAgent

ANAPHORA = {"it", "that", "this", "those", "these", "they", "them", "there"}
RECORD_WORDS = (
    "my modules", "my score", "my progress", "my salary", "my target", "my employers",
    "how many modules", "my record", "my readiness", "have i completed",
)


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences for extractive answering."""
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def score_sentence(sentence: str, wanted: set[str]) -> float:
    """How much of the question's vocabulary a sentence covers."""
    words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    if not words:
        return 0.0
    return len(words & wanted) / len(wanted)


def select_evidence(query: str, documents: list[dict], limit: int = 4) -> list[dict]:
    """Pick the sentences that answer the question, keeping their chunk ids.

    Args:
        query: the learner's question.
        documents: retrieved chunks with text and metadata.
        limit: maximum sentences to keep.
    """
    wanted = rag_retriever.keywords(query)
    candidates = []
    for document in documents:
        for position, sentence in enumerate(split_sentences(document["text"])):
            if len(sentence) < 40:
                continue
            candidates.append(
                {
                    "chunk_id": document["chunk_id"],
                    "title": document["title"],
                    "section": document.get("section", ""),
                    "sentence": sentence,
                    "position": position,
                    "score": score_sentence(sentence, wanted),
                }
            )
    candidates.sort(key=lambda item: (-item["score"], item["chunk_id"], item["position"]))
    chosen = [item for item in candidates if item["score"] > 0][:limit]
    if not chosen:
        chosen = candidates[:limit]
    return chosen


def citations(evidence: list[dict]) -> list[str]:
    """Build the citation list from the evidence that was used."""
    seen: list[str] = []
    for item in evidence:
        label = f"{item['chunk_id']} ({item['title']}, {item['section']})"
        if label not in seen:
            seen.append(label)
    return seen


def answer_question(query: str, documents: list[dict], learner: dict | None = None) -> dict:
    """Compose an answer from retrieved curriculum text.

    Args:
        query: the learner's question.
        documents: retrieved chunks.
        learner: optional learner profile, used to add a line about their track.
    """
    evidence = select_evidence(query, documents)
    if not evidence:
        return {"answer": insufficient_answer(query), "citations": [], "evidence": [], "grounded": False}

    body = " ".join(item["sentence"] for item in evidence[:3])
    lines = [body]
    if learner:
        lines.append(
            f"Your record shows {learner['completed_modules']} completed modules on the "
            f"{learner['bootcamp_track']} track, so this sits in the part of the sequence "
            f"{'you have already covered' if learner['completed_modules'] >= 8 else 'you are working through now'}."
        )
    lines.append("Sources: " + "; ".join(citations(evidence)))
    return {
        "answer": "\n\n".join(lines),
        "citations": citations(evidence),
        "evidence": evidence,
        "grounded": True,
    }


def insufficient_answer(query: str) -> str:
    """The honest answer when the curriculum does not cover the question."""
    return (
        f"I could not find this in the Sprints curriculum after {MAX_RAG_ATTEMPTS} retrieval attempts, "
        f"so I am not going to answer from memory. The question was: {query.strip().rstrip('.?')}. "
        "A student success advisor can take it from here."
    )


def wants_learner_record(query: str) -> bool:
    """Whether the question is about the learner's own record."""
    lowered = query.lower()
    return any(phrase in lowered for phrase in RECORD_WORDS)


def is_anaphoric(query: str) -> bool:
    """Whether the question leans on the previous turn to make sense."""
    words = [word for word in re.findall(r"[a-z0-9]+", query.lower())]
    return len(words) < 7 or bool(set(words) & ANAPHORA)


def build_learner_answer(query: str, learner_id: str, db_path: str | None = None, verbose: bool = True) -> dict:
    """Answer a record question through the ReAct SQL agent.

    Args:
        query: the learner's question.
        learner_id: which learner.
        db_path: override the database path, used to demonstrate the fallback.
        verbose: print the Thought, Action and Observation lines.
    """
    agent = ReActSQLAgent(verbose=verbose, **({"db_path": db_path} if db_path else {}))
    return agent.answer(query, learner_id)


def profile_or_none(learner_id: str, db_path: str | None = None) -> dict | None:
    """Fetch a learner profile, returning None when the lookup fails."""
    from ..tools.db_queries import learner_profile

    result = learner_profile(learner_id, **({"db_path": db_path} if db_path else {}))
    return result.get("profile") if result.get("ok") else None


def merge_answer_parts(parts: list[str]) -> str:
    """Join the pieces of an answer without repeating a sentence."""
    seen: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return "\n\n".join(seen)


def learner_line(profile: LearnerProfile | dict) -> str:
    """A one line summary of a learner record."""
    data = profile.model_dump() if isinstance(profile, LearnerProfile) else profile
    return (
        f"{data['name']} ({data['learner_id']}), {data['bootcamp_track']}, "
        f"{data['completed_modules']} modules, score {data['python_assignment_score']}, "
        f"target {data['target_salary_egp']:,} EGP, {data['readiness_status']}"
    )
