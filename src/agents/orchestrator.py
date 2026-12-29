"""The orchestrator graph: routing, advisor loop, assessor loop and human gate.

One StateGraph carries every learner thread. The router sends a question to the
Advisor Agent or the Assessor Agent on intent, the advisor runs its reflection
loop over Chroma, the assessor runs the sandbox and the evaluator-optimizer
loop, and a placement recommendation stops at an interrupt until a human
approves it.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ..state import (
    MAX_GRADING_ITERATIONS,
    MAX_RAG_ATTEMPTS,
    PASS_MARK,
    TIER_ONE_PARTNERS,
    AgentState,
    GradeFeedback,
    PlacementRecommendation,
    emit,
    merge_protocol,
)
from ..tools import rag_retriever
from ..tools.code_repl import execute_python
from ..tools.db_queries import employer_key, is_tier_one, learner_profile
from . import advisor_agent, assessor_agent

CURRICULUM_WORDS = (
    "module", "curriculum", "track", "langgraph", "langchain", "rag", "retrieval", "chunk",
    "chroma", "embedding", "checkpointer", "memory", "interrupt", "evaluator", "sandbox",
    "grading", "rubric", "policy", "sandbox", "react agent", "sql", "pydantic", "docstring",
    "python", "sprint", "course", "lesson", "pass mark", "assessment", "capstone",
)
PLACEMENT_WORDS = (
    "place me", "placement", "recommend me", "put me forward", "match me", "job at", "opening",
    "hiring partner", "refer me", "introduce me", "hire me",
)
GRADING_WORDS = ("grade", "grading", "mark my", "review my code", "score my", "check my submission")

KNOWN_EMPLOYERS = ("Fawry", "Vodafone Egypt", "e& Egypt", "Swvl")
PARTNER_BARS = {
    "fawry": {"score": 70, "modules": 8, "band": "20,000 to 30,000 EGP"},
    "eegypt": {"score": 65, "modules": 6, "band": "18,000 to 26,000 EGP"},
    "swvl": {"score": 65, "modules": 6, "band": "18,000 to 25,000 EGP"},
}
DEFAULT_BAR = {"score": 60, "modules": 6, "band": "programme default"}

_STORE: dict[str, Any] = {}


def get_store():
    """Open the Chroma index once per process."""
    if "store" not in _STORE:
        _STORE["store"] = rag_retriever.open_index()
    return _STORE["store"]


def classify_intent(query: str) -> tuple[str, str]:
    """Route a learner message on intent, with a reason attached."""
    lowered = query.lower()
    if assessor_agent.extract_code(query):
        return "grading", "the message contains a fenced python block, so it is a submission"
    if any(phrase in lowered for phrase in PLACEMENT_WORDS):
        return "placement", "the message asks about placement or a partner introduction"
    if advisor_agent.wants_learner_record(query):
        return "progress", "the message asks about the learner's own record"
    if any(word in lowered for word in GRADING_WORDS):
        return "clarify", "the message asks for grading but carries no code"
    if any(word in lowered for word in CURRICULUM_WORDS):
        return "curriculum", "the message asks a curriculum question"
    return "curriculum", "no stronger signal, so the advisor handles it"


def employer_aliases(name: str) -> list[str]:
    """Spellings a learner might use for a partner name."""
    base = name.lower()
    aliases = {base, base.replace(" ", "")}
    if "&" in base:
        aliases.add(base.replace("&", "and"))
        aliases.add(base.replace("& ", ""))
        aliases.add(base.replace(" & ", " "))
    return [re.escape(alias).replace("\\ ", "\\s*") for alias in aliases]


def mentions(query: str, name: str) -> bool:
    """Whether the query names an employer, on word boundaries."""
    lowered = query.lower()
    return any(
        re.search(rf"(?<![a-z0-9]){alias}(?![a-z0-9])", lowered) for alias in employer_aliases(name)
    )


def detect_employer(query: str, learner: dict | None) -> str | None:
    """Find the employer the learner is asking about."""
    for name in KNOWN_EMPLOYERS:
        if mentions(query, name):
            return name
    if learner:
        preferred = learner.get("preferred_employers", [])
        for employer in preferred:
            if mentions(query, employer):
                return employer
        if preferred:
            return preferred[0]
    return None


def placement_fit(learner: dict, employer: str) -> tuple[int, list[str]]:
    """Score the fit between a learner record and a partner bar.

    The score is arithmetic on the record: half from the Python score, thirty
    percent from module progress, twenty from readiness, with a penalty when
    the employer is not one the learner named. Every line of the rationale
    quotes the record, so a human can check the proposal without trusting it.
    """
    bar = PARTNER_BARS.get(employer_key(employer), DEFAULT_BAR)
    academic = min(100.0, float(learner["python_assignment_score"])) * 0.5
    modules = min(100.0, learner["completed_modules"] / 15 * 100) * 0.3
    readiness_points = {"Ready for Placement": 20.0, "Needs Review": 8.0, "In Progress": 4.0}.get(
        learner["readiness_status"], 0.0
    )
    fit = academic + modules + readiness_points

    rationale = [
        f"Python assignment score {learner['python_assignment_score']} against the {employer} bar of {bar['score']}.",
        f"{learner['completed_modules']} of 15 modules completed against the bar of {bar['modules']}.",
        f"Readiness status is {learner['readiness_status']}, on the {learner['bootcamp_track']} track.",
    ]
    preferred = [employer_key(name) for name in learner.get("preferred_employers", [])]
    if employer_key(employer) in preferred:
        rationale.append(f"{employer} is on the learner's preferred employer list.")
    else:
        fit -= 10
        rationale.append(f"{employer} is not on the learner's preferred employer list, so this is an approach to confirm with them.")
    if learner["python_assignment_score"] < bar["score"]:
        rationale.append(f"The score is below the {employer} bar, so the recommendation carries that risk openly.")
    if learner["target_salary_egp"] > 0:
        rationale.append(
            f"Target salary is {learner['target_salary_egp']:,} EGP against the {employer} junior band of {bar['band']}."
        )
    return int(max(0, min(100, round(fit)))), rationale


def _learner_or_error(learner_id: str, state: AgentState) -> tuple[dict | None, str | None]:
    result = learner_profile(learner_id)
    if not result.get("ok"):
        return None, result.get("message", f"Unable to verify learner {learner_id}.")
    return result["profile"], None


def build_orchestrator(checkpointer=None, store=None):
    """Compile the orchestrator graph.

    Args:
        checkpointer: a LangGraph checkpointer; MemorySaver by default.
        store: an open Chroma collection, opened from disk when omitted.
    """
    collection = store or get_store()
    model = assessor_agent.LocalAssessorModel()
    judge = assessor_agent.Judge()

    def route(state: AgentState) -> dict:
        query = state["query"]
        learner_id = state.get("learner_id", "")
        profile, error = _learner_or_error(learner_id, state)
        intent, reason = classify_intent(query)

        previous = [
            message.content for message in state.get("messages", []) if isinstance(message, HumanMessage)
        ]
        effective = query
        if len(previous) > 1 and advisor_agent.is_anaphoric(query):
            effective = f"{query} (following on from: {previous[-2]})"
            reason += "; the question leans on the previous turn so its context was carried in"

        messages = [emit(state, "orchestrator", "router", "route", f"intent={intent}", {"reason": reason, "learner": learner_id})]
        if error:
            messages.append(emit(state, "database", "orchestrator", "lookup_failed", error))
        return {
            "intent": intent,
            "route_reason": reason,
            "query": effective,
            "original_query": state.get("original_query") or query,
            "learner": profile or {},
            "errors": [error] if error else [],
            "protocol_log": merge_protocol(state, messages),
        }

    def advisor_retrieve(state: AgentState) -> dict:
        result = rag_retriever.retrieve(state["query"], store=collection)
        attempts = int(state.get("rag_attempts", 0)) + 1
        message = emit(
            state,
            "advisor",
            "rag_retriever",
            "retrieve",
            f"attempt {attempts} returned {len(result['documents'])} chunks in {result['latency_ms']} ms",
            {"query": state["query"], "best_distance": result["best_distance"], "within_budget": result["within_budget"]},
        )
        return {
            "retrieved_docs": result["documents"],
            "rag_attempts": attempts,
            "rag_latency_ms": list(state.get("rag_latency_ms", [])) + [result["latency_ms"]],
            "protocol_log": merge_protocol(state, [message]),
        }

    def advisor_reflect(state: AgentState) -> dict:
        result = {
            "documents": state.get("retrieved_docs", []),
            "best_distance": (state.get("retrieved_docs") or [{}])[0].get("distance"),
        }
        original = state.get("original_query") or state["query"]
        sufficient, reason = rag_retriever.assess_sufficiency(
            original, result, alternative=state["query"] if state["query"] != original else None
        )
        message = emit(state, "advisor", "advisor", "reflect", f"sufficient={sufficient}", {"reason": reason})
        return {
            "rag_sufficient": sufficient,
            "rag_notes": [reason],
            "protocol_log": merge_protocol(state, [message]),
        }

    def advisor_reformulate(state: AgentState) -> dict:
        attempt = int(state.get("rag_attempts", 0)) + 1
        new_query = rag_retriever.reformulate(state["query"], attempt=attempt)
        message = emit(state, "advisor", "rag_retriever", "reformulate", new_query[:160])
        return {
            "query": new_query,
            "rag_reformulations": list(state.get("rag_reformulations", [])) + [new_query],
            "protocol_log": merge_protocol(state, [message]),
        }

    def advisor_answer(state: AgentState) -> dict:
        profile = state.get("learner") or None
        question = state.get("original_query") or state["query"]
        parts: list[str] = []
        if state.get("intent") == "progress":
            lookup = advisor_agent.build_learner_answer(question, state["learner_id"])
            parts.append(lookup["answer"] if lookup.get("ok") else lookup.get("answer", "Unable to verify."))
        if state.get("intent") == "curriculum" and state.get("rag_sufficient"):
            grounded = advisor_agent.answer_question(question, state.get("retrieved_docs", []), profile)
            parts.append(grounded["answer"])
        elif state.get("intent") == "curriculum":
            parts.append(advisor_agent.insufficient_answer(question))
        answer = advisor_agent.merge_answer_parts(parts) or advisor_agent.insufficient_answer(question)
        message = emit(state, "advisor", "orchestrator", "answer", answer[:200], {"length": len(answer)})
        return {
            "answer": answer,
            "final_answer": answer,
            "protocol_log": merge_protocol(state, [message]),
        }

    def assessor_run(state: AgentState) -> dict:
        code = assessor_agent.extract_code(state["query"])
        expected = assessor_agent.extract_expected(state["query"])
        execution = execute_python(code, timeout=5)
        payload = model.grade_json(code, execution, expected, revision=0)
        try:
            grade = assessor_agent.parse_grade(payload)
        except Exception as exc:  # noqa: BLE001 - a malformed grade is a failed generation
            message = emit(state, "assessor", "orchestrator", "parse_failed", f"{type(exc).__name__}: {exc}")
            return {
                "code": code,
                "expected": expected,
                "execution": execution,
                "grade": {},
                "grade_attempts": 1,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "final_answer": "Unable to verify: the grading response could not be parsed, so this submission goes to a human grader.",
                "protocol_log": merge_protocol(state, [message]),
            }
        message = emit(
            state,
            "assessor",
            "orchestrator",
            "grade",
            f"round 1 scored {grade.score}",
            {"pass_status": grade.pass_status, "execution_ok": execution["ok"], "stdout": execution["stdout"][:80]},
        )
        return {
            "code": code,
            "expected": expected,
            "execution": execution,
            "grade": grade.model_dump(),
            "grade_attempts": 1,
            "protocol_log": merge_protocol(state, [message]),
        }

    def grade_judge(state: AgentState) -> dict:
        grade = GradeFeedback(**state["grade"])
        approved, problems = judge.review(
            grade, state.get("execution", {}), state.get("code", ""), state.get("expected")
        )
        message = emit(
            state,
            "judge",
            "orchestrator",
            "review",
            f"approved={approved}",
            {"problems": problems},
        )
        return {
            "judge_approved": approved,
            "judge_notes": problems,
            "protocol_log": merge_protocol(state, [message]),
        }

    def assessor_revise(state: AgentState) -> dict:
        attempt = int(state.get("grade_attempts", 1)) + 1
        payload = model.grade_json(
            state.get("code", ""),
            state.get("execution", {}),
            state.get("expected"),
            revision=attempt,
            judge_notes=state.get("judge_notes", []),
        )
        grade = assessor_agent.parse_grade(payload)
        message = emit(
            state,
            "assessor",
            "orchestrator",
            "revise",
            f"round {attempt} scored {grade.score}",
            {"pass_status": grade.pass_status, "judge_notes": state.get("judge_notes", [])[:3]},
        )
        return {
            "grade": grade.model_dump(),
            "grade_attempts": attempt,
            "protocol_log": merge_protocol(state, [message]),
        }

    def escalate_grade(state: AgentState) -> dict:
        grade = GradeFeedback(**state["grade"])
        answer = (
            f"Your submission was graded at {grade.score} after {state.get('grade_attempts')} rounds, but the "
            f"evaluator still had open questions, so the grade is under review rather than final. "
            f"Reasons: {' '.join(state.get('judge_notes', []))} A human grader will confirm the mark within two working days."
        )
        message = emit(state, "judge", "human_grader", "escalate", answer[:200])
        return {
            "final_answer": answer,
            "protocol_log": merge_protocol(state, [message]),
        }

    def placement(state: AgentState) -> dict:
        profile = state.get("learner") or {}
        if not profile:
            answer = "Unable to verify your record, so I cannot prepare a placement recommendation."
            return {"final_answer": answer, "placement": {}}
        employer = detect_employer(state["query"], profile) or "the partner list"
        fit, rationale = placement_fit(profile, employer)
        tier_one = is_tier_one(employer)
        recommendation = PlacementRecommendation(
            learner_id=profile["learner_id"],
            learner_name=profile["name"],
            employer=employer,
            tier_one=tier_one,
            fit_score=fit,
            rationale=rationale,
            status="proposed" if tier_one else "auto_approved",
            approved_by=None if tier_one else "career_team_weekly_review",
        )
        message = emit(
            state,
            "advisor",
            "orchestrator",
            "placement_proposal",
            f"{recommendation.learner_name} to {employer}, fit {fit}",
            {"tier_one": recommendation.tier_one},
        )
        return {
            "placement": recommendation.model_dump(),
            "protocol_log": merge_protocol(state, [message]),
        }

    def hitl_gate(state: AgentState) -> dict:
        placement_payload = state["placement"]
        decision = interrupt(
            {
                "stage": "placement_approval",
                "instruction": "A named human has to approve this recommendation before it reaches the partner.",
                "placement": placement_payload,
                "learner": state.get("learner", {}),
            }
        )
        decision = decision or {"decision": "reject", "approver": "unknown", "note": "no decision supplied"}
        approved = str(decision.get("decision", "")).lower() in {"approve", "approved", "publish", "yes"}
        updated = dict(placement_payload)
        updated["status"] = "approved" if approved else "rejected"
        updated["approved_by"] = decision.get("approver", "unknown")
        updated["decision_note"] = decision.get("note", "")
        message = emit(
            state,
            "human",
            "orchestrator",
            "approval_decision",
            f"{updated['status']} by {updated['approved_by']}",
            {"note": updated["decision_note"]},
        )
        return {
            "placement": updated,
            "approval": decision,
            "protocol_log": merge_protocol(state, [message]),
        }

    def clarify(state: AgentState) -> dict:
        answer = (
            "I can grade your submission, but I do not see any code in the message. "
            "Send it in a fenced python block, with the expected output if the task has one, and I will run it and grade it."
        )
        return {"final_answer": answer}

    def finalize(state: AgentState) -> dict:
        if state.get("final_answer"):
            answer = state["final_answer"]
        elif state.get("intent") == "grading" and state.get("grade"):
            grade = GradeFeedback(**state["grade"])
            answer = (
                f"Score {grade.score}/100, {'pass' if grade.pass_status else 'not a pass'} against the pass mark of {PASS_MARK}. "
                + " ".join(f"- {point}" for point in grade.feedback_points)
            )
        elif state.get("placement"):
            placement = state["placement"]
            answer = (
                f"Placement proposal: {placement['learner_name']} to {placement['employer']}, fit {placement['fit_score']}/100. "
                f"Status {placement['status']}. " + " ".join(placement["rationale"])
            )
        else:
            answer = "Unable to verify an answer for this request."
        message = emit(state, "orchestrator", "learner", "final", answer[:200])
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer, name="orchestrator")],
            "protocol_log": merge_protocol(state, [message]),
        }

    def after_reflection(state: AgentState) -> str:
        if state.get("rag_sufficient"):
            return "advisor_answer"
        if int(state.get("rag_attempts", 0)) >= MAX_RAG_ATTEMPTS:
            return "advisor_answer"
        return "advisor_reformulate"

    def after_judge(state: AgentState) -> str:
        if state.get("judge_approved"):
            return "finalize"
        if int(state.get("grade_attempts", 0)) >= MAX_GRADING_ITERATIONS:
            return "escalate_grade"
        return "assessor_revise"

    def after_placement(state: AgentState) -> str:
        placement_payload = state.get("placement") or {}
        return "hitl_gate" if placement_payload.get("tier_one") else "finalize"

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("advisor_retrieve", advisor_retrieve)
    graph.add_node("advisor_reflect", advisor_reflect)
    graph.add_node("advisor_reformulate", advisor_reformulate)
    graph.add_node("advisor_answer", advisor_answer)
    graph.add_node("assessor_run", assessor_run)
    graph.add_node("grade_judge", grade_judge)
    graph.add_node("assessor_revise", assessor_revise)
    graph.add_node("escalate_grade", escalate_grade)
    graph.add_node("placement", placement)
    graph.add_node("hitl_gate", hitl_gate)
    graph.add_node("clarify", clarify)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda state: state.get("intent"),
        {
            "curriculum": "advisor_retrieve",
            "progress": "advisor_retrieve",
            "grading": "assessor_run",
            "placement": "placement",
            "clarify": "clarify",
        },
    )
    graph.add_edge("advisor_retrieve", "advisor_reflect")
    graph.add_conditional_edges(
        "advisor_reflect",
        after_reflection,
        {"advisor_answer": "advisor_answer", "advisor_reformulate": "advisor_reformulate"},
    )
    graph.add_edge("advisor_reformulate", "advisor_retrieve")
    graph.add_edge("advisor_answer", "finalize")
    graph.add_conditional_edges(
        "assessor_run",
        lambda state: "grade_judge" if state.get("grade") else "finalize",
        {"grade_judge": "grade_judge", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "grade_judge",
        after_judge,
        {
            "assessor_revise": "assessor_revise",
            "finalize": "finalize",
            "escalate_grade": "escalate_grade",
        },
    )
    graph.add_edge("assessor_revise", "grade_judge")
    graph.add_edge("escalate_grade", "finalize")
    graph.add_conditional_edges("placement", after_placement, {"hitl_gate": "hitl_gate", "finalize": "finalize"})
    graph.add_edge("hitl_gate", "finalize")
    graph.add_edge("clarify", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


def new_thread_config(thread_id: str) -> dict:
    """Config for one learner thread."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}


def start_state(query: str, learner_id: str, thread_id: str) -> dict:
    """The state a new turn starts from."""
    return {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "learner_id": learner_id,
        "thread_id": thread_id,
        "protocol_log": [],
        "judge_notes": [],
        "rag_notes": [],
        "errors": [],
        "rag_latency_ms": [],
        "rag_attempts": 0,
        "grade_attempts": 0,
        "judge_approved": False,
    }
