"""Command line entry point for the Sprints orchestrator.

Run the three demo beats end to end:

    python -m src.main --demo

Or send one query on one learner thread:

    python -m src.main --query "What chunk size does the pipeline use?" --learner SPR-1001

A placement recommendation stops at the human gate. The process prints the
pending decision and exits; run again with the same thread and --approve to
resume it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from langgraph.types import Command

from .agents.orchestrator import build_orchestrator, new_thread_config, start_state
from .tools.code_repl import execute_python, sandbox_description
from .tools.db_queries import build_database
from .tools.rag_retriever import build_index

BUGGY_SUBMISSION = """```python
def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / (len(numbers) + 1)

print(average([10, 20, 30]))
```"""


def ensure_assets() -> None:
    """Build the SQLite database and the Chroma index when they are missing."""
    from .state import CHROMA_DIR, LEARNER_DB

    if not os.path.exists(LEARNER_DB):
        print("building the learner database")
        build_database()
    if not os.path.exists(os.path.join(CHROMA_DIR, "embedding_space.json")):
        print("building the curriculum index")
        build_index()


def run_turn(graph, query: str, learner_id: str, thread_id: str) -> dict:
    """Send one learner message and return the resulting state."""
    return graph.invoke(start_state(query, learner_id, thread_id), new_thread_config(thread_id))


def demo() -> int:
    """Run the three beats the client asked to see."""
    ensure_assets()
    graph = build_orchestrator()

    print("\n=== beat 1: a curriculum question ===")
    state = run_turn(graph, "What chunk size and overlap does the ingestion pipeline use?", "SPR-1001", "demo-advisor")
    print("\nANSWER\n" + state["final_answer"])
    print(f"\nretrieval attempts: {state['rag_attempts']}, latency ms: {state['rag_latency_ms']}")

    print("\n=== beat 2: grade a submission in the sandbox ===")
    hostile = execute_python("import os\nprint(os.listdir('/'))")
    print(f"hostile import refused: {hostile['error']}")
    state = run_turn(graph, "Grade my submission, expected output is 20.0\n" + BUGGY_SUBMISSION, "SPR-1002", "demo-assessor")
    print("\nANSWER\n" + state["final_answer"])
    print(f"\ngrading rounds: {state['grade_attempts']}, approved by judge: {state['judge_approved']}")

    print("\n=== beat 3: route a learner to a tier-1 partner ===")
    thread = "demo-placement"
    state = run_turn(graph, "Please place me with Fawry.", "SPR-1025", thread)
    pending = graph.get_state(new_thread_config(thread)).next
    if "hitl_gate" in pending:
        print("\nHUMAN GATE\n" + json.dumps(state["placement"], indent=2))
        resumed = graph.invoke(
            Command(
                resume={
                    "decision": "approve",
                    "approver": "Nour Abdelrahman",
                    "note": "Record checked against the Fawry bar.",
                }
            ),
            new_thread_config(thread),
        )
        print("\nANSWER\n" + resumed["final_answer"])
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run either the demo or one query."""
    parser = argparse.ArgumentParser(description="Sprints multi-agent career and assessment orchestrator")
    parser.add_argument("--demo", action="store_true", help="run the three demonstration beats")
    parser.add_argument("--query", help="a single learner message")
    parser.add_argument("--learner", default="SPR-1001", help="learner id for the query")
    parser.add_argument("--thread", default=None, help="thread id, defaults to the learner id")
    parser.add_argument("--approve", action="store_true", help="resume a paused placement with approval")
    parser.add_argument("--reject", action="store_true", help="resume a paused placement with a rejection")
    parser.add_argument("--approver", default="Nour Abdelrahman", help="name recorded on the decision")
    parser.add_argument("--sandbox", action="store_true", help="print the sandbox configuration and exit")
    args = parser.parse_args(argv)

    if args.sandbox:
        print(json.dumps(sandbox_description(), indent=2))
        return 0
    if args.demo:
        return demo()

    ensure_assets()
    graph = build_orchestrator()
    thread = args.thread or args.learner

    if args.approve or args.reject:
        decision = {
            "decision": "approve" if args.approve else "reject",
            "approver": args.approver,
            "note": "Recorded from the command line.",
        }
        state = graph.invoke(Command(resume=decision), new_thread_config(thread))
        print(state["final_answer"])
        return 0

    if not args.query:
        parser.print_help()
        return 2

    state = run_turn(graph, args.query, args.learner, thread)
    print("\n" + state.get("final_answer", "no answer produced"))
    if "hitl_gate" in graph.get_state(new_thread_config(thread)).next:
        print("\nThis recommendation is waiting for a human. Resume it with --approve or --reject.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
