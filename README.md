# Sprints Multi-Agent AI Career and Assessment Orchestrator

Graduation project for the Sprints Advanced Agentic AI bootcamp.

A learner sends one message. A router decides whether it is a curriculum question, a question about the learner's own record, a code submission, or a placement request, and hands it to the agent that owns it. The Advisor answers from the ingested curriculum with citations and from SQLite for the record. The Assessor runs the submission in a sandbox, grades it, and hands the grade to a judge. A placement recommendation to Fawry, E& Egypt or Swvl stops at a human gate and does not move until a named person approves it.

## Running it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.main --demo
```

The demo builds the SQLite database and the Chroma index if they are missing, then runs the three beats from the discovery call: answer a curriculum question, grade a submission in the sandbox, and route a learner to a tier-1 partner with a human approval in the middle.

Single query:

```
python -m src.main --query "How many modules have I completed and what is my target salary?" --learner SPR-1001
python -m src.main --query "Please place me with Fawry." --learner SPR-1025 --thread placement-1
python -m src.main --thread placement-1 --approve --approver "Nour Abdelrahman"
```

The notebook is the main artefact:

```
jupyter notebook notebooks/evaluator_optimizer_loop.ipynb
```

Set `SPRINTS_VERBOSE=0` to silence the protocol log.

## What is real

Everything that touches data or execution: the curriculum ingestion and 500 token chunking with 50 token overlap, the Chroma collection and its vector search, the retrieval latency measurement, the SQLite build from the client CSV and every query against it, the sandboxed execution of learner code with its limits and refusals, the LangGraph state machine, the conditional routing, the reflection loop, the evaluator-optimizer loop and its cap, the interrupt and resume, the Pydantic parsers, and the protocol log.

The learner database is built from `data/sprints_learner_db.csv` (500 records) into `data/sprints_learner.db`, which ships in the repository so the SQL tool has something to read on a fresh clone.

## What is a stand-in, and why

There is no model API key in this environment, so the three model calls are deterministic Python. They are named, isolated and labelled:

- `LocalAssessorModel` in `src/agents/assessor_agent.py` writes the grade JSON from the execution evidence. It receives a rendered prompt from a real `PromptTemplate`, and its output is validated by `GradeFeedback` through `parse_grade`, exactly as a hosted model's response would be.
- `Judge` in the same file is the evaluator. Its checks are mechanical on purpose: a pass flag that disagrees with the score, a score above the pass mark when the program failed, no output to verify, an output that does not match the expected value, a timeout scored too high, and feedback that does not refer to anything the execution showed. A judge whose verdict cannot be reproduced is not worth having.
- The Advisor composes answers by selecting the retrieved sentences that cover the question, so every sentence in an answer comes from the curriculum. It does not paraphrase, because there is no model to paraphrase with.

The embedder in `src/tools/rag_retriever.py` is TF-IDF fitted over the curriculum corpus rather than a hosted embedding model. Retrieval is real vector search over real text; what it lacks is the semantic generalisation a neural embedding model would add. A query that shares no vocabulary with the corpus will not retrieve, and the reflection step then says so instead of guessing.

Swapping in a hosted model means replacing the three functions above. The graph, the tools, the sandbox, the checkpointing and the parsers do not change.

## The sandbox

`src/tools/code_repl.py` runs learner code in three layers:

1. A network namespace (`unshare -rn`), so the child process has no network interfaces. A connection attempt fails in the kernel with `Network is unreachable`, even with the Python guard switched off.
2. A Python import guard that refuses `os`, `sys`, `subprocess`, `socket`, `shutil`, `pathlib`, `ctypes`, `importlib` and similar modules, and removes `open`, `exec`, `eval`, `compile` and `input` from builtins.
3. Operating system limits: 3 CPU seconds, 512 MB of address space, a 1 MB file size cap, a 5 second wall clock limit, a temporary working directory, and a process group that is killed on timeout.

Layer 2 is a guard, not a jail. A determined attacker can still walk Python's object graph. Layers 1 and 3 are what actually contain the process, and production would add a container with seccomp on top. The notebook shows four refusals with their real output: a blocked import, a removed builtin, a network connection refused by the namespace, and a timeout.

## Requirements, and where each one lives

| Requirement | Where |
| --- | --- |
| Document ingestion and vectorisation, 500 token chunks, 50 overlap, Chroma | `src/tools/rag_retriever.py` |
| Typed prompt templates and Pydantic output parsers for Assessor feedback | `GRADING_PROMPT`, `GradeFeedback`, `parse_grade` |
| ReAct agent with a custom SQL tool for modules, salary and employers | `ReActSQLAgent` in `src/tools/db_queries.py` |
| Python REPL tool that executes submissions and captures output or errors | `src/tools/code_repl.py` |
| Unified StateGraph with a global TypedDict routing on intent | `src/state.py`, `src/agents/orchestrator.py` |
| MemorySaver checkpointer isolating state per learner thread | `build_orchestrator`, `new_thread_config` |
| Agentic RAG with a self-reflection conditional edge and reformulation | `advisor_retrieve` to `advisor_reflect` to `advisor_reformulate` |
| Evaluator-optimizer with an LLM-as-judge and a three round cap | `grade_judge`, `assessor_revise`, `after_judge` |
| HITL interrupt for tier-1 partner placements | `hitl_gate`, `PlacementRecommendation` |
| Structured agent messaging with verbose traceable logs | `AgentMessage`, `emit`, `protocol_log` |

## Acceptance criteria

- LangGraph does all orchestration. There is no linear chain anywhere in the routing; the only chains are the prompt templates inside the Assessor.
- Docstrings on every tool and generated function name the curriculum area it serves.
- Retrieval latency is measured on every call and printed in the notebook. The budget is 1000 ms; local queries land between one and three milliseconds.
- A failed SQL or sandbox call returns a structured `Unable to verify` message instead of raising. The notebook breaks the database path on purpose to show it.
- The evaluator-optimizer loop halts at three rounds. The notebook runs a submission that cannot satisfy the judge and shows the cap stopping it with an escalation.

## Limitations

The graph uses `MemorySaver`, as the brief requires, so threads survive inside one process and not across a restart. A sqlite checkpointer would be the production choice.

The judge rejects any submission that prints nothing, because there is no output to verify. That is the policy in the assessment document, and it means a correct function with no print statement is escalated to a human rather than auto-passed.

The router is a keyword classifier with a reason string. It is easy to test and easy to break with an unusual phrasing, which is why every routing decision is logged.

The 80 percent reduction in learner wait times is the client's target from the discovery call. It is not a measured result and the report presents it that way.
