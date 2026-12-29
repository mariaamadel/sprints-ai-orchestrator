# Advanced Agentic AI Track: Module Guide

Track code: AAAI. Fifteen modules, delivered over fourteen weeks, four live sessions per week plus a lab. This guide is the reference the student success team uses when a learner asks what a module covers, what order to take them in, and what a module is assessed on.

## Module 1: Python for AI Engineers

The entry module assumes basic syntax and spends its time on the parts of Python that agent work leans on: dictionaries as the default data structure, list and dict comprehensions, functions that return structured values, exceptions, and the standard library modules `json`, `re`, and `datetime`. Assessment is a set of small exercises, no project.

Learners who cannot write a function that returns a dictionary without help should not move past this module. It is the most common source of trouble later in the track.

## Module 2: Prompt Engineering and Structured Output

Covers prompt templates, system and user roles, few shot examples, and the discipline of asking a model for a fixed shape. The second half is output parsing: why a regex over prose is fragile, how a JSON schema fixes the contract, and how Pydantic models catch a malformed response before it reaches a learner or a client.

The assessment asks for one prompt template and one Pydantic output parser, tested against three inputs including one deliberately broken response.

## Module 3: LangChain Foundations

Chains, runnables, prompt templates, and the difference between a linear chain and a graph. The module ends with a small pipeline that loads a document, splits it, and answers a question with citations. Learners are told plainly that a linear chain is fine for a fixed pipeline and the wrong tool for anything that branches on a decision.

## Module 4: Tools and Function Calling

How a model is given a tool: the schema, the description, the argument validation, and the loop that lets the model call the tool and read the result. Covers `bind_tools`, tool descriptions that actually help the model choose correctly, and the failure mode where a tool raises an exception and the agent has no path back.

The lab builds a calculator tool and a lookup tool, then forces each to fail to see what the agent does.

## Module 5: ReAct Agents

Reasoning and acting in a loop: think, choose a tool, observe, repeat. The module covers the four parts of a ReAct trace (Thought, Action, Observation, Answer), the step limit that stops a runaway loop, and why an agent with three good tools beats an agent with twelve vague ones.

Assessment: a ReAct agent over a small SQLite database that answers three questions about a record. A learner who writes the loop without a step limit loses marks.

## Module 6: Retrieval Augmented Generation

The full ingestion path: load, clean, chunk, embed, store, retrieve, cite. Chunk size and overlap are treated as decisions with consequences rather than defaults. The module explains why a 500 token chunk with 50 tokens of overlap is a sensible starting point for curriculum text and why a legal contract might want something different.

## Module 7: Vector Databases and Chroma

Embeddings, distance metrics, collections, persistence, and the operational side of a vector store: how to rebuild an index, how to tell a stale index from a bad embedding, and how to measure retrieval latency. The module sets the team's working budget of 1000 milliseconds per retrieval, measured from the moment the query is issued to the moment chunks come back.

## Module 8: LangGraph State and Routing

StateGraph, typed state, nodes, edges, conditional edges, and the router pattern. The key idea is that the state object is the contract: every node reads the same typed dictionary and returns only the keys it changed. The module covers reducers, why a message list needs an append reducer, and how to keep a growing state from becoming unreadable.

## Module 9: Memory and Checkpointing

Short term memory inside one turn, long term memory across turns, and the checkpointer that makes a conversation resumable. Covers `MemorySaver`, thread identifiers, why two learners must never share a thread id, and what a checkpoint actually stores. The module also covers trimming and summarising history so a long thread does not overflow the context window.

## Module 10: Human in the Loop

The interrupt primitive, the pause and resume cycle, and the decisions that should never be automated. Placement approvals, refunds, and anything that commits a partner to a candidate belong here. Learners write a graph that stops before a final action, then resume it with an explicit approval.

## Module 11: Evaluator and Optimizer

Two roles: one produces work, the other judges it against a rubric, and the loop continues until the judge approves or a cap is reached. The module insists on a hard cap of three refinement rounds, because an evaluator that can loop forever is a cost incident waiting to happen. Learners also learn to write a judge whose checks are mechanical enough to be trusted.

## Module 12: Multi-Agent Orchestration

Orchestrator and worker patterns, when to split an agent into two, and how the agents talk to each other. Covers message schemas, the difference between a handoff and a shared state, and the logging that makes a multi-agent run debuggable. The rule taught here: if you cannot read the trace and say which agent decided what, the design is too clever.

## Module 13: Model Context Protocol

What MCP is, why a tool server is better than a function copied into every agent, and how a client connects to a server over stdio. The lab wraps an existing function as an MCP tool and calls it from an agent.

## Module 14: Evaluation, Safety and Cost

Offline evaluation sets, regression tests for prompts, sandboxing untrusted code, token and latency budgets, and what to log for an audit. The safety half covers prompt injection, untrusted tool output, and the rule that model output is never executed without a sandbox around it.

## Module 15: Capstone

A multi-agent system against a client brief, delivered with a written report, a short demo and a repository that someone else can run. Graded on functional completeness, quality, integration of the earlier modules, documentation and the demo.

## Progression rules

A learner moves to the next module when the current one is assessed and passed at 60 or above. The platform counts a module as completed when its assessment is passed and its lab is submitted. Fifteen completed modules with a score of 60 or above is the academic side of placement readiness; the career team applies its own checks on top of that.

Learners who fail the same module twice are moved to a review queue and contacted by a human advisor within two working days. The platform never marks a learner as dropped automatically; that decision belongs to the student success lead.
