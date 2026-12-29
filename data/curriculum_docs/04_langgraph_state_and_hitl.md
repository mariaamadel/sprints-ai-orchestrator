# LangGraph: State, Memory and Human Review

Reference document for modules 8 to 12 of the Advanced Agentic AI track, and the document behind the orchestrator design in this repository.

## The state object

A LangGraph application is a state machine over one typed object. The state is a `TypedDict` that names every key the graph carries, and each node returns only the keys it changed. Two agents writing the same key without agreeing on the shape is the most common way a multi-agent graph becomes unmaintainable.

Reducers decide how a key merges. A list of messages needs an append reducer, because the default behaviour replaces the list and the conversation disappears. A counter needs a replace, not an append. Naming the reducer next to the key is worth the two lines.

## Nodes and edges

A node is a function from state to a partial state. An edge is a transition. A conditional edge is a function that reads the state and returns the name of the next node. Routing is therefore ordinary Python, which is the point: a router can be tested without running the graph.

A router should be small and explainable. The pattern used in this programme is a scored keyword classifier with a reason string attached to the decision, so a wrong route can be diagnosed from the log rather than guessed at.

## Checkpointing and thread identity

A checkpointer writes the state after every step. `MemorySaver` keeps it in process memory, which is enough for a demonstration and for tests, and loses everything when the process ends. A sqlite or postgres checkpointer survives a restart.

The thread identifier is the unit of isolation. Every learner gets their own thread id, and no two learners may share one. Getting this wrong leaks one learner's conversation into another's, which is a data protection incident rather than a bug.

A conversation resumed on the same thread id continues where it stopped, including the message history. A conversation started on a new thread id starts clean. Both are needed: the first for multi-turn support, the second when a learner asks to start over.

## Interrupts and human review

An interrupt suspends the graph and hands a payload to whoever is driving it. The graph stays suspended until it is resumed with a decision. This is the mechanism behind every human approval gate in the programme.

The pattern that matters is the pause before an irreversible action. Sending a placement recommendation to a hiring partner is irreversible in the sense that the partner has seen it. So the graph pauses, a human reads the recommendation with its evidence, and resumes with approve or reject plus a note.

A gate without evidence is theatre. The payload has to carry the facts the human needs to decide, and the decision has to be written back into the state so the audit trail shows who approved what and when.

## Evaluator and optimizer

Two roles. The worker produces something, the judge checks it against a rubric, and the loop repeats until the judge approves or the cap is reached. Three refinements is the programme's cap, chosen because a fourth round has never improved a grade in the internal tests and has occasionally made it worse.

The judge has to be mechanical. Checks like "the score is above the pass mark but the code raised an exception", or "the feedback does not name anything in the submission", are decidable and reproducible. A judge whose verdict cannot be explained is not a judge.

When the cap is reached without approval, the correct behaviour is to stop and hand the item to a human, with the judge's reasons attached. Looping again, or quietly accepting the last draft, both hide the failure.

## Multi-agent communication

Agents talk through messages with a fixed envelope: who sent it, who receives it, what the intent is, what the content is, and a trace identifier. The envelope makes verbose logging useful, because a run can be replayed from the log alone.

`HumanMessage`, `AIMessage` and `ToolMessage` cover the conversation with a user and the calls to tools. The orchestrator-worker envelope covers the internal hops. Both are kept in the state, and both are printed in verbose mode.

The design rule: if the log does not let you say which agent decided what, in order, the design is too clever.

## Practical guidance

Keep node functions short enough to read in one screen. Keep tool functions honest about failure. Keep the state flat where possible, because a nested state is hard to checkpoint and harder to diff. Test the router and the judge as plain functions before wiring them into a graph, since both are ordinary Python and neither needs a graph to be tested.

A graph that cannot be run twice with the same input and produce the same routing is not ready to show a client.
