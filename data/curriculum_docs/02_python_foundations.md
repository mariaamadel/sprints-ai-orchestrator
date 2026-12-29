# Python Foundations for AI Work

This document is the shared reference for the Python that every Sprints track assumes. It is used in the Advanced Agentic AI track from module 1, in the Backend track from week 1, and as remedial reading in the Data Science and Frontend tracks when a learner's code suggests a gap.

## Data structures

The dictionary is the workhorse. A learner should be able to build one from two lists, read a missing key without crashing, and explain why `dict.get` is safer than square brackets when the key might not exist.

Lists and tuples: a list when the collection changes, a tuple when it does not. Sets for membership tests, because `in` on a set is constant time and on a list it is not.

Comprehensions are expected by module 3. A comprehension that is too clever to read in one pass should be a loop with a name. Style is graded, and unreadable code loses marks even when it works.

## Functions and structure

A function does one thing and says what it does in its name. Arguments are typed where the type is not obvious. Return values are consistent: a function that returns a dictionary in one branch and `None` in another is a bug in waiting, and the assessment rubrics call it out.

Docstrings are required on anything that another person will call. For tools and agent-facing functions the docstring is not decoration: the model reads it to decide when to call the tool, so it has to say what the function does, what the arguments mean, and what comes back.

## Errors and exceptions

Catch what you can handle and let the rest fail loudly. `except Exception: pass` is an automatic deduction in every rubric in this programme. When a function calls something that can fail for reasons outside the program, such as a database, a file, or a subprocess, it returns a structured failure rather than raising into the caller.

A structured failure means a dictionary or model with a flag, a message a human can read, and enough detail to debug. In this programme the standard shape is `{"ok": False, "error": "...", "message": "Unable to verify: ..."}`. The phrase `Unable to verify` is the agreed wording for the case where a tool could not answer and the agent must not guess.

## Files, processes and the outside world

Reading a file is `open` with a context manager. Writing a file is the same in write mode. Running another program is `subprocess`, and it is the only correct way to run untrusted code: in a separate process, with a timeout, with limits, and with no assumption that it will finish.

The programme's rule is simple. Learner submitted code never runs in the same process as the platform. It runs in a sandbox with a wall clock limit, a memory limit, a file size limit and no network. A learner who writes code that tries to read `/etc/passwd` should get a refusal, not a lecture.

## Testing

Every module from 5 onwards expects at least a smoke test. A smoke test runs the code once with a known input and checks the output. Pytest is the tool taught, but a script that asserts three cases and prints pass or fail is accepted in the earlier modules.

The habit that matters: run the code, look at the output, and never submit something that has not been executed. The grading sandbox is not the first place a submission should run.

## Environment and reproducibility

One virtual environment per project, one `requirements.txt` with pinned versions, and a README that a stranger can follow. The standard sequence is `python -m venv .venv`, activate, `pip install -r requirements.txt`, then run the entry point. If a project needs an API key, the README names the environment variable and the project fails with a clear message when it is missing, rather than a stack trace from three libraries deep.

## Typing

Type hints on function signatures, Pydantic models at the boundaries where data enters the system, and plain dictionaries inside. Typed state is a requirement in the agent tracks: a `TypedDict` that names every key the graph carries is easier to review than a dictionary that grows keys as the project grows.

## Common reasons a submission loses marks

The four recurring problems in graded work are a function that returns nothing useful, an exception swallowed with no message, a script that has never been run, and a docstring that restates the function name. Each of them costs marks in every rubric, and each of them is easy to fix before submission.

## Assignment scoring

Python assignments are scored out of 100. Correctness is half the marks, code quality a fifth, error handling fifteen percent, and explanation the remainder. The pass mark is 60. Feedback comes back as two to six points, each naming something concrete in the code: a function name, an error, or a line of output.
