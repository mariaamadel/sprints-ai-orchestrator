# Assessment and Grading Policy

This is the policy the Assessor Agent implements. It applies to every Python submission in every track. Learners can read it, and the student success team quotes it when a grade is disputed.

## The rubric

Python submissions are scored out of 100 in four parts.

Correctness is 50 points. The programme is run, and its output is compared with the expected output for the task. A program that does not run scores zero on correctness, whatever the code looks like.

Code quality is 20 points. Names, structure, duplication, and whether the code reads like one person wrote it. A working script with three copies of the same block loses most of these marks.

Error handling is 15 points. The submission should not crash on the obvious bad input, and where it catches something it should say what happened. An empty `except` block loses all 15.

Explanation is 15 points. A short note on what the code does, what was hard, and what the learner would change. Two sentences are enough; silence is not.

## Pass, review and fail

A score of 60 or above is a pass. Between 45 and 59 the submission is marked needs review and a human grader looks at it within two working days. Below 45 it is a fail and the learner gets the feedback and a re-submission slot.

The pass flag and the score must agree. A grade object with a score of 40 and a pass flag of true is invalid and is rejected before it reaches the learner.

## Running the code

Every submission is executed before it is graded. The execution happens in the grading sandbox, never in the platform process.

The sandbox has no network interfaces, no filesystem writes outside a temporary directory, a three second CPU limit, a 512 megabyte memory limit, a one megabyte file size limit and a five second wall clock limit. Imports of `os`, `sys`, `subprocess`, `socket`, `shutil`, `pathlib`, `ctypes`, `multiprocessing`, `importlib` and similar modules are refused. `open`, `exec`, `eval` and `compile` are removed from the builtins available to the snippet.

A submission that tries to reach the network, read a system file, or run forever is refused by the sandbox and receives the matching feedback: a blocked import, a missing builtin, a timeout, or a memory error. The refusal is part of the grade, not an error in the platform.

The Assessor Agent grades from evidence: the captured output, the error, the exit code and the duration. It does not grade from how the code looks alone.

## Feedback

Feedback comes back as two to six points. Each point names something concrete: a function, a variable, an error type, a line of output, or a missing case. "Good job" and "needs improvement" are not feedback and are rejected by the parser.

At least one point has to refer to what the execution showed, because that is the evidence a learner can act on. Where the program produced no output at all, the submission cannot be verified automatically and goes to a human grader with that reason attached.

## Iteration cap

The grade goes through an evaluator before it is returned. The evaluator checks the grade against the rubric and the execution evidence. If it rejects the grade, the Assessor revises it. The loop stops after three refinements.

Three is a hard cap. If the third revision is still rejected, the submission is escalated to a human grader with the evaluator's reasons, and the learner is told the grade is under review. The cap exists to bound latency and cost, and because the fourth round has not improved a grade in testing.

## Re-submission

A failed submission gets one re-submission slot per module. A re-submission is graded from scratch, not compared with the previous attempt. Plagiarism between learners is checked by the human grader, not by the automated path.

## What the automated path must never do

It must never invent an output. If the program printed nothing, the grade says the output was empty. If the program failed, the feedback quotes the error. If the database or the sandbox is unavailable, the answer is the structured `Unable to verify` message and the case goes to a human, not a guess.

Grades are evidence first. A grade that cannot be traced to an execution result is not a grade.
