"""The Assessor Agent: sandboxed execution, structured grading, evaluator loop.

The Assessor runs a submission in the grading sandbox, grades it against the
rubric in the assessment policy, and hands the grade to a judge. The judge
checks the grade against the execution evidence. A rejected grade goes back for
revision, up to three rounds, after which the submission is escalated to a human
grader rather than looped again.

The model call is a deterministic stand-in. There is no model API key in this
environment, so `LocalAssessorModel` writes the grade JSON from the execution
evidence, and `parse_grade` validates it through the Pydantic parser exactly as
a hosted model's response would be validated.
"""
from __future__ import annotations

import json
import re

from langchain_core.prompts import PromptTemplate
from pydantic import ValidationError

from ..state import PASS_MARK, GradeFeedback

RUBRIC = {
    "correctness": 50,
    "code_quality": 20,
    "error_handling": 15,
    "explanation": 15,
}

GRADING_PROMPT = PromptTemplate.from_template(
    """You are the Sprints Assessor Agent. Grade the Python submission against the rubric.

Rubric: {rubric}
Expected output: {expected}
Submission:
```python
{code}
```
Execution evidence:
stdout: {stdout}
stderr: {stderr}
exit code: {exit_code}
timed out: {timed_out}
duration_ms: {duration_ms}
Revision round: {revision}
Judge notes from the previous round: {judge_notes}

Return JSON only, with keys score (integer 0 to 100), feedback_points (two to six strings,
each naming something concrete in the submission or its execution), pass_status (boolean).
The pass flag must agree with a pass mark of {pass_mark}."""
)


def extract_code(query: str) -> str:
    """Pull the Python submission out of the learner's message."""
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", query, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    after = re.search(r"(?:code|submission)\s*:\s*(.+)$", query, re.DOTALL | re.IGNORECASE)
    if after:
        return after.group(1).strip()
    return ""


def extract_expected(query: str) -> str | None:
    """Read an expected output out of the question when the learner gives one."""
    match = re.search(r"expected(?:\s+output)?\s*(?:is|:)\s*([^\n]+)", query, re.IGNORECASE)
    if not match:
        return None
    value = match.group(1).strip().strip('"').strip("'")
    value = re.split(r"\s+for\s+|\s+when\s+|,\s+", value)[0].strip()
    return value.rstrip(".").strip() or None


def output_matches(actual: str, expected: str) -> bool:
    """Compare program output with the expected value.

    A learner who prints 20.0 for an expected 20 has produced the right number,
    so numbers are compared as numbers before the strings are compared.
    """
    left, right = actual.strip(), expected.strip()
    if left == right:
        return True
    try:
        return abs(float(left) - float(right)) < 1e-9
    except ValueError:
        return left.lower() == right.lower()


def parse_grade(payload: str) -> GradeFeedback:
    """Validate model output through the Pydantic parser.

    Args:
        payload: JSON text from the grading call.

    Raises:
        ValidationError: when the payload does not match the contract.
    """
    text = payload.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return GradeFeedback.model_validate_json(text)


class LocalAssessorModel:
    """Deterministic stand-in for the grading model."""

    def grade_json(
        self,
        code: str,
        execution: dict,
        expected: str | None,
        revision: int = 0,
        judge_notes: list[str] | None = None,
    ) -> str:
        """Render the grading prompt and return the grade as JSON text."""
        prompt = GRADING_PROMPT.format(
            rubric=json.dumps(RUBRIC),
            expected=expected or "not given",
            code=code,
            stdout=execution.get("stdout", ""),
            stderr=execution.get("stderr", ""),
            exit_code=execution.get("exit_code"),
            timed_out=execution.get("timed_out"),
            duration_ms=execution.get("duration_ms"),
            revision=revision,
            judge_notes="; ".join(judge_notes or []) or "none",
            pass_mark=PASS_MARK,
        )
        self.last_prompt = prompt
        if revision == 0:
            return json.dumps(self._structural_grade(code, execution))
        return json.dumps(self._evidence_grade(code, execution, expected, judge_notes or []))

    def _structural_grade(self, code: str, execution: dict) -> dict:
        """First pass: score the shape of the code, not what it did."""
        score = 40
        points = []
        if re.search(r"^\s*def\s+\w+\(", code, re.MULTILINE):
            score += 15
            points.append("The submission defines a function, which the task asked for.")
        if "print(" in code:
            score += 10
            points.append("The script prints its result, so the marker can see an output.")
        if len(code.strip()) > 80:
            score += 10
            points.append("There is enough code here to be a real attempt rather than a stub.")
        if '"""' in code or "#" in code:
            score += 5
            points.append("The submission carries a comment or docstring.")
        if len(points) < 2:
            points.append("The submission is short, so there is little to assess.")
        score = max(0, min(100, score))
        return {"score": score, "feedback_points": points[:4], "pass_status": score >= PASS_MARK}

    def _evidence_grade(
        self, code: str, execution: dict, expected: str | None, judge_notes: list[str]
    ) -> dict:
        """Second pass and later: grade from what the sandbox actually observed."""
        stdout = (execution.get("stdout") or "").strip()
        error = execution.get("error") or (execution.get("stderr") or "").strip().splitlines()[-1:] or ""
        if isinstance(error, list):
            error = error[0] if error else "unknown error"

        if not code.strip():
            return {
                "score": 0,
                "feedback_points": [
                    "No Python code was found in the message.",
                    "Send the submission inside a fenced python block and it can be graded.",
                ],
                "pass_status": False,
            }
        if execution.get("timed_out"):
            return {
                "score": 25,
                "feedback_points": [
                    f"The program was stopped after {execution.get('timeout_s')} seconds, so it never finished.",
                    "Look for a loop whose exit condition is never reached, then resubmit.",
                ],
                "pass_status": False,
            }
        if not execution.get("ok"):
            return {
                "score": 35,
                "feedback_points": [
                    f"The program stopped with {error}.",
                    "Fix the failing line and run it yourself before resubmitting, because the marker only sees the error.",
                    "Error handling is part of the rubric and an uncaught exception loses those marks.",
                ],
                "pass_status": False,
            }
        if not stdout:
            return {
                "score": 45,
                "feedback_points": [
                    "The program ran without an error but printed nothing.",
                    "There is no output to compare with the expected result, so correctness cannot be verified.",
                    "Add a print of the final value and resubmit.",
                ],
                "pass_status": False,
            }
        if expected:
            actual = stdout.splitlines()[-1].strip()
            if not output_matches(actual, expected):
                return {
                    "score": 45,
                    "feedback_points": [
                        f"The program printed {actual!r} where the task expected {expected.strip()!r}.",
                        "The calculation runs but the arithmetic is off, so check the formula on a small input.",
                        "Correctness carries 50 of the 100 marks and this does not reach it.",
                    ],
                    "pass_status": False,
                }
            return {
                "score": 92,
                "feedback_points": [
                    f"The program printed {actual!r}, which matches the expected output.",
                    "The function is named clearly and the print statement makes the result checkable.",
                    "Error handling is thin: a non numeric input would raise rather than explain.",
                ],
                "pass_status": True,
            }
        return {
            "score": 75,
            "feedback_points": [
                f"The program ran and printed {stdout.splitlines()[-1][:60]!r}.",
                "No expected output was given, so correctness is judged on the code path only.",
                "Add a docstring to the function so another engineer can read it quickly.",
            ],
            "pass_status": True,
        }


class Judge:
    """The evaluator in the evaluator-optimizer pair.

    Every check is mechanical, so the same grade and the same execution always
    produce the same verdict. The judge never rewrites the grade; it returns
    reasons and the optimizer does the revision.
    """

    def review(self, grade: GradeFeedback, execution: dict, code: str, expected: str | None) -> tuple[bool, list[str]]:
        """Check a grade against the rubric and the execution evidence."""
        problems: list[str] = []
        stdout = (execution.get("stdout") or "").strip()

        if not code.strip():
            problems.append("There is no code to grade.")
        if not grade.consistent(PASS_MARK):
            problems.append(
                f"The pass flag {grade.pass_status} contradicts a score of {grade.score} against a pass mark of {PASS_MARK}."
            )
        if not execution.get("ok") and grade.score >= PASS_MARK:
            problems.append(
                f"The program did not run cleanly ({execution.get('error') or 'unknown error'}) but the score is {grade.score}."
            )
        if execution.get("ok") and not stdout:
            problems.append("The program printed nothing, so correctness cannot be verified from the evidence.")
        if execution.get("timed_out") and grade.score >= 40:
            problems.append(f"The program timed out but the score is {grade.score}, which is too high for a program that never finished.")
        if (
            expected
            and execution.get("ok")
            and stdout
            and grade.score >= PASS_MARK
            and not output_matches(stdout.splitlines()[-1].strip(), expected)
        ):
            problems.append(
                f"The output {stdout.splitlines()[-1].strip()!r} does not match the expected {expected.strip()!r}."
            )

        evidence_tokens = set()
        for chunk in (stdout, execution.get("stderr") or "", execution.get("error") or ""):
            evidence_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", chunk.lower()))
        evidence_tokens.update({"timeout", "timed", "output", "error", "exception", "printed", "ran"})
        if not any(token in point.lower() for point in grade.feedback_points for token in evidence_tokens):
            problems.append("None of the feedback points refers to what the execution showed.")

        return (not problems), problems
