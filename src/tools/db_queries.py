"""SQLite access to the Sprints learner database, plus the ReAct agent that uses it.

The CSV ships with the assignment. `build_database` loads it into SQLite once,
and every later read goes through a read-only connection with a statement
guard, so the Advisor Agent can look up completed modules, the EGP target
salary and preferred employers without any chance of writing to the file.
"""
from __future__ import annotations

import os
import re
import sqlite3
from typing import Any

import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..state import LEARNER_CSV, LEARNER_DB, TIER_ONE_PARTNERS, LearnerProfile

TABLE = "learners"
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger)\b",
    re.IGNORECASE,
)
ROW_LIMIT = 50


def build_database(csv_path: str = LEARNER_CSV, db_path: str = LEARNER_DB) -> dict:
    """Load sprints_learner_db.csv into SQLite and return a summary.

    Args:
        csv_path: path to the client CSV.
        db_path: where the SQLite file should live.
    """
    frame = pd.read_csv(csv_path)
    frame["preferred_employers"] = frame["preferred_employers"].fillna("")
    frame["name"] = frame["name"].fillna("")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        frame.to_sql(TABLE, connection, if_exists="replace", index=False)
        connection.execute(f"CREATE INDEX IF NOT EXISTS idx_learners_id ON {TABLE}(learner_id)")
        rows = connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    return {
        "db_path": db_path,
        "rows": int(rows),
        "tracks": sorted(frame["bootcamp_track"].unique().tolist()),
        "columns": list(frame.columns),
    }


def _connect(db_path: str = LEARNER_DB) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"learner database not found at {db_path}")
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    return connection


def _clean(sql: str) -> str:
    stripped = re.sub(r"--[^\n]*", " ", sql).strip().rstrip(";").strip()
    return stripped


def run_sql(sql: str, limit: int = ROW_LIMIT, db_path: str = LEARNER_DB) -> dict:
    """Run one read-only SELECT against the learner database.

    Args:
        sql: a single SELECT or WITH statement.
        limit: maximum rows returned.
        db_path: database file to read.

    Returns:
        A dict with ok, columns, rows, row_count and, on failure, an
        `Unable to verify` message the agents can pass to the learner.
    """
    statement = _clean(sql)
    if not statement.lower().startswith(("select", "with")):
        return _failure("Only SELECT statements are allowed against the learner database.")
    if FORBIDDEN.search(statement):
        return _failure("The statement contains a keyword that is not allowed on this connection.")
    if ";" in statement:
        return _failure("Only one statement can run per call.")
    try:
        with _connect(db_path) as connection:
            cursor = connection.execute(statement)
            rows = [dict(row) for row in cursor.fetchmany(limit)]
            columns = [description[0] for description in cursor.description or []]
        return {"ok": True, "columns": columns, "rows": rows, "row_count": len(rows), "sql": statement, "error": None}
    except Exception as exc:  # noqa: BLE001 - the agents need a structured failure, not a stack trace
        return _failure(f"{type(exc).__name__}: {exc}", sql=statement)


def _failure(error: str, sql: str = "") -> dict:
    return {
        "ok": False,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "sql": sql,
        "error": error,
        "message": f"Unable to verify from the learner database: {error}",
    }


def learner_profile(learner_id: str, db_path: str = LEARNER_DB) -> dict:
    """Fetch one learner as a typed profile.

    Args:
        learner_id: the SPR- identifier from the CSV.
        db_path: database file to read.
    """
    result = run_sql(f"SELECT * FROM {TABLE} WHERE learner_id = '{learner_id.strip()}'", db_path=db_path)
    if not result["ok"]:
        return result
    if not result["rows"]:
        return {
            "ok": False,
            "error": f"no learner with id {learner_id}",
            "message": f"Unable to verify: there is no learner with id {learner_id} in the database.",
        }
    row = result["rows"][0]
    profile = LearnerProfile(
        learner_id=row["learner_id"],
        name=row["name"],
        bootcamp_track=row["bootcamp_track"],
        completed_modules=int(row["completed_modules"]),
        python_assignment_score=int(row["python_assignment_score"]),
        target_salary_egp=int(row["target_salary_egp"]),
        preferred_employers=[part.strip() for part in str(row["preferred_employers"]).split(",") if part.strip()],
        readiness_status=row["readiness_status"],
    )
    return {"ok": True, "profile": profile.model_dump(), "error": None}


def employer_key(name: str) -> str:
    """Normalise an employer name so E& Egypt matches whatever spelling arrives."""
    cleaned = re.sub(r"[^a-z0-9 ]", "", name.lower()).replace("  ", " ").strip()
    return cleaned.replace(" ", "")


def is_tier_one(employer: str) -> bool:
    """Whether an employer is one of the named tier-1 partners."""
    return employer_key(employer) in {employer_key(name) for name in TIER_ONE_PARTNERS}


def learners_for_employer(
    employer: str,
    min_score: int = 60,
    min_modules: int = 6,
    limit: int = 10,
    db_path: str = LEARNER_DB,
) -> dict:
    """Find placement-ready learners who named an employer.

    Args:
        employer: employer name as it appears in the CSV, for example Fawry.
        min_score: minimum Python assignment score.
        min_modules: minimum completed modules.
        limit: maximum rows.
        db_path: database file to read.
    """
    pattern = f"%{employer.strip()}%"
    sql = (
        f"SELECT learner_id, name, bootcamp_track, completed_modules, python_assignment_score, "
        f"target_salary_egp, readiness_status FROM {TABLE} "
        f"WHERE preferred_employers LIKE '{pattern}' AND python_assignment_score >= {int(min_score)} "
        f"AND completed_modules >= {int(min_modules)} ORDER BY python_assignment_score DESC, completed_modules DESC "
        f"LIMIT {int(limit)}"
    )
    return run_sql(sql, limit=limit, db_path=db_path)


class SqlQueryInput(BaseModel):
    """Arguments for the SQL tool when an agent calls it."""

    sql: str = Field(description="A single SELECT statement against the learners table.")


def sql_tool_function(sql: str) -> dict:
    """LangChain tool entry point for read-only SQL."""
    return run_sql(sql)


sql_query = StructuredTool.from_function(
    func=sql_tool_function,
    name="sql_query",
    description=(
        "Run one read-only SELECT against the Sprints learner database (table: learners, columns: "
        "learner_id, name, bootcamp_track, completed_modules, python_assignment_score, "
        "target_salary_egp, preferred_employers, readiness_status)."
    ),
    args_schema=SqlQueryInput,
)


class ReActSQLAgent:
    """A small ReAct agent over the SQL tool.

    The loop is the classic one from the Sprint 1 curriculum: think about which
    column answers the question, act by calling the tool, read the observation,
    then answer from what came back. There is no model call here, so the planner
    is a deterministic mapping from question to query, but the tool call, the
    observation and the failure handling are real.
    """

    COLUMN_HINTS = {
        "completed_modules": ("module", "modules", "progress", "completed", "finished"),
        "python_assignment_score": ("score", "grade", "mark", "result"),
        "target_salary_egp": ("salary", "pay", "egp", "compensation", "package"),
        "preferred_employers": ("employer", "employers", "company", "companies", "prefer", "target company"),
        "readiness_status": ("readiness", "ready", "status", "placement ready"),
        "bootcamp_track": ("track", "bootcamp", "specialisation", "specialization"),
    }

    def __init__(self, db_path: str = LEARNER_DB, verbose: bool = True) -> None:
        self.db_path = db_path
        self.verbose = verbose

    def _say(self, prefix: str, text: str) -> None:
        if self.verbose:
            print(f"{prefix}: {text}")

    def plan(self, question: str) -> list[str]:
        """Choose the columns the question needs."""
        lowered = question.lower()
        columns = [
            column
            for column, hints in self.COLUMN_HINTS.items()
            if any(hint in lowered for hint in hints)
        ]
        return columns or ["completed_modules", "python_assignment_score", "target_salary_egp", "preferred_employers"]

    def answer(self, question: str, learner_id: str) -> dict:
        """Answer a question about one learner from the database.

        Args:
            question: the learner's question in plain language.
            learner_id: which learner the thread belongs to.
        """
        profile = learner_profile(learner_id, db_path=self.db_path)
        self._say("Thought", f"the question is about {', '.join(self.plan(question))} for {learner_id}")
        self._say("Action", f"learner_profile('{learner_id}')")
        if not profile["ok"]:
            self._say("Observation", profile.get("message", "no data"))
            return {"ok": False, "answer": profile.get("message", "Unable to verify."), "facts": {}, "error": profile.get("error")}

        facts = profile["profile"]
        self._say(
            "Observation",
            f"{facts['name']}, {facts['bootcamp_track']}, {facts['completed_modules']} modules, "
            f"score {facts['python_assignment_score']}, target {facts['target_salary_egp']} EGP, "
            f"employers {', '.join(facts['preferred_employers'])}",
        )
        columns = self.plan(question)
        parts = []
        if "completed_modules" in columns:
            parts.append(f"you have completed {facts['completed_modules']} modules")
        if "python_assignment_score" in columns:
            parts.append(f"your last Python assignment score is {facts['python_assignment_score']}")
        if "target_salary_egp" in columns:
            parts.append(f"your target salary is {facts['target_salary_egp']:,} EGP")
        if "preferred_employers" in columns:
            parts.append(f"your preferred employers are {', '.join(facts['preferred_employers']) or 'not recorded'}")
        if "readiness_status" in columns:
            parts.append(f"your readiness status is {facts['readiness_status']}")
        if "bootcamp_track" in columns:
            parts.append(f"you are on the {facts['bootcamp_track']} track")

        answer = f"{facts['name']}, " + "; ".join(parts) + "."
        self._say("Answer", answer)
        return {"ok": True, "answer": answer, "facts": facts, "columns": columns, "error": None}


if __name__ == "__main__":
    print(build_database())
    agent = ReActSQLAgent()
    print(agent.answer("How many modules have I completed and what is my target salary?", "SPR-1001"))
