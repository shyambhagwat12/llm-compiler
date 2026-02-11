"""SQLite trace store for GEPA program evolution.

Adapted from acdp-main's trace schema, redesigned for full program evolution.
Stores program candidates, per-example scores, LM call usage, and Pareto snapshots
across GEPA optimization runs. Complements GEPA's native run_dir (pickle) with
queryable persistent storage.
"""

import hashlib
import json
import logging
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS optimization_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_name       TEXT NOT NULL,
    model           TEXT NOT NULL,
    reflection_model TEXT,
    status          TEXT NOT NULL DEFAULT 'running',  -- running | completed | failed
    best_score      REAL,
    total_candidates INTEGER DEFAULT 0,
    total_metric_calls INTEGER DEFAULT 0,
    config_json     TEXT,        -- serialized optimization config
    started_at      REAL NOT NULL,
    finished_at     REAL,
    duration_seconds REAL
);

CREATE TABLE IF NOT EXISTS program_candidates (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES optimization_runs(run_id),
    iteration       INTEGER NOT NULL,
    source_code     TEXT NOT NULL,
    source_hash     TEXT NOT NULL,   -- SHA-256 of source_code for dedup
    val_score_avg   REAL,
    proposal_method TEXT,            -- reflective_mutation | merge | seed
    parent_ids      TEXT,            -- JSON array of parent candidate ids
    accepted        INTEGER DEFAULT 0,  -- 1 if accepted by GEPA
    build_error     TEXT,            -- non-null if program failed to build
    created_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS example_scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    INTEGER NOT NULL REFERENCES program_candidates(id),
    example_id      TEXT NOT NULL,   -- stringified example identifier
    score           REAL NOT NULL,
    feedback        TEXT,            -- rich feedback from llm_judge_rich
    output_summary  TEXT,            -- truncated output for debugging
    created_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS lm_calls (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES optimization_runs(run_id),
    candidate_id    INTEGER,         -- null for reflection LM calls
    phase           TEXT NOT NULL,    -- evaluate | reflect | propose
    model           TEXT NOT NULL,
    prompt_tokens   INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    cached_tokens   INTEGER DEFAULT 0,
    total_tokens    INTEGER DEFAULT 0,
    latency_ms      REAL,
    created_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pareto_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES optimization_runs(run_id),
    iteration       INTEGER NOT NULL,
    example_id      TEXT NOT NULL,
    best_candidate_id INTEGER NOT NULL REFERENCES program_candidates(id),
    best_score      REAL NOT NULL,
    created_at      REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_run ON program_candidates(run_id);
CREATE INDEX IF NOT EXISTS idx_candidates_score ON program_candidates(val_score_avg DESC);
CREATE INDEX IF NOT EXISTS idx_scores_candidate ON example_scores(candidate_id);
CREATE INDEX IF NOT EXISTS idx_scores_example ON example_scores(example_id);
CREATE INDEX IF NOT EXISTS idx_lm_calls_run ON lm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_pareto_run_iter ON pareto_snapshots(run_id, iteration);
"""


class TraceDB:
    """SQLite-backed trace store for GEPA optimization runs.

    Thread-safe via WAL mode. One DB per compilation run, stored alongside
    the artifact directory.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA_SQL)

        # Check/set schema version
        row = self._conn.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            self._conn.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
            self._conn.commit()

        self._current_run_id: int | None = None
        log.info(f"TraceDB initialized: {db_path}")

    @property
    def run_id(self) -> int | None:
        return self._current_run_id

    # ── Lifecycle ──

    def start_run(
        self,
        task_name: str,
        model: str,
        reflection_model: str | None = None,
        config: dict | None = None,
    ) -> int:
        """Start a new optimization run. Returns run_id."""
        cur = self._conn.execute(
            """INSERT INTO optimization_runs
               (task_name, model, reflection_model, config_json, started_at)
               VALUES (?, ?, ?, ?, ?)""",
            (task_name, model, reflection_model,
             json.dumps(config, default=str) if config else None,
             time.time()),
        )
        self._conn.commit()
        self._current_run_id = cur.lastrowid
        log.info(f"TraceDB: started run #{self._current_run_id}")
        return self._current_run_id

    def finish_run(
        self,
        status: str = "completed",
        best_score: float | None = None,
        total_candidates: int = 0,
        total_metric_calls: int = 0,
    ) -> None:
        """Mark current run as finished."""
        if self._current_run_id is None:
            return
        started = self._conn.execute(
            "SELECT started_at FROM optimization_runs WHERE run_id=?",
            (self._current_run_id,),
        ).fetchone()
        duration = time.time() - started[0] if started else 0
        self._conn.execute(
            """UPDATE optimization_runs SET
               status=?, best_score=?, total_candidates=?,
               total_metric_calls=?, finished_at=?, duration_seconds=?
               WHERE run_id=?""",
            (status, best_score, total_candidates, total_metric_calls,
             time.time(), duration, self._current_run_id),
        )
        self._conn.commit()
        log.info(f"TraceDB: finished run #{self._current_run_id} ({status}, score={best_score})")

    # ── Write operations ──

    def record_candidate(
        self,
        iteration: int,
        source_code: str,
        val_score_avg: float | None = None,
        proposal_method: str = "seed",
        parent_ids: list[int] | None = None,
        accepted: bool = False,
        build_error: str | None = None,
    ) -> int:
        """Record a program candidate. Returns candidate_id."""
        source_hash = hashlib.sha256(source_code.encode()).hexdigest()
        cur = self._conn.execute(
            """INSERT INTO program_candidates
               (run_id, iteration, source_code, source_hash, val_score_avg,
                proposal_method, parent_ids, accepted, build_error, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self._current_run_id, iteration, source_code, source_hash,
             val_score_avg, proposal_method,
             json.dumps(parent_ids) if parent_ids else None,
             1 if accepted else 0, build_error, time.time()),
        )
        self._conn.commit()
        return cur.lastrowid

    def record_score(
        self,
        candidate_id: int,
        example_id: str,
        score: float,
        feedback: str | None = None,
        output_summary: str | None = None,
    ) -> None:
        """Record a per-example score."""
        self._conn.execute(
            """INSERT INTO example_scores
               (candidate_id, example_id, score, feedback, output_summary, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (candidate_id, example_id, score, feedback,
             output_summary[:2000] if output_summary else None,
             time.time()),
        )
        self._conn.commit()

    def record_scores_batch(
        self,
        candidate_id: int,
        scores: list[tuple[str, float, str | None, str | None]],
    ) -> None:
        """Record multiple scores at once. Each tuple: (example_id, score, feedback, output_summary)."""
        now = time.time()
        self._conn.executemany(
            """INSERT INTO example_scores
               (candidate_id, example_id, score, feedback, output_summary, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(candidate_id, eid, score, fb,
              out[:2000] if out else None, now)
             for eid, score, fb, out in scores],
        )
        self._conn.commit()

    def record_lm_call(
        self,
        phase: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: float = 0,
        candidate_id: int | None = None,
    ) -> None:
        """Record an LM call with token usage."""
        self._conn.execute(
            """INSERT INTO lm_calls
               (run_id, candidate_id, phase, model, prompt_tokens,
                completion_tokens, cached_tokens, total_tokens, latency_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self._current_run_id, candidate_id, phase, model,
             prompt_tokens, completion_tokens, cached_tokens, total_tokens,
             latency_ms, time.time()),
        )
        self._conn.commit()

    def record_pareto_snapshot(
        self,
        iteration: int,
        pareto_front: dict[str, tuple[int, float]],
    ) -> None:
        """Record Pareto frontier state. pareto_front: example_id -> (best_candidate_id, best_score)."""
        now = time.time()
        self._conn.executemany(
            """INSERT INTO pareto_snapshots
               (run_id, iteration, example_id, best_candidate_id, best_score, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(self._current_run_id, iteration, eid, cid, score, now)
             for eid, (cid, score) in pareto_front.items()],
        )
        self._conn.commit()

    # ── Query helpers ──

    def get_best_programs(self, limit: int = 5) -> list[dict]:
        """Get top programs by validation score."""
        rows = self._conn.execute(
            """SELECT id, iteration, source_code, val_score_avg, proposal_method
               FROM program_candidates
               WHERE run_id=? AND val_score_avg IS NOT NULL
               ORDER BY val_score_avg DESC LIMIT ?""",
            (self._current_run_id, limit),
        ).fetchall()
        return [
            {"id": r[0], "iteration": r[1], "source_code": r[2],
             "val_score_avg": r[3], "proposal_method": r[4]}
            for r in rows
        ]

    def get_best_programs_for_example(self, example_id: str, limit: int = 3) -> list[dict]:
        """Get candidates that scored highest on a specific example."""
        rows = self._conn.execute(
            """SELECT es.candidate_id, es.score, es.feedback, pc.source_hash
               FROM example_scores es
               JOIN program_candidates pc ON es.candidate_id = pc.id
               WHERE es.example_id=? AND pc.run_id=?
               ORDER BY es.score DESC LIMIT ?""",
            (example_id, self._current_run_id, limit),
        ).fetchall()
        return [
            {"candidate_id": r[0], "score": r[1], "feedback": r[2], "source_hash": r[3]}
            for r in rows
        ]

    def get_worst_examples_for_candidate(self, candidate_id: int, limit: int = 5) -> list[dict]:
        """Get examples where a candidate scored lowest."""
        rows = self._conn.execute(
            """SELECT example_id, score, feedback, output_summary
               FROM example_scores
               WHERE candidate_id=?
               ORDER BY score ASC LIMIT ?""",
            (candidate_id, limit),
        ).fetchall()
        return [
            {"example_id": r[0], "score": r[1], "feedback": r[2], "output_summary": r[3]}
            for r in rows
        ]

    def get_persistent_failures(self, min_candidates: int = 2, max_score: float = 0.3) -> list[dict]:
        """Find examples that consistently fail across multiple candidates."""
        rows = self._conn.execute(
            """SELECT example_id, COUNT(*) as n_evals, AVG(score) as avg_score,
                      MIN(score) as min_score, MAX(score) as max_score
               FROM example_scores es
               JOIN program_candidates pc ON es.candidate_id = pc.id
               WHERE pc.run_id=?
               GROUP BY example_id
               HAVING COUNT(*) >= ? AND AVG(score) <= ?
               ORDER BY avg_score ASC""",
            (self._current_run_id, min_candidates, max_score),
        ).fetchall()
        return [
            {"example_id": r[0], "n_evals": r[1], "avg_score": r[2],
             "min_score": r[3], "max_score": r[4]}
            for r in rows
        ]

    def get_score_trajectory(self) -> list[dict]:
        """Get score progression over iterations."""
        rows = self._conn.execute(
            """SELECT iteration, val_score_avg, proposal_method, accepted
               FROM program_candidates
               WHERE run_id=? AND val_score_avg IS NOT NULL
               ORDER BY iteration""",
            (self._current_run_id,),
        ).fetchall()
        return [
            {"iteration": r[0], "val_score_avg": r[1],
             "proposal_method": r[2], "accepted": bool(r[3])}
            for r in rows
        ]

    def get_token_usage_summary(self) -> dict:
        """Get aggregate token usage for current run."""
        row = self._conn.execute(
            """SELECT
                SUM(prompt_tokens) as total_prompt,
                SUM(completion_tokens) as total_completion,
                SUM(cached_tokens) as total_cached,
                SUM(total_tokens) as total_tokens,
                COUNT(*) as n_calls,
                SUM(latency_ms) as total_latency_ms
               FROM lm_calls WHERE run_id=?""",
            (self._current_run_id,),
        ).fetchone()
        return {
            "total_prompt_tokens": row[0] or 0,
            "total_completion_tokens": row[1] or 0,
            "total_cached_tokens": row[2] or 0,
            "total_tokens": row[3] or 0,
            "n_calls": row[4] or 0,
            "total_latency_ms": row[5] or 0,
        }

    def get_candidate_count(self) -> int:
        """Get total number of candidates in current run."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM program_candidates WHERE run_id=?",
            (self._current_run_id,),
        ).fetchone()
        return row[0] if row else 0

    def get_run_summary(self) -> dict | None:
        """Get summary of current run."""
        if self._current_run_id is None:
            return None
        row = self._conn.execute(
            """SELECT run_id, task_name, model, status, best_score,
                      total_candidates, total_metric_calls, duration_seconds
               FROM optimization_runs WHERE run_id=?""",
            (self._current_run_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "run_id": row[0], "task_name": row[1], "model": row[2],
            "status": row[3], "best_score": row[4],
            "total_candidates": row[5], "total_metric_calls": row[6],
            "duration_seconds": row[7],
        }

    def close(self):
        """Close the database connection."""
        self._conn.close()
