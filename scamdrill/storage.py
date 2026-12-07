"""Research data store.

Design constraints come from the study, not from convenience:

* Telegram user IDs are never stored. A participant is identified by an HMAC
  of their Telegram ID under a deployment secret, so the database cannot be
  re-identified without that secret, and the same person is still recognisable
  across sessions for pre/post comparison.
* Every stored message is redacted first (see `safety.redact_for_storage`).
* Withdrawal is real. `withdraw()` deletes the participant's rows outright
  rather than flagging them, which is what a consent form promising withdrawal
  actually commits you to.
* Allocation is auditable without being identifying. The randomisation
  sequences live in their own tables with no participant column, so
  withdrawal removes who was allocated while the sequence itself - the record
  that allocation was random - survives.
* The one identifying value the bot ever keeps is a Telegram chat ID, and only
  for a participant who opts in to a follow-up reminder. It sits in its own
  table, is erased as soon as the reminder is sent, is deleted on withdrawal,
  and is never exported.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .codebook import AGE_BANDS
from .instruments import FORM_ORDERS

CONSENT_VERSION = "2026-10-16.2"

SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    participant_id   TEXT PRIMARY KEY,
    consented_at     TEXT,
    consent_version  TEXT,
    created_at       TEXT NOT NULL,
    arm              TEXT,
    form_order       TEXT,
    assigned_persona TEXT,
    allocated_at     TEXT,
    entry_token      TEXT,
    completion_code  TEXT,
    congruence       TEXT
);

CREATE TABLE IF NOT EXISTS allocations (
    position   INTEGER PRIMARY KEY AUTOINCREMENT,
    block      INTEGER NOT NULL,
    arm        TEXT NOT NULL,
    form_order TEXT NOT NULL,
    used       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

-- Congruence condition (does the case target the participant's own age
-- band?), in permuted blocks within each arm x age-band stratum.
CREATE TABLE IF NOT EXISTS congruence_allocations (
    position   INTEGER PRIMARY KEY AUTOINCREMENT,
    stratum    TEXT NOT NULL,
    block      INTEGER NOT NULL,
    condition  TEXT NOT NULL,
    used       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

-- Opt-in follow-up reminders. chat_id is erased once the reminder is sent.
CREATE TABLE IF NOT EXISTS followups (
    participant_id TEXT PRIMARY KEY,
    chat_id        INTEGER,
    due_at         TEXT NOT NULL,
    reminded_at    TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    participant_id TEXT NOT NULL REFERENCES participants(participant_id),
    persona_id     TEXT NOT NULL,
    model          TEXT,
    started_at     TEXT NOT NULL,
    ended_at       TEXT,
    end_reason     TEXT,
    turns          INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id),
    idx         INTEGER NOT NULL,
    role        TEXT NOT NULL,
    stage       TEXT,
    strategies  TEXT,
    text        TEXT NOT NULL,
    safety_notes TEXT,
    signals     TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measures (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,
    session_id     TEXT,
    phase          TEXT NOT NULL,
    instrument     TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    response       TEXT NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT,
    participant_id TEXT NOT NULL,
    kind           TEXT NOT NULL,
    payload        TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS debriefs (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_measures_participant ON measures(participant_id);
CREATE INDEX IF NOT EXISTS idx_sessions_participant ON sessions(participant_id);
"""

# Columns added after the first release. A database created before them is
# migrated in place on open.
_ADDED_COLUMNS = {
    "participants": {
        "arm": "TEXT",
        "form_order": "TEXT",
        "assigned_persona": "TEXT",
        "allocated_at": "TEXT",
        "entry_token": "TEXT",
        "completion_code": "TEXT",
        "congruence": "TEXT",
    },
    "turns": {"signals": "TEXT"},
}

# Arms that are matched to a case, and so get a persona assigned.
CASE_ARMS = {"drill", "awareness"}

# Congruence conditions, and the record kept when one cannot be assigned
# (age declined, or no persona at the needed distance).
CONGRUENT = "congruent"
INCONGRUENT = "incongruent"
CONGRUENCE_UNASSIGNED = "unassigned"
_CONGRUENCE_BLOCK = (CONGRUENT, CONGRUENT, INCONGRUENT, INCONGRUENT)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def participant_id(telegram_user_id: int, salt: str) -> str:
    """Pseudonymous, stable, and not reversible without the deployment salt."""
    digest = hmac.new(
        salt.encode("utf-8"), str(telegram_user_id).encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"p_{digest[:20]}"


@dataclass(frozen=True)
class Allocation:
    arm: str
    form_order: str
    persona_id: str | None
    congruence: str | None = None


@dataclass
class SessionRow:
    session_id: str
    persona_id: str
    started_at: str
    ended_at: str | None
    end_reason: str | None
    turns: int


class Store:
    def __init__(self, path: Path, rng: random.Random | None = None):
        # Allocation randomness comes from the OS by default; tests pass a
        # seeded generator so a sequence can be reproduced.
        self._rng = rng or secrets.SystemRandom()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with closing(self._conn.cursor()) as cur:
            cur.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        for table, columns in _ADDED_COLUMNS.items():
            existing = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}
            for column, kind in columns.items():
                if column not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    def close(self) -> None:
        self._conn.close()

    # -- participants ----------------------------------------------------

    def ensure_participant(self, pid: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO participants (participant_id, created_at) VALUES (?, ?)",
            (pid, _now()),
        )
        self._conn.commit()

    def record_consent(self, pid: str) -> None:
        self.ensure_participant(pid)
        self._conn.execute(
            "UPDATE participants SET consented_at = ?, consent_version = ? WHERE participant_id = ?",
            (_now(), CONSENT_VERSION, pid),
        )
        self._conn.commit()

    def has_consented(self, pid: str) -> bool:
        row = self._conn.execute(
            "SELECT consented_at, consent_version FROM participants WHERE participant_id = ?",
            (pid,),
        ).fetchone()
        return bool(row and row["consented_at"] and row["consent_version"] == CONSENT_VERSION)

    def set_entry_token(self, pid: str, token: str) -> None:
        """Record the recruitment token once; a later link does not overwrite it."""
        self.ensure_participant(pid)
        self._conn.execute(
            "UPDATE participants SET entry_token = ? "
            "WHERE participant_id = ? AND entry_token IS NULL",
            (token, pid),
        )
        self._conn.commit()

    def entry_token(self, pid: str) -> str | None:
        row = self._conn.execute(
            "SELECT entry_token FROM participants WHERE participant_id = ?", (pid,)
        ).fetchone()
        return row["entry_token"] if row else None

    # -- allocation ------------------------------------------------------

    def allocation(self, pid: str) -> Allocation | None:
        row = self._conn.execute(
            "SELECT arm, form_order, assigned_persona, congruence FROM participants "
            "WHERE participant_id = ?",
            (pid,),
        ).fetchone()
        if not row or not row["arm"]:
            return None
        return Allocation(row["arm"], row["form_order"], row["assigned_persona"], row["congruence"])

    def allocate(
        self, pid: str, arms: tuple[str, ...], persona_ids: list[str], defer_case: bool = False
    ) -> Allocation:
        """Assign arm, form order, and case, once per participant.

        Arm and form order come from permuted blocks: each block holds every
        arm crossed with every form order exactly once, shuffled, so the arms
        stay balanced at every multiple of the block size and form order is
        balanced within each arm. Within an arm, the case is the least-used
        one so far (ties broken at random), which keeps scenarios balanced
        across arms without making the next assignment predictable.

        With `defer_case`, case arms get no case yet: it is assigned by
        `assign_case` once the participant's age band is known.
        """
        existing = self.allocation(pid)
        if existing:
            return existing
        self.ensure_participant(pid)
        with self._conn:
            row = self._next_slot(arms)
            self._conn.execute("UPDATE allocations SET used = 1 WHERE position = ?", (row["position"],))
            arm, order = row["arm"], row["form_order"]
            persona = (
                self._least_used_persona(arm, persona_ids)
                if arm in CASE_ARMS and not defer_case
                else None
            )
            self._conn.execute(
                "UPDATE participants SET arm = ?, form_order = ?, assigned_persona = ?, "
                "allocated_at = ? WHERE participant_id = ?",
                (arm, order, persona, _now(), pid),
            )
        return Allocation(arm, order, persona)

    def assign_case(self, pid: str, age_band: str | None, persona_bands: dict[str, str]) -> Allocation:
        """Assign a deferred case by congruence with the participant's age band (RQ2).

        The condition - congruent (the case targets the participant's own age
        band) or incongruent (it targets the band furthest from theirs) - comes
        from permuted blocks of four within the participant's arm x age-band
        stratum, so the conditions stay balanced inside every stratum the
        interaction is estimated in. The case is then the least-used persona
        in that condition's pool. A participant who declined their age, or
        whose band has no persona in the drawn pool, gets an ordinary balanced
        case and is recorded as `unassigned`, so they stay in the RQ3 analysis
        and out of the RQ2 one.
        """
        allocation = self.allocation(pid)
        if allocation is None or allocation.arm not in CASE_ARMS or allocation.persona_id:
            return allocation
        bands = list(AGE_BANDS)
        condition, pool = CONGRUENCE_UNASSIGNED, sorted(persona_bands)
        if age_band in bands:
            stratum = f"{allocation.arm}|{age_band}"
            drawn = self._next_condition(stratum)
            mine = bands.index(age_band)
            distance = {
                persona: abs(bands.index(band) - mine)
                for persona, band in persona_bands.items()
                if band in bands
            }
            target = 0 if drawn == CONGRUENT else max(distance.values(), default=0)
            candidates = sorted(p for p, d in distance.items() if d == target)
            if candidates and (drawn == CONGRUENT or target > 0):
                condition, pool = drawn, candidates
        with self._conn:
            persona = self._least_used_persona(allocation.arm, pool)
            self._conn.execute(
                "UPDATE participants SET assigned_persona = ?, congruence = ? WHERE participant_id = ?",
                (persona, condition, pid),
            )
        return Allocation(allocation.arm, allocation.form_order, persona, condition)

    def _next_condition(self, stratum: str) -> str:
        query = (
            "SELECT position, condition FROM congruence_allocations "
            "WHERE used = 0 AND stratum = ? ORDER BY position LIMIT 1"
        )
        with self._conn:
            row = self._conn.execute(query, (stratum,)).fetchone()
            if row is None:
                block = list(_CONGRUENCE_BLOCK)
                self._rng.shuffle(block)
                number = (
                    self._conn.execute(
                        "SELECT MAX(block) FROM congruence_allocations WHERE stratum = ?", (stratum,)
                    ).fetchone()[0]
                    or 0
                ) + 1
                self._conn.executemany(
                    "INSERT INTO congruence_allocations (stratum, block, condition, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    [(stratum, number, condition, _now()) for condition in block],
                )
                row = self._conn.execute(query, (stratum,)).fetchone()
            self._conn.execute(
                "UPDATE congruence_allocations SET used = 1 WHERE position = ?", (row["position"],)
            )
        return row["condition"]

    def _next_slot(self, arms: tuple[str, ...]) -> sqlite3.Row:
        marks = ",".join("?" for _ in arms)
        query = (
            f"SELECT position, arm, form_order FROM allocations "
            f"WHERE used = 0 AND arm IN ({marks}) ORDER BY position LIMIT 1"
        )
        row = self._conn.execute(query, arms).fetchone()
        if row:
            return row
        block = [(arm, order) for arm in arms for order in FORM_ORDERS]
        self._rng.shuffle(block)
        number = (self._conn.execute("SELECT MAX(block) FROM allocations").fetchone()[0] or 0) + 1
        self._conn.executemany(
            "INSERT INTO allocations (block, arm, form_order, created_at) VALUES (?, ?, ?, ?)",
            [(number, arm, order, _now()) for arm, order in block],
        )
        return self._conn.execute(query, arms).fetchone()

    def _least_used_persona(self, arm: str, persona_ids: list[str]) -> str | None:
        if not persona_ids:
            return None
        counts = {pid: 0 for pid in persona_ids}
        for row in self._conn.execute(
            "SELECT assigned_persona, COUNT(*) AS n FROM participants WHERE arm = ? "
            "AND assigned_persona IS NOT NULL GROUP BY assigned_persona",
            (arm,),
        ):
            if row["assigned_persona"] in counts:
                counts[row["assigned_persona"]] = row["n"]
        fewest = min(counts.values())
        return self._rng.choice(sorted(p for p, n in counts.items() if n == fewest))

    # -- completion ------------------------------------------------------

    def completion_code(self, pid: str) -> str:
        """A code the participant pastes back into the recruiting platform.

        Issued once and stored, so the research team can match it against the
        platform's records without the bot ever holding a platform identity.
        """
        row = self._conn.execute(
            "SELECT completion_code FROM participants WHERE participant_id = ?", (pid,)
        ).fetchone()
        if row and row["completion_code"]:
            return row["completion_code"]
        self.ensure_participant(pid)
        code = secrets.token_hex(4).upper()
        self._conn.execute(
            "UPDATE participants SET completion_code = ? WHERE participant_id = ?", (code, pid)
        )
        self._conn.commit()
        return code

    def withdraw(self, pid: str) -> dict[str, int]:
        """Delete everything belonging to one participant. Returns row counts."""
        sessions = [
            row["session_id"]
            for row in self._conn.execute(
                "SELECT session_id FROM sessions WHERE participant_id = ?", (pid,)
            )
        ]
        counts: dict[str, int] = {}
        with self._conn:
            if sessions:
                marks = ",".join("?" for _ in sessions)
                counts["turns"] = self._conn.execute(
                    f"DELETE FROM turns WHERE session_id IN ({marks})", sessions
                ).rowcount
                counts["debriefs"] = self._conn.execute(
                    f"DELETE FROM debriefs WHERE session_id IN ({marks})", sessions
                ).rowcount
            counts["measures"] = self._conn.execute(
                "DELETE FROM measures WHERE participant_id = ?", (pid,)
            ).rowcount
            counts["events"] = self._conn.execute(
                "DELETE FROM events WHERE participant_id = ?", (pid,)
            ).rowcount
            counts["sessions"] = self._conn.execute(
                "DELETE FROM sessions WHERE participant_id = ?", (pid,)
            ).rowcount
            counts["followups"] = self._conn.execute(
                "DELETE FROM followups WHERE participant_id = ?", (pid,)
            ).rowcount
            counts["participants"] = self._conn.execute(
                "DELETE FROM participants WHERE participant_id = ?", (pid,)
            ).rowcount
        return {k: max(v, 0) for k, v in counts.items()}

    # -- sessions --------------------------------------------------------

    def start_session(self, session_id: str, pid: str, persona_id: str, model: str) -> None:
        self.ensure_participant(pid)
        self._conn.execute(
            "INSERT INTO sessions (session_id, participant_id, persona_id, model, started_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, pid, persona_id, model, _now()),
        )
        self._conn.commit()

    def end_session(self, session_id: str, reason: str) -> None:
        self._conn.execute(
            "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE session_id = ?",
            (_now(), reason, session_id),
        )
        self._conn.commit()

    def completed_persona_ids(self, pid: str) -> set[str]:
        return {
            row["persona_id"]
            for row in self._conn.execute(
                "SELECT DISTINCT persona_id FROM sessions WHERE participant_id = ? "
                "AND ended_at IS NOT NULL",
                (pid,),
            )
        }

    def session_summary(self, pid: str) -> list[SessionRow]:
        return [
            SessionRow(
                session_id=row["session_id"],
                persona_id=row["persona_id"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                end_reason=row["end_reason"],
                turns=row["turns"],
            )
            for row in self._conn.execute(
                "SELECT * FROM sessions WHERE participant_id = ? ORDER BY started_at", (pid,)
            )
        ]

    # -- turns -----------------------------------------------------------

    def add_turn(
        self,
        session_id: str,
        idx: int,
        role: str,
        text: str,
        stage: str | None = None,
        strategies: list[str] | None = None,
        safety_notes: list[str] | None = None,
        signals: dict | None = None,
    ) -> None:
        """Store one turn.

        `signals` belongs on a persona turn: it is the annotation of the
        participant message immediately before it, as the model gave it and
        with the names the rule pass added - the per-turn record the
        turn-level analysis and the annotation-agreement check both need.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO turns (session_id, idx, role, stage, strategies, text, "
                "safety_notes, signals, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    idx,
                    role,
                    stage,
                    json.dumps(strategies or []),
                    text,
                    json.dumps(safety_notes or []),
                    json.dumps(signals) if signals is not None else None,
                    _now(),
                ),
            )
            self._conn.execute(
                "UPDATE sessions SET turns = ? WHERE session_id = ?", (idx, session_id)
            )

    def transcript(self, session_id: str) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY idx, id", (session_id,)
            )
        )

    # -- measures and events ---------------------------------------------

    def add_measure(
        self, pid: str, session_id: str | None, phase: str, instrument: str, item_id: str, response
    ) -> None:
        self._conn.execute(
            "INSERT INTO measures (participant_id, session_id, phase, instrument, item_id, "
            "response, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, session_id, phase, instrument, item_id, json.dumps(response), _now()),
        )
        self._conn.commit()

    def measures_for(self, pid: str, phase: str, instrument: str) -> dict:
        rows = self._conn.execute(
            "SELECT item_id, response FROM measures WHERE participant_id = ? AND phase = ? "
            "AND instrument = ? ORDER BY id",
            (pid, phase, instrument),
        )
        return {row["item_id"]: json.loads(row["response"]) for row in rows}

    def has_measures(self, pid: str, phase: str, instrument: str) -> bool:
        return bool(self.measures_for(pid, phase, instrument))

    def add_event(self, pid: str, session_id: str | None, kind: str, payload: dict | None = None) -> None:
        self._conn.execute(
            "INSERT INTO events (session_id, participant_id, kind, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, pid, kind, json.dumps(payload or {}), _now()),
        )
        self._conn.commit()

    def has_event(self, pid: str, kind: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM events WHERE participant_id = ? AND kind = ? LIMIT 1", (pid, kind)
            ).fetchone()
            is not None
        )

    def event_time(self, pid: str, kind: str) -> datetime | None:
        """When this participant's first event of this kind was recorded."""
        row = self._conn.execute(
            "SELECT created_at FROM events WHERE participant_id = ? AND kind = ? ORDER BY id LIMIT 1",
            (pid, kind),
        ).fetchone()
        return datetime.fromisoformat(row["created_at"]) if row else None

    def events_for_session(self, session_id: str) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY id", (session_id,)
            )
        )

    def save_debrief(self, session_id: str, text: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO debriefs (session_id, text, created_at) VALUES (?, ?, ?)",
            (session_id, text, _now()),
        )
        self._conn.commit()

    # -- follow-up reminders ---------------------------------------------

    def schedule_followup(self, pid: str, chat_id: int, due_at: datetime) -> None:
        """Keep a chat ID until the follow-up reminder is due. Opt-in only."""
        self._conn.execute(
            "INSERT OR REPLACE INTO followups (participant_id, chat_id, due_at, created_at) "
            "VALUES (?, ?, ?, ?)",
            (pid, chat_id, due_at.isoformat(timespec="seconds"), _now()),
        )
        self._conn.commit()

    def due_followups(self, now: datetime | None = None) -> list[tuple[str, int]]:
        """(participant, chat) pairs whose reminder is due and not yet sent."""
        moment = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        return [
            (row["participant_id"], row["chat_id"])
            for row in self._conn.execute(
                "SELECT participant_id, chat_id FROM followups WHERE reminded_at IS NULL "
                "AND chat_id IS NOT NULL AND due_at <= ? ORDER BY due_at",
                (moment,),
            )
        ]

    def mark_reminded(self, pid: str) -> None:
        """Record the reminder as sent and erase the chat ID it needed."""
        self._conn.execute(
            "UPDATE followups SET reminded_at = ?, chat_id = NULL WHERE participant_id = ?",
            (_now(), pid),
        )
        self._conn.commit()

    # -- export ----------------------------------------------------------

    def export(self) -> dict[str, list[dict]]:
        """Whole database as plain dicts, for analysis or archiving.

        The follow-up table is exported without its chat IDs.
        """
        tables = [
            "participants",
            "allocations",
            "congruence_allocations",
            "sessions",
            "turns",
            "measures",
            "events",
            "debriefs",
        ]
        data = {
            table: [dict(row) for row in self._conn.execute(f"SELECT * FROM {table}")]
            for table in tables
        }
        data["followups"] = [
            dict(row)
            for row in self._conn.execute(
                "SELECT participant_id, due_at, reminded_at, created_at FROM followups"
            )
        ]
        return data
