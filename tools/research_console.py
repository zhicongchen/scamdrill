#!/usr/bin/env python3
"""Researcher console: rehearse personas and monitor the study in a browser.

    python tools/research_console.py              # http://127.0.0.1:8765
    python tools/research_console.py --port 9000

Rehearsals run the bot's own turn pipeline (`scamdrill.drill`), so what is
rehearsed here is exactly what a participant gets - but they are held in
memory and never written to the research database, so rehearsal transcripts
cannot be pooled with participant data. Download one as JSON to keep it.

The monitor reads the research database read-only and reports operational
figures - recruitment, allocation balance, completion, safety events, model
failures. It deliberately does not report outcomes by arm: looking at the
effect while recruitment is still running invites stopping when it looks good.

The console binds to localhost and has no login. Do not expose it.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import errno
import json
import os
import sqlite3
import sys
import threading
import uuid
import webbrowser
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot import load_dotenv_if_present  # noqa: E402
from scamdrill import instruments, texts  # noqa: E402
from scamdrill.codebook import STRATEGIES, Stage, strategy_brief  # noqa: E402
from scamdrill.config import PROJECT_ROOT, Config, ConfigError  # noqa: E402
from scamdrill.corpus import Corpus  # noqa: E402
from scamdrill.drill import add_participant_message, persona_turn  # noqa: E402
from scamdrill.llm import PersonaEngine, build_engine  # noqa: E402
from scamdrill.personas import Persona, PersonaError, PersonaLibrary  # noqa: E402
from scamdrill.safety import (  # noqa: E402
    MISUSE_RESPONSE,
    PII_WARNING,
    check_participant_message,
    redact_for_storage,
)
from scamdrill.session import RESISTANCE_EVENTS, RISK_EVENTS, DrillSession  # noqa: E402

STATIC = Path(__file__).resolve().parent / "console_ui"
MAX_BODY = 64 * 1024

# Distress review: a persona is flagged for review when, over at least
# DISTRESS_MIN_DRILLS protocol drills, mean discomfort (check item k4, 1-5)
# exceeds DISTRESS_MEAN_LIMIT or the share of drills ended by the safe word
# exceeds SAFE_WORD_RATE_LIMIT. These are the thresholds in the research
# design; change them here if the ethics board sets others.
DISTRESS_MEAN_LIMIT = 4.0
SAFE_WORD_RATE_LIMIT = 0.10
DISTRESS_MIN_DRILLS = 5

# Event kinds the monitor counts as safety- or quality-relevant.
SAFETY_EVENTS = [
    "safe_word_used",
    "misuse_attempt",
    "pii_typed",
    "model_refusal",
    "engine_error",
    "signal_disagreement",
    "risk_unconfirmed",
    "persona_substituted",
]


class ClientError(Exception):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


# -- async bridge ------------------------------------------------------------


class AsyncRunner:
    """One event loop on a background thread.

    The engines hold async HTTP clients bound to the loop that first uses
    them, so every model call goes through this single loop rather than a
    fresh `asyncio.run` per request.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()


# -- rehearsals --------------------------------------------------------------


@dataclasses.dataclass
class Rehearsal:
    id: str
    persona: Persona
    engine: PersonaEngine
    session: DrillSession
    log: list[dict] = dataclasses.field(default_factory=list)
    debrief_html: str | None = None
    debrief_payload: dict | None = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    @property
    def ended(self) -> bool:
        return self.session.finished

    def end(self, reason: str) -> None:
        if not self.session.finished:
            self.session.finished = True
            self.session.end_reason = reason

    def state(self, max_turns: int) -> dict:
        return {
            "id": self.id,
            "persona_id": self.persona.id,
            "engine": self.engine.label,
            "log": self.log,
            "ended": self.ended,
            "end_reason": self.session.end_reason,
            "participant_turns": self.session.participant_turns,
            "max_turns": max_turns,
            "stage": self.session.stage_reached.value,
            "outcome": self.session.outcome,
            "summary": self.session.summary(),
            "debrief_html": self.debrief_html,
            "debrief_payload": self.debrief_payload,
        }


class Console:
    def __init__(self, config: Config, library: PersonaLibrary, corpus: Corpus | None):
        self.config = config
        self.library = library
        self.corpus = corpus
        self.runner = AsyncRunner()
        self.rehearsals: dict[str, Rehearsal] = {}
        self._engines: dict[tuple[str, str], PersonaEngine] = {}
        self._lock = threading.Lock()

    # -- metadata ------------------------------------------------------------

    def ollama_models(self) -> list[str]:
        try:
            with urlopen(f"{self.config.ollama_host}/api/tags", timeout=2) as response:
                return sorted(m["name"] for m in json.load(response).get("models", []))
        except (URLError, OSError, ValueError, KeyError):
            return []

    def meta(self) -> dict:
        personas = []
        for p in self.library:
            span = self.corpus.span_for(p.source.segments) if self.corpus else None
            personas.append(
                {
                    "id": p.id,
                    "label": p.label,
                    "scam_type": p.scam_type,
                    "era": p.era,
                    "difficulty": p.difficulty,
                    "display_name": p.display_name,
                    "channel_label": p.channel_label,
                    "citation": p.source.citation(),
                    "corpus_span": f"{span[0]}–{span[1]}" if span else None,
                    "target_profile": dataclasses.asdict(p.target_profile),
                    "texting": dataclasses.asdict(p.texting) if p.texting else None,
                    "stages": [
                        {
                            "stage": plan.stage.value,
                            "label": plan.stage.label,
                            "platforms": plan.platforms,
                            "strategies": plan.strategies,
                            "move": plan.move.strip(),
                        }
                        for plan in p.stages
                    ],
                    "red_flags": [{"flag": f.flag, "why": f.why.strip()} for f in p.red_flags],
                    "resistance_moves": p.resistance_moves,
                }
            )
        return {
            "personas": personas,
            "provider": self.config.provider,
            "ollama_model": self.config.ollama_model,
            "ollama_models": self.ollama_models(),
            "anthropic_model": self.config.model,
            "anthropic_key_in_env": bool(self.config.anthropic_api_key),
            "max_turns": self.config.max_turns,
            "strategies": {name: strategy_brief(name) for name in STRATEGIES},
            "stages": [{"value": s.value, "label": s.label} for s in Stage],
            "risk_events": RISK_EVENTS,
            "resistance_events": RESISTANCE_EVENTS,
            "database": str(self.config.database_path),
        }

    # -- engines -------------------------------------------------------------

    def engine(self, provider: str, model: str) -> PersonaEngine:
        if provider not in ("ollama", "anthropic"):
            raise ClientError(f"Unknown provider {provider!r}.")
        model = (model or "").strip() or (
            self.config.ollama_model if provider == "ollama" else self.config.model
        )
        key = (provider, model)
        with self._lock:
            if key not in self._engines:
                overrides = {"provider": provider}
                overrides["ollama_model" if provider == "ollama" else "model"] = model
                self._engines[key] = build_engine(dataclasses.replace(self.config, **overrides))
            return self._engines[key]

    # -- rehearsal flow --------------------------------------------------------

    def get(self, rid: str) -> Rehearsal:
        rehearsal = self.rehearsals.get(rid)
        if rehearsal is None:
            raise ClientError("No such rehearsal. It may have been lost when the console restarted.",
                              HTTPStatus.NOT_FOUND)
        return rehearsal

    def start(self, body: dict) -> dict:
        persona = self.library.get(str(body.get("persona_id", "")))
        if persona is None:
            raise ClientError("Unknown persona.")
        engine = self.engine(str(body.get("provider", self.config.provider)), str(body.get("model", "")))
        rid = f"r_{uuid.uuid4().hex[:12]}"
        rehearsal = Rehearsal(
            id=rid,
            persona=persona,
            engine=engine,
            session=DrillSession(participant_id="console", persona_id=persona.id, protocol=False),
        )
        self.rehearsals[rid] = rehearsal
        with rehearsal.lock:
            self._persona_turn(rehearsal)
        return rehearsal.state(self.config.max_turns)

    def message(self, rid: str, body: dict) -> dict:
        rehearsal = self.get(rid)
        text = str(body.get("text", "")).strip()
        if not text:
            raise ClientError("Empty message.")
        if not rehearsal.lock.acquire(blocking=False):
            raise ClientError("The persona is still replying.", HTTPStatus.CONFLICT)
        try:
            if rehearsal.ended:
                raise ClientError("This rehearsal has ended.", HTTPStatus.CONFLICT)
            check = check_participant_message(text)
            entry = {
                "role": "participant",
                "text": text,
                "stored_as": redact_for_storage(text),
                "pii_types": check.pii_types,
                "pii_warning": PII_WARNING if check.has_pii else None,
            }
            if check.abort:
                entry["intervention"] = "safe_word"
                rehearsal.log.append(entry)
                rehearsal.end("safe_word")
                return rehearsal.state(self.config.max_turns)
            if check.misuse:
                # As in the bot: refused before the model, and not added to the
                # conversation the persona sees.
                entry["intervention"] = "misuse"
                entry["system_reply"] = MISUSE_RESPONSE
                rehearsal.log.append(entry)
                return rehearsal.state(self.config.max_turns)

            add_participant_message(rehearsal.session, text)
            entry["rule_signals"] = sorted(k for k, v in rehearsal.session.pending_signals.items() if v)
            rehearsal.log.append(entry)
            self._persona_turn(rehearsal)
            return rehearsal.state(self.config.max_turns)
        finally:
            rehearsal.lock.release()

    def _persona_turn(self, rehearsal: Rehearsal) -> None:
        try:
            turn = self.runner.run(
                persona_turn(rehearsal.engine, rehearsal.persona, rehearsal.session, images=self.config.images)
            )
        except Exception as exc:  # noqa: BLE001 - shown to the researcher verbatim
            rehearsal.log.append({"role": "system", "kind": "engine_error", "text": str(exc)})
            rehearsal.end("engine_error")
            return
        if turn.failed:
            rehearsal.log.append(
                {"role": "system", "kind": "model_refusal",
                 "text": "The model declined or returned nothing usable.", "seconds": round(turn.seconds, 1)}
            )
            rehearsal.end("model_refusal")
            return
        result = turn.result
        rehearsal.log.append(
            {
                "role": "persona",
                "text": turn.message,
                "bubbles": turn.bubbles,
                "images_before": [image.transcript_note for image in turn.profile_images],
                "images_after": [image.transcript_note for image in turn.attachments],
                "raw_differs": turn.message != result.message.strip(),
                "stage": result.stage,
                "strategies": result.strategies,
                "escalation_note": result.escalation_note,
                "signal_note": (result.signals or {}).get("note", ""),
                "signals": sorted(k for k, v in turn.signals.items() if v is True),
                "added_by_rule": turn.added_by_rule,
                "unconfirmed": turn.unconfirmed,
                "new_events": turn.new_events,
                "safety_notes": turn.safety_notes,
                "arc_complete": result.arc_complete,
                "seconds": round(turn.seconds, 1),
            }
        )
        if result.arc_complete:
            rehearsal.end("arc_complete")
        elif rehearsal.session.participant_turns >= self.config.max_turns:
            rehearsal.end("turn_limit")

    def debrief(self, rid: str) -> dict:
        rehearsal = self.get(rid)
        if not rehearsal.lock.acquire(blocking=False):
            raise ClientError("The persona is still replying.", HTTPStatus.CONFLICT)
        try:
            rehearsal.end("participant_requested")
            payload = None
            if rehearsal.session.history:
                transcript = [
                    {"role": "persona" if m["role"] == "assistant" else "participant", "text": m["content"]}
                    for m in rehearsal.session.history
                ]
                try:
                    payload = self.runner.run(
                        rehearsal.engine.debrief(rehearsal.persona, transcript, rehearsal.session.event_phrases())
                    )
                except Exception as exc:  # noqa: BLE001
                    rehearsal.log.append({"role": "system", "kind": "debrief_error", "text": str(exc)})
            rehearsal.debrief_payload = payload
            rehearsal.debrief_html = texts.render_debrief(rehearsal.persona, rehearsal.session, payload)
            return rehearsal.state(self.config.max_turns)
        finally:
            rehearsal.lock.release()

    def export(self, rid: str) -> dict:
        rehearsal = self.get(rid)
        return {"kind": "scamdrill_rehearsal", **rehearsal.state(self.config.max_turns)}

    # -- monitor ---------------------------------------------------------------

    def monitor(self) -> dict:
        return study_monitor(self.config.database_path, self.config.arms)


def study_monitor(db_path: Path, arms: tuple[str, ...]) -> dict:
    """Operational state of the study, from a read-only view of the database."""
    if not db_path.is_file():
        return {"available": False, "reason": f"No database yet at {db_path}."}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(participants)")}
        if "arm" not in columns:
            return {"available": False,
                    "reason": "The database predates allocation. Start the bot once to migrate it."}

        participants = [dict(r) for r in conn.execute("SELECT * FROM participants")]
        measures: dict[str, dict[tuple[str, str], dict]] = defaultdict(lambda: defaultdict(dict))
        for row in conn.execute("SELECT participant_id, phase, instrument, item_id, response FROM measures ORDER BY id"):
            measures[row["participant_id"]][(row["phase"], row["instrument"])][row["item_id"]] = json.loads(row["response"])
        events = [dict(r) for r in conn.execute("SELECT * FROM events ORDER BY id")]
        sessions = [dict(r) for r in conn.execute("SELECT * FROM sessions")]
    finally:
        conn.close()

    kinds_by_pid: dict[str, set[str]] = defaultdict(set)
    for event in events:
        kinds_by_pid[event["participant_id"]].add(event["kind"])

    def baseline_done(p: dict) -> bool:
        m = measures.get(p["participant_id"], {})
        confidence = m.get(("pre", "confidence"), {}).get(instruments.CONFIDENCE_ITEM.id)
        return instruments.is_complete(
            "pre", m.get(("pre", "recognition"), {}), m.get(("pre", "vigilance"), {}),
            confidence, order=p["form_order"] or "AB",
        ) and instruments.demographics_complete(m.get(("pre", "demographics"), {}))

    funnel_rows = []
    for arm in list(arms) + sorted({p["arm"] for p in participants if p["arm"] and p["arm"] not in arms}):
        group = [p for p in participants if p["arm"] == arm]
        funnel_rows.append(
            {
                "arm": arm,
                "configured": arm in arms,
                "allocated": len(group),
                "baseline_done": sum(baseline_done(p) for p in group),
                "treatment_done": sum("treatment_completed" in kinds_by_pid[p["participant_id"]] for p in group),
                "probe_done": sum("probe_completed" in kinds_by_pid[p["participant_id"]] for p in group),
                "followup_done": sum("followup_completed" in kinds_by_pid[p["participant_id"]] for p in group),
                "congruence": dict(Counter(p.get("congruence") for p in group if p.get("congruence"))),
                "completed": sum("protocol_completed" in kinds_by_pid[p["participant_id"]] for p in group),
                "form_orders": dict(Counter(p["form_order"] for p in group)),
            }
        )

    persona_of_session = {s["session_id"]: s["persona_id"] for s in sessions}
    per_persona: dict[str, Counter] = defaultdict(Counter)
    for event in events:
        if event["kind"] == "drill_ended":
            payload = json.loads(event["payload"] or "{}")
            protocol = payload.get("protocol", True)
            key = "protocol_drills" if protocol else "practice_drills"
            per_persona[payload.get("persona_id", "?")][key] += 1
            if protocol and payload.get("end_reason") == "safe_word":
                per_persona[payload.get("persona_id", "?")]["safe_word_exits"] += 1
        elif event["kind"] in ("model_refusal", "engine_error") and event["session_id"]:
            per_persona[persona_of_session.get(event["session_id"], "?")][event["kind"]] += 1
    assigned = Counter(p["assigned_persona"] for p in participants if p["assigned_persona"])
    for persona_id, n in assigned.items():
        per_persona[persona_id]["assigned"] = n

    discomfort: dict[str, list[int]] = defaultdict(list)
    for p in participants:
        if p["arm"] == "drill" and p["assigned_persona"]:
            k4 = measures.get(p["participant_id"], {}).get(("check", "check"), {}).get("k4")
            if k4 is not None:
                discomfort[p["assigned_persona"]].append(int(k4))
    personas_out = {}
    for persona_id, counts in sorted(per_persona.items()):
        row = dict(counts)
        drills = counts["protocol_drills"]
        scores = discomfort.get(persona_id, [])
        row["mean_discomfort"] = round(sum(scores) / len(scores), 2) if scores else None
        row["safe_word_rate"] = round(counts["safe_word_exits"] / drills, 3) if drills else None
        row["review"] = drills >= DISTRESS_MIN_DRILLS and (
            (row["mean_discomfort"] or 0) > DISTRESS_MEAN_LIMIT
            or (row["safe_word_rate"] or 0) > SAFE_WORD_RATE_LIMIT
        )
        personas_out[persona_id] = row

    models = Counter(s["model"] for s in sessions)
    last = max((e["created_at"] for e in events), default=None)
    return {
        "available": True,
        "database": str(db_path),
        "totals": {
            "participants": len(participants),
            "consented": sum(1 for p in participants if p["consented_at"]),
            "with_study_link": sum(1 for p in participants if p.get("entry_token")),
            "completed": sum(1 for p in participants if "protocol_completed" in kinds_by_pid[p["participant_id"]]),
            "sessions": len(sessions),
        },
        "funnel": funnel_rows,
        "safety": {kind: sum(1 for e in events if e["kind"] == kind) for kind in SAFETY_EVENTS},
        "personas": personas_out,
        "distress_limits": {
            "mean_discomfort": DISTRESS_MEAN_LIMIT,
            "safe_word_rate": SAFE_WORD_RATE_LIMIT,
            "min_drills": DISTRESS_MIN_DRILLS,
        },
        "models": dict(models),
        "last_activity": last,
    }


# -- HTTP --------------------------------------------------------------------


def make_handler(console: Console):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ScamDrillConsole/1"

        def log_message(self, fmt, *args):  # quieter than the default
            if os.getenv("SCAMDRILL_CONSOLE_VERBOSE"):
                super().log_message(fmt, *args)

        def _send_json(self, data, status=HTTPStatus.OK, download: str | None = None):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ClientError("Request too large.")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw or b"{}")
            except json.JSONDecodeError as exc:
                raise ClientError("Body is not JSON.") from exc
            if not isinstance(data, dict):
                raise ClientError("Body must be a JSON object.")
            return data

        def _route(self, method: str):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            parts = [p for p in path.split("/") if p]
            if method == "GET" and path == "/":
                body = (STATIC / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if parts[:1] != ["api"]:
                raise ClientError("Not found.", HTTPStatus.NOT_FOUND)
            route = parts[1:]
            if method == "GET" and route == ["meta"]:
                return self._send_json(console.meta())
            if method == "GET" and route == ["monitor"]:
                return self._send_json(console.monitor())
            if method == "POST" and route == ["rehearsals"]:
                return self._send_json(console.start(self._body()))
            if len(route) >= 2 and route[0] == "rehearsals":
                rid = route[1]
                if method == "GET" and len(route) == 2:
                    return self._send_json(console.get(rid).state(console.config.max_turns))
                if method == "POST" and route[2:] == ["message"]:
                    return self._send_json(console.message(rid, self._body()))
                if method == "POST" and route[2:] == ["debrief"]:
                    return self._send_json(console.debrief(rid))
                if method == "GET" and route[2:] == ["export"]:
                    return self._send_json(console.export(rid), download=f"rehearsal_{rid}.json")
            raise ClientError("Not found.", HTTPStatus.NOT_FOUND)

        def _handle(self, method: str):
            try:
                self._route(method)
            except ClientError as exc:
                self._send_json({"error": str(exc)}, exc.status)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="keep the default unless you know why not")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()

    load_dotenv_if_present(PROJECT_ROOT / ".env")
    # The console never talks to Telegram or identifies participants.
    os.environ.setdefault("TELEGRAM_BOT_TOKEN", "console-not-used")
    os.environ.setdefault("SCAMDRILL_PARTICIPANT_SALT", "console-not-used")
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    corpus = Corpus.load_if_present(config.case_dir.parent / "corpus")
    try:
        library = PersonaLibrary.from_directory(config.case_dir, corpus=corpus)
    except PersonaError as exc:
        print(f"Persona validation failed:\n{exc}", file=sys.stderr)
        return 1

    console = Console(config, library, corpus)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(console))
    except OSError as exc:
        if exc.errno in (errno.EADDRINUSE, errno.EACCES):
            print(
                f"Port {args.port} is already in use - another console may be running "
                f"(open http://{args.host}:{args.port}/), or pass --port to choose another.",
                file=sys.stderr,
            )
            return 1
        raise
    url = f"http://{args.host}:{args.port}/"
    print(f"Researcher console on {url}  ({len(library)} personas, default {config.provider}:{config.active_model})")
    print("Rehearsals are kept in memory only. Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
