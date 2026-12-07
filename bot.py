"""Entry point for the anti-scam drill bot.

Usage:
    python bot.py           run the bot (long polling)
    python bot.py --check   validate personas and configuration, then exit
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from telegram import BotCommand, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from scamdrill.config import Config, ConfigError
from scamdrill.corpus import Corpus
from scamdrill.handlers import DrillBot
from scamdrill.llm import EngineError, build_engine
from scamdrill.personas import (
    PersonaError,
    PersonaLibrary,
    uncovered_typologies,
    unused_strategies,
)
from scamdrill.storage import Store

LOGGER = logging.getLogger("scamdrill")

# How often due follow-up reminders are looked for.
FOLLOWUP_SWEEP_SECONDS = 3600

COMMANDS = [
    BotCommand("start", "About this drill"),
    BotCommand("consent", "Participation notice"),
    BotCommand("drill", "Continue the study, then practise"),
    BotCommand("scenarios", "List available scenarios"),
    BotCommand("debrief", "End the drill and explain it"),
    BotCommand("questions", "Closing questions (if a drill ended early)"),
    BotCommand("followup", "The follow-up questions, once they open"),
    BotCommand("results", "Your before/after measures"),
    BotCommand("withdraw", "Delete all your data"),
    BotCommand("help", "Show commands"),
]


def load_dotenv_if_present(path: Path = Path(".env")) -> None:
    """Minimal .env loader so a pilot deployment needs no extra dependency."""
    if not path.is_file():
        return
    import os

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def build_application(config: Config, library: PersonaLibrary, store: Store) -> Application:
    engine = build_engine(config)
    bot = DrillBot(config=config, library=library, store=store, engine=engine)

    async def sweep_followups(application: Application) -> None:
        while True:
            try:
                sent = await bot.send_due_followups(application.bot)
                if sent:
                    LOGGER.info("Sent %d follow-up reminder(s)", sent)
            except Exception:  # noqa: BLE001 - keep sweeping
                LOGGER.exception("Follow-up sweep failed")
            await asyncio.sleep(FOLLOWUP_SWEEP_SECONDS)

    async def post_init(application: Application) -> None:
        await application.bot.set_my_commands(COMMANDS)
        if config.followup_days:
            application.create_task(sweep_followups(application))

    application = Application.builder().token(config.telegram_token).post_init(post_init).build()

    application.add_handler(CommandHandler("start", bot.start))
    application.add_handler(CommandHandler("help", bot.help_command))
    application.add_handler(CommandHandler("consent", bot.consent))
    application.add_handler(CommandHandler("agree", bot.agree))
    application.add_handler(CommandHandler("drill", bot.drill))
    application.add_handler(CommandHandler("scenarios", bot.scenarios))
    application.add_handler(CommandHandler("debrief", bot.debrief_command))
    application.add_handler(CommandHandler("questions", bot.post_questions))
    application.add_handler(CommandHandler("followup", bot.followup_command))
    application.add_handler(CommandHandler("results", bot.results))
    application.add_handler(CommandHandler("withdraw", bot.withdraw))

    application.add_handler(
        CallbackQueryHandler(bot.on_survey_answer, pattern=r"^(rec|vig|con|dem|chk)\|")
    )
    application.add_handler(CallbackQueryHandler(bot.on_probe_choice, pattern=r"^prb\|"))
    application.add_handler(CallbackQueryHandler(bot.on_followup_choice, pattern=r"^fu\|"))
    application.add_handler(CallbackQueryHandler(bot.on_reading_done, pattern=r"^read\|"))
    application.add_handler(CallbackQueryHandler(bot.on_scenario_choice, pattern=r"^drill\|"))

    application.add_handler(MessageHandler(filters.COMMAND, bot.unknown_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot.on_message))

    return application


def check_ollama(config: Config) -> list[str]:
    """Report whether the local model is actually reachable and pulled."""
    import json
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"{config.ollama_host}/api/tags", timeout=5) as response:
            models = [m["name"] for m in json.load(response).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        return [
            f"\nOllama is not reachable at {config.ollama_host} ({exc}).",
            "Start it with `ollama serve`, or set SCAMDRILL_PROVIDER=anthropic.",
        ]

    if config.ollama_model in models:
        return [f"\nOllama reachable; {config.ollama_model} is pulled."]
    listing = ", ".join(models) if models else "none"
    return [
        f"\nOllama is reachable but {config.ollama_model!r} is not pulled.",
        f"Available: {listing}",
        f"Pull it with `ollama pull {config.ollama_model}`, "
        "or set SCAMDRILL_OLLAMA_MODEL to one of the above.",
    ]


def check(config: Config, library: PersonaLibrary, corpus: Corpus | None) -> int:
    print(f"Provider:  {config.provider}")
    if config.is_local:
        print(f"Model:     {config.ollama_model} via {config.ollama_host}")
    else:
        print(f"Model:     {config.model} (effort: {config.effort})")
        print(f"Anthropic key: {'set' if config.anthropic_api_key else 'not set in env'}")
    print(f"Database:  {config.database_path}")
    print(f"Max turns: {config.max_turns}")
    print(f"Arms:      {', '.join(config.arms)} (block size {2 * len(config.arms)})")
    print(f"Entry:     {'study link required' if config.require_token else 'open'}")
    print(f"Cases:     {config.case_assignment} assignment")
    print(f"Probe:     {'on' if config.probe else 'off'}")
    print(f"Images:    {'on' if config.images else 'off (phase 2; SCAMDRILL_IMAGES=1 turns them on)'}")
    print(f"Follow-up: {f'{config.followup_days} days after post' if config.followup_days else 'off'}")
    print(f"Contact:   {config.study_contact}")
    print(
        f"Ethics:    {config.ethics_ref}"
        if config.ethics_ref
        else "Ethics:    NOT SET - set SCAMDRILL_ETHICS_REF to the approval reference before fielding"
    )

    if config.is_local:
        for line in check_ollama(config):
            print(line)

    if corpus is None:
        print(
            "\nNo coded corpus loaded. Personas cannot be checked against segment IDs.\n"
            "Run: python tools/ingest_coding.py <Crimewatch Coding.xlsx>"
        )
    else:
        lo, hi = corpus.year_range
        print(f"\nCorpus:    {len(corpus)} coded segments, {lo}-{hi}")

    print(f"\n{len(library)} persona(s) loaded:")
    for persona in library:
        provenance = f"{len(persona.source.segments)} segments" if persona.source.is_annotated else "composite (seed)"
        print(f"  - {persona.id:24} {persona.label:38} [{provenance}]")
        print(f"      {persona.media_ensemble()}")
        if corpus is not None and persona.source.segments:
            span = corpus.span_for(persona.source.segments)
            if span:
                declared = persona.era
                actual = f"{span[0]}-{span[1]}"
                flag = "" if actual in declared else f"   <- declared era: {declared}"
                print(f"      corpus span: {actual}{flag}")

    declared = [(persona.id, image) for persona in library for image in persona.images]
    missing = [f"{pid}/{image.id}" for pid, image in declared if not image.available]
    print(f"\nImages:    {len(declared)} declared, {len(declared) - len(missing)} generated")
    if missing:
        print(f"  not generated (the drill skips them): {', '.join(missing)}")
        print("  Run: python tools/generate_images.py")

    gaps = unused_strategies(library)
    if gaps:
        print(f"\nCodebook strategies not yet enacted by any persona: {', '.join(gaps)}")
    else:
        print("\nAll codebook strategies are enacted by at least one persona.")

    if corpus is not None:
        uncovered = uncovered_typologies(library, corpus)
        if uncovered:
            print("\nCoded typologies with no persona (primary code, segment count):")
            for typology, count in uncovered:
                print(f"  {typology:24} {count}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Anti-scam inoculation drill bot")
    parser.add_argument(
        "--check", action="store_true", help="validate personas and config, then exit"
    )
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    load_dotenv_if_present()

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

    if args.check:
        return check(config, library, corpus)

    if not config.ethics_ref:
        LOGGER.warning(
            "SCAMDRILL_ETHICS_REF is not set: the consent notice shows no ethics "
            "approval. Fine for rehearsal; set it before recruiting participants."
        )
    if config.provider == "anthropic" and not config.anthropic_api_key:
        LOGGER.warning(
            "ANTHROPIC_API_KEY is not set; the SDK will fall back to an "
            "`ant auth login` profile if one exists."
        )

    store = Store(config.database_path)
    try:
        application = build_application(config, library, store)
    except EngineError as exc:
        store.close()
        print(exc, file=sys.stderr)
        return 1
    LOGGER.info(
        "Drill bot starting: %d personas, provider %s (%s), long polling.",
        len(library),
        config.provider,
        config.active_model,
    )
    try:
        application.run_polling(allowed_updates=Update.ALL_TYPES)
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
