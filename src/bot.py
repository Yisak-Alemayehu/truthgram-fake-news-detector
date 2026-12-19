"""
Demo Telegram bot: classify forwarded or typed posts with TruthGram.

Requires BOT_TOKEN in .env and a trained model (python -m src.train).

Forwards from channels often arrive as photo/video albums; only one item may have
the caption. We buffer items sharing media_group_id briefly, then reply once.

Run:
    python -m src.bot

Requires python-telegram-bot[job-queue] >= 22.4 (Python 3.14 asyncio fix).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from src.media_groups import (
    album_job_name,
    album_store_key,
    append_album_part,
    pick_reply_message,
    text_from_message_list,
)
from src.predict import analyze_text, format_prediction_with_reasoning
from src.trusted_sources import TrustedHit, format_trusted_reply, trusted_hit_from_messages

if TYPE_CHECKING:
    from telegram import Message

ROOT = Path(__file__).resolve().parent.parent

NON_COMMAND = ~filters.COMMAND

# Text, captions, and bare media (caption-less album parts must not trigger early errors).
CLASSIFIABLE_OR_MEDIA = (
    filters.TEXT
    | filters.CAPTION
    | filters.PHOTO
    | filters.VIDEO
    | filters.Document.ALL
    | filters.ANIMATION
)

ALBUM_FLUSH_DELAY = 1.5  # seconds; album items usually arrive within ~1s

NO_TEXT_REPLY = (
    "I need text to analyze.\n\n"
    "• Type or paste the post text, or\n"
    "• Forward a channel message that includes a caption "
    "(many Ethiopian news forwards put the headline on one photo in an album).\n\n"
    "Photo-only memes with no caption cannot be scored. Use /help for details."
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def extract_classifiable_text(message: Message | None) -> str | None:
    """
    Return stripped post text from a message body or media caption.

    Channel forwards often use caption-only messages; both are supported.
    """
    if message is None:
        return None
    raw = message.text or message.caption
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


async def reply_trusted(message: Message, hit: TrustedHit) -> None:
    await message.reply_text(format_trusted_reply(hit))


async def reply_with_prediction(
    message: Message,
    text: str,
    *,
    trusted_hit: TrustedHit | None = None,
) -> None:
    try:
        result = analyze_text(text, trusted_hit=trusted_hit)
        reply = format_prediction_with_reasoning(result)
        await message.reply_text(reply)
    except FileNotFoundError:
        await message.reply_text(
            "Model not found. Train first on the server: python -m src.train"
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        await message.reply_text(f"Error: {exc}")


async def reply_no_text(message: Message) -> None:
    await message.reply_text(NO_TEXT_REPLY)


async def handle_single_message(message: Message) -> None:
    """Immediate path when media_group_id is absent."""
    trusted = trusted_hit_from_messages([message])
    text = extract_classifiable_text(message)
    if trusted and trusted.is_verified and not text:
        # Forwarded trusted media with no caption still counts as trusted.
        await reply_trusted(message, trusted)
        return
    if text:
        await reply_with_prediction(message, text, trusted_hit=trusted)
    else:
        await reply_no_text(message)


async def flush_media_group(context: ContextTypes.DEFAULT_TYPE) -> None:
    """JobQueue callback: one reply per buffered album."""
    store_key = context.job.data["store_key"]
    entry = context.application.bot_data.pop(store_key, None)
    if not entry:
        return

    messages: list[Message] = entry.get("messages", [])
    if not messages:
        return

    reply_target = pick_reply_message(messages)
    if reply_target is None:
        return

    trusted = trusted_hit_from_messages(messages)
    text = text_from_message_list(messages)
    if trusted and trusted.is_verified and not text:
        await reply_trusted(reply_target, trusted)
        return
    if text:
        await reply_with_prediction(reply_target, text, trusted_hit=trusted)
    else:
        await reply_no_text(reply_target)


def schedule_album_flush(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    message: Message,
) -> None:
    """Buffer this album part and debounce a single flush job."""
    if context.job_queue is None:
        logger.warning("JobQueue missing; album part handled in isolation.")
        return

    chat_id = message.chat_id
    group_id = message.media_group_id
    assert group_id is not None

    store_key = album_store_key(chat_id, group_id)
    bucket = context.application.bot_data.setdefault(store_key, {})
    append_album_part(bucket, message)

    job_name = album_job_name(store_key)
    for job in context.job_queue.get_jobs_by_name(job_name):
        job.schedule_removal()

    context.job_queue.run_once(
        flush_media_group,
        when=ALBUM_FLUSH_DELAY,
        data={"store_key": store_key},
        name=job_name,
        chat_id=chat_id,
    )


async def handle_user_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message:
        return

    if message.media_group_id is None:
        await handle_single_message(message)
        return

    schedule_album_flush(update, context, message)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "TruthGram demo bot 🤖\n\n"
        "Send or forward a Telegram post and I will estimate whether it "
        "looks like misinformation (FAKE) or credible news (REAL).\n\n"
        "Forwarded albums (multi-photo posts) are handled as one item — "
        "I read the caption from whichever photo has it.\n"
        "Use /help for more info."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Commands:\n"
        "/start — welcome message\n"
        "/help — this help\n\n"
        "Send plain text, or forward a channel post (single or multi-photo album).\n"
        "For albums, only the photo that has a caption is used for scoring.\n\n"
        "Forwards or links from TRUSTED_CHANNELS (default: Tikvah Ethiopia) "
        "are marked REAL by rule — that override is not the ML model.\n\n"
        "The model uses TF-IDF + ML trained on sample data; "
        "accuracy improves with real labeled Ethiopian channel posts.",
    )


async def no_text_content(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stickers and other non-media messages without text."""
    if update.message:
        await reply_no_text(update.message)


def build_application(token: str) -> Application:
    """Construct the bot Application and handlers (used by main and tests)."""
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(CLASSIFIABLE_OR_MEDIA & NON_COMMAND, handle_user_message))
    app.add_handler(MessageHandler(~CLASSIFIABLE_OR_MEDIA & NON_COMMAND, no_text_content))
    return app


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("BOT_TOKEN")
    if not token:
        raise SystemExit("Set BOT_TOKEN in .env (from @BotFather).")

    app = build_application(token)
    if app.job_queue is None:
        raise SystemExit(
            "JobQueue is required for photo albums. Install: "
            "pip install 'python-telegram-bot[job-queue]>=22.4'"
        )

    logger.info("TruthGram bot starting...")
    # run_polling() needs PTB >= 22.4 on Python 3.14+ (creates event loop if missing).
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()