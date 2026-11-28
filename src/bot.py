"""
Demo Telegram bot: classify forwarded or typed posts with TruthGram.

Requires BOT_TOKEN in .env and a trained model (python -m src.train).

Forwards from channels often arrive as photo/video/document messages; the news
text is usually in the caption, not in message.text.

Run:
    python -m src.bot

Requires python-telegram-bot >= 22.4 for Python 3.14 (asyncio event loop fix).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from src.predict import format_prediction, predict_text

if TYPE_CHECKING:
    from telegram import Message

ROOT = Path(__file__).resolve().parent.parent
DISCLAIMER = (
    "\n\n_This is an educational demo, not professional fact-checking. "
    "Verify important claims with sources like HaqCheck or Ethiopia Check._"
)

# Plain text *or* media captions (typical for forwarded channel posts).
INCOMING_CONTENT = filters.TEXT | filters.CAPTION
NON_COMMAND = ~filters.COMMAND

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


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "TruthGram demo bot 🤖\n\n"
        "Send or forward a Telegram post and I will estimate whether it "
        "looks like misinformation (FAKE) or credible news (REAL).\n\n"
        "Forwarded channel posts with photos work — I read the caption.\n"
        "Use /help for more info."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Commands:\n"
        "/start — welcome message\n"
        "/help — this help\n\n"
        "Send plain text, or forward a channel post (including photo/video "
        "posts — I use the caption if present).\n\n"
        "The model uses TF-IDF + ML trained on sample data; "
        "accuracy improves with real labeled Ethiopian channel posts."
        + DISCLAIMER,
        parse_mode="Markdown",
    )


async def classify_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = extract_classifiable_text(update.message)
    if text is None:
        await no_text_content(update, context)
        return

    try:
        label, conf = predict_text(text)
        reply = format_prediction(label, conf) + DISCLAIMER
        await update.message.reply_text(reply, parse_mode="Markdown")
    except FileNotFoundError:
        await update.message.reply_text(
            "Model not found. Train first on the server: python -m src.train"
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        await update.message.reply_text(f"Error: {exc}")


async def no_text_content(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply when the user sends media or stickers without any caption."""
    if not update.message:
        return
    await update.message.reply_text(
        "I need text to analyze.\n\n"
        "• Type or paste the post text, or\n"
        "• Forward a channel message that includes a caption "
        "(many Ethiopian news forwards put the headline in the photo caption).\n\n"
        "Photo-only memes with no caption cannot be scored. Use /help for details."
    )


def build_application(token: str) -> Application:
    """Construct the bot Application and handlers (used by main and tests)."""
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(INCOMING_CONTENT & NON_COMMAND, classify_message))
    app.add_handler(MessageHandler(~INCOMING_CONTENT & NON_COMMAND, no_text_content))
    return app


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("BOT_TOKEN")
    if not token:
        raise SystemExit("Set BOT_TOKEN in .env (from @BotFather).")

    app = build_application(token)
    logger.info("TruthGram bot starting...")
    # run_polling() needs PTB >= 22.4 on Python 3.14+ (creates event loop if missing).
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()