"""
Demo Telegram bot: classify forwarded or typed posts with TruthGram.

Requires BOT_TOKEN in .env and a trained model (python -m src.train).

Run:
    python -m src.bot
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from src.predict import format_prediction, predict_text

ROOT = Path(__file__).resolve().parent.parent
DISCLAIMER = (
    "\n\n_This is an educational demo, not professional fact-checking. "
    "Verify important claims with sources like HaqCheck or Ethiopia Check._"
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "TruthGram demo bot 🤖\n\n"
        "Send or forward a Telegram post and I will estimate whether it "
        "looks like misinformation (FAKE) or credible news (REAL).\n\n"
        "Use /help for more info."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Commands:\n"
        "/start — welcome message\n"
        "/help — this help\n\n"
        "Forward any channel post or paste text. "
        "The model uses TF-IDF + ML trained on sample data; "
        "accuracy improves with real labeled Ethiopian channel posts."
        + DISCLAIMER,
        parse_mode="Markdown",
    )


async def classify_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = update.message.text or update.message.caption
    if not text or not text.strip():
        await update.message.reply_text("Please send text or a message with a caption.")
        return

    try:
        label, conf = predict_text(text.strip())
        reply = format_prediction(label, conf) + DISCLAIMER
        await update.message.reply_text(reply, parse_mode="Markdown")
    except FileNotFoundError:
        await update.message.reply_text(
            "Model not found. Train first on the server: python -m src.train"
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        await update.message.reply_text(f"Error: {exc}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("BOT_TOKEN")
    if not token:
        raise SystemExit("Set BOT_TOKEN in .env (from @BotFather).")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, classify_message))

    logger.info("TruthGram bot starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()