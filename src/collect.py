"""
Telethon-based scraper for recent posts from public Ethiopian Telegram channels.

Outputs CSV files under data/raw/ with columns:
text, date, channel, views, message_id, label

``label`` is prefilled as ``real`` when the scraped channel is listed in
TRUSTED_CHANNELS (default includes tikvahethiopia); otherwise left empty.

Requires API_ID and API_HASH in .env (from https://my.telegram.org/apps).
First run prompts for phone login and creates a local .session file (gitignored).
"""

from __future__ import annotations

import argparse
import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.types import Message

from src.trusted_sources import is_trusted_channel, normalize_channel_username

# Project root = parent of src/
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def _parse_channels(env_value: str | None) -> list[str]:
    if not env_value:
        return []
    out: list[str] = []
    for part in env_value.split(","):
        username = normalize_channel_username(part) or part.strip().lstrip("@")
        if username:
            out.append(username)
    return out


def _label_for_channel(channel: str) -> str:
    """Prefill `real` for TRUSTED_CHANNELS so labeling/training can use the scrape."""
    return "real" if is_trusted_channel(channel) else ""


async def scrape_channel(
    client: TelegramClient,
    channel: str,
    limit: int,
) -> list[dict]:
    """Fetch up to `limit` recent text messages from a public channel username."""
    rows: list[dict] = []
    entity = await client.get_entity(channel)
    auto_label = _label_for_channel(channel)
    async for message in client.iter_messages(entity, limit=limit):
        if not isinstance(message, Message) or not message.message:
            continue
        text = message.message.strip()
        if len(text) < 10:
            continue
        dt = message.date
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        rows.append(
            {
                "text": text,
                "date": dt.isoformat(),
                "channel": channel,
                "views": getattr(message, "views", None) or 0,
                "message_id": message.id,
                "label": auto_label,
            }
        )
    return rows


async def run_scraper(
    channels: list[str],
    limit_per_channel: int,
    session_name: str,
    api_id: int,
    api_hash: str,
) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session_path = str(ROOT / session_name)

    async with TelegramClient(session_path, api_id, api_hash) as client:
        for channel in channels:
            print(f"Scraping @{channel} (up to {limit_per_channel} messages)...")
            try:
                rows = await scrape_channel(client, channel, limit_per_channel)
            except Exception as exc:
                print(f"  Failed for {channel}: {exc}")
                continue
            if not rows:
                print(f"  No messages collected for {channel}.")
                continue
            safe_name = channel.replace("/", "_")
            out_path = RAW_DIR / f"{safe_name}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"  Wrote {len(rows)} rows to {out_path}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Scrape public Telegram channels to CSV")
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Max messages per channel (default: 100)",
    )
    parser.add_argument(
        "--channels",
        type=str,
        default=None,
        help="Comma-separated channel usernames (overrides TELEGRAM_CHANNELS)",
    )
    args = parser.parse_args()

    api_id = os.getenv("API_ID")
    api_hash = os.getenv("API_HASH")
    if not api_id or not api_hash:
        raise SystemExit(
            "Set API_ID and API_HASH in .env — see .env.example and README."
        )

    channels = _parse_channels(args.channels or os.getenv("TELEGRAM_CHANNELS"))
    if not channels:
        raise SystemExit(
            "No channels configured. Set TELEGRAM_CHANNELS in .env or use --channels."
        )

    asyncio.run(
        run_scraper(
            channels=channels,
            limit_per_channel=args.limit,
            session_name="truthgram_scraper",
            api_id=int(api_id),
            api_hash=api_hash,
        )
    )


if __name__ == "__main__":
    main()