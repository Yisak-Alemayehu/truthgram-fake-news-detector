"""
Helpers for Telegram media albums (message.media_group_id).

Album items arrive as separate updates; we merge text from any item before replying once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from telegram import Message


class _TextCarrier(Protocol):
    text: str | None
    caption: str | None


def album_store_key(chat_id: int, media_group_id: str) -> str:
    """Unique bot_data key for buffering one album in a chat."""
    return f"album:{chat_id}:{media_group_id}"


def text_from_message_list(messages: list[_TextCarrier]) -> str | None:
    """Return the first non-empty text/caption found in album order."""
    from src.bot import extract_classifiable_text

    for message in messages:
        text = extract_classifiable_text(message)  # type: ignore[arg-type]
        if text:
            return text
    return None


def pick_reply_message(messages: list[Message]) -> Message | None:
    """Choose which message to reply on (prefer captioned item, else first)."""
    from src.bot import extract_classifiable_text

    for message in messages:
        if extract_classifiable_text(message):
            return message
    return messages[0] if messages else None


def append_album_part(store: dict[str, Any], message: Message) -> dict[str, Any]:
    """Add one album part to a bot_data bucket."""
    bucket = store.setdefault("messages", [])
    bucket.append(message)
    return store


def album_job_name(store_key: str) -> str:
    return f"flush_{store_key}"