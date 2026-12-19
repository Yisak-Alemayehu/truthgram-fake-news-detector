"""
Configurable trusted Telegram channels for TruthGram.

Trusted-source matches are a deterministic rule (not ML). A trusted channel can
still be wrong.

Only a genuine forward (Telegram's ``forward_origin``) short-circuits scoring:
the sender cannot fake it. A link or @mention in the text is just a string that
anyone can paste into a fake post, so it is reported as a note while the ML
model still scores the post.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from telegram import Message, MessageOrigin

# Default includes Tikvah Ethiopia (https://t.me/tikvahethiopia).
DEFAULT_TRUSTED_CHANNELS: tuple[str, ...] = ("tikvahethiopia",)

CHANNEL_DISPLAY_NAMES: dict[str, str] = {
    "tikvahethiopia": "Tikvah Ethiopia",
}

# Telegram usernames: 5–32 chars. t.me / telegram.me / telegram.dog,
# optional /s/ public preview, optional /msg_id
_USER_RE = r"[A-Za-z][A-Za-z0-9_]{4,31}"
_TME_CHANNEL_RE = re.compile(
    rf"(?:https?://)?(?:www\.)?(?:t\.me|telegram\.me|telegram\.dog)"
    rf"/(?:s/)?(?P<user>{_USER_RE})",
    re.IGNORECASE,
)
_AT_MENTION_RE = re.compile(rf"@(?P<user>{_USER_RE})")

# Paths that are not channel usernames on t.me
_TME_RESERVED = frozenset(
    {
        "share",
        "joinchat",
        "addstickers",
        "proxy",
        "socks",
        "setlanguage",
        "c",
        "iv",
        "login",
        "confirmphone",
        "msg",
        "invoice",
        "bg",
    }
)


@dataclass(frozen=True)
class TrustedHit:
    """A match against the configured trusted-channel list."""

    username: str
    display_name: str
    # "forward": verified Telegram forward origin (can override the model).
    # "mention": link / @mention in the text (unverifiable; note only).
    via: str = "forward"

    @property
    def is_verified(self) -> bool:
        return self.via == "forward"

    @property
    def reason_line(self) -> str:
        return f"Source: {self.display_name} (trusted channel)"


def display_name_for(username: str) -> str:
    key = normalize_channel_username(username) or username.lstrip("@").lower()
    if key in CHANNEL_DISPLAY_NAMES:
        return CHANNEL_DISPLAY_NAMES[key]
    # Fallback: readable title from username
    return key.replace("_", " ").title()


def normalize_channel_username(value: str | None) -> str | None:
    """
    Extract a bare channel username from @handles, t.me links, or plain names.

    Returns lowercase username without '@', or None if nothing usable is found.
    """
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None

    tme = _TME_CHANNEL_RE.search(raw)
    if tme:
        user = tme.group("user").lower()
        if user not in _TME_RESERVED:
            return user

    mention = _AT_MENTION_RE.search(raw)
    if mention and (raw.startswith("@") or "://" in raw or "t.me" in raw.lower()):
        return mention.group("user").lower()

    # Plain username (env list entries, scraper channel field)
    cleaned = raw.lstrip("@").strip().strip("/")
    if "/" in cleaned or " " in cleaned or "://" in cleaned:
        # Last chance: take final path segment if it looks like a username
        segment = cleaned.rstrip("/").split("/")[-1]
        if re.fullmatch(_USER_RE, segment, flags=re.IGNORECASE):
            return segment.lower()
        return None
    if re.fullmatch(_USER_RE, cleaned, flags=re.IGNORECASE):
        return cleaned.lower()
    return None


def parse_trusted_channels(env_value: str | None) -> frozenset[str]:
    """Parse comma-separated TRUSTED_CHANNELS (handles, links, or bare names)."""
    if env_value is None or not env_value.strip():
        return frozenset(DEFAULT_TRUSTED_CHANNELS)
    found: list[str] = []
    for part in env_value.split(","):
        username = normalize_channel_username(part)
        if username:
            found.append(username)
    return frozenset(found) if found else frozenset(DEFAULT_TRUSTED_CHANNELS)


def load_trusted_channels(env: dict[str, str] | None = None) -> frozenset[str]:
    """Load TRUSTED_CHANNELS from os.environ (or a provided mapping)."""
    source = env if env is not None else os.environ
    return parse_trusted_channels(source.get("TRUSTED_CHANNELS"))


def is_trusted_channel(
    username: str | None,
    trusted: Iterable[str] | None = None,
) -> bool:
    normalized = normalize_channel_username(username)
    if not normalized:
        return False
    trusted_set = (
        frozenset(u.lower().lstrip("@") for u in trusted)
        if trusted is not None
        else load_trusted_channels()
    )
    return normalized in trusted_set


def extract_channel_usernames_from_text(text: str | None) -> list[str]:
    """Find channel usernames referenced via @handles or t.me / telegram.me links."""
    if not text:
        return []
    seen: set[str] = set()
    ordered: list[str] = []

    for match in _TME_CHANNEL_RE.finditer(text):
        user = match.group("user").lower()
        if user in _TME_RESERVED or user in seen:
            continue
        seen.add(user)
        ordered.append(user)

    for match in _AT_MENTION_RE.finditer(text):
        user = match.group("user").lower()
        if user in seen:
            continue
        seen.add(user)
        ordered.append(user)

    return ordered


def find_trusted_in_text(
    text: str | None,
    trusted: Iterable[str] | None = None,
) -> TrustedHit | None:
    trusted_set = (
        frozenset(u.lower().lstrip("@") for u in trusted)
        if trusted is not None
        else load_trusted_channels()
    )
    for username in extract_channel_usernames_from_text(text):
        if username in trusted_set:
            return TrustedHit(
                username=username,
                display_name=display_name_for(username),
                via="mention",
            )
    return None


def _slice_entity_text(text: str, ent: object) -> str:
    """Best-effort entity text when PTB parse helpers are unavailable (unit tests)."""
    start = int(getattr(ent, "offset", 0) or 0)
    length = int(getattr(ent, "length", 0) or 0)
    # MessageEntity offsets are UTF-16; for ASCII-heavy links a direct slice is fine.
    return text[start : start + length]


def _entity_url_strings(message: Message) -> list[str]:
    """Collect URL / text_link / mention strings from message entities."""
    chunks: list[str] = []

    def collect(body: str | None, entities: tuple | list | None, *, caption: bool) -> None:
        if not body or not entities:
            return
        for ent in entities:
            ent_type = getattr(ent, "type", None)
            if ent_type == "text_link" and getattr(ent, "url", None):
                chunks.append(ent.url)
                continue
            if ent_type in ("url", "mention"):
                try:
                    parsed = (
                        message.parse_caption_entity(ent)
                        if caption
                        else message.parse_entity(ent)
                    )
                except Exception:
                    parsed = _slice_entity_text(body, ent)
                if parsed:
                    chunks.append(parsed)
                continue
            if ent_type == "text_mention":
                user = getattr(ent, "user", None)
                username = getattr(user, "username", None) if user else None
                if username:
                    chunks.append(f"@{username}")

    collect(message.text, message.entities, caption=False)
    collect(message.caption, message.caption_entities, caption=True)
    return chunks


def trusted_hit_from_forward_origin(
    origin: MessageOrigin | None,
    trusted: Iterable[str] | None = None,
) -> TrustedHit | None:
    """Match MessageOriginChannel / MessageOriginChat usernames (PTB >= 20.8)."""
    if origin is None:
        return None

    chat = getattr(origin, "chat", None)
    username = getattr(chat, "username", None) if chat is not None else None
    if not username:
        return None
    if not is_trusted_channel(username, trusted):
        return None
    normalized = normalize_channel_username(username)
    assert normalized is not None
    title = getattr(chat, "title", None)
    display = title.strip() if isinstance(title, str) and title.strip() else display_name_for(normalized)
    return TrustedHit(username=normalized, display_name=display)


def trusted_hit_from_message(
    message: Message | None,
    trusted: Iterable[str] | None = None,
) -> TrustedHit | None:
    """
    Detect a trusted source from forward origin and/or text/caption/entities.

    Forward origin wins and yields a verified hit (``via="forward"``). Links or
    mentions yield an unverified hit (``via="mention"``).
    """
    if message is None:
        return None

    origin = getattr(message, "forward_origin", None)
    hit = trusted_hit_from_forward_origin(origin, trusted)
    if hit:
        return hit

    # Legacy attribute (removed in PTB 21+); kept for defensive compatibility.
    legacy_chat = getattr(message, "forward_from_chat", None)
    legacy_user = getattr(legacy_chat, "username", None) if legacy_chat else None
    if legacy_user and is_trusted_channel(legacy_user, trusted):
        normalized = normalize_channel_username(legacy_user)
        assert normalized is not None
        title = getattr(legacy_chat, "title", None)
        display = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else display_name_for(normalized)
        )
        return TrustedHit(username=normalized, display_name=display)

    body = message.text or message.caption or ""
    entity_bits = " ".join(_entity_url_strings(message))
    combined = f"{body}\n{entity_bits}".strip()
    return find_trusted_in_text(combined, trusted)


def trusted_hit_from_messages(
    messages: Iterable[Message | None],
    trusted: Iterable[str] | None = None,
) -> TrustedHit | None:
    """Best trusted hit across album parts: a verified forward beats a mention."""
    fallback: TrustedHit | None = None
    for message in messages:
        hit = trusted_hit_from_message(message, trusted)
        if hit is None:
            continue
        if hit.is_verified:
            return hit
        fallback = fallback or hit
    return fallback


def format_mention_note(display_name: str) -> str:
    """Note shown when a post only links to / mentions a trusted channel."""
    return (
        f"Note: mentions {display_name}, but a link alone does not prove the post "
        "came from there. Forward the original post to verify the source."
    )


def format_trusted_reply(hit: TrustedHit) -> str:
    """Plain-text bot/CLI reply for a trusted-source override."""
    return "\n".join(
        [
            "✅ REAL (trusted source)",
            "",
            hit.reason_line,
        ]
    )
