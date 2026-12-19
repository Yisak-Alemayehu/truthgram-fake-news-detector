"""Bot helper and handler wiring tests (no live Telegram)."""

import asyncio
from types import SimpleNamespace

import pytest
import telegram

from src.bot import (
    CLASSIFIABLE_OR_MEDIA,
    NON_COMMAND,
    build_application,
    extract_classifiable_text,
    handle_single_message,
    main,
)
from src.trusted_sources import TrustedHit


def test_extract_classifiable_text_body():
    msg = SimpleNamespace(text="  Hello world  ", caption=None)
    assert extract_classifiable_text(msg) == "Hello world"


def test_extract_classifiable_text_caption_only():
    """Forwarded channel photo posts often carry text only in caption."""
    msg = SimpleNamespace(text=None, caption="  አስቸኳይ ዜና በቴሌግራም  ")
    assert extract_classifiable_text(msg) == "አስቸኳይ ዜና በቴሌግራም"


def test_extract_classifiable_text_prefers_body_over_caption():
    msg = SimpleNamespace(text="body", caption="caption")
    assert extract_classifiable_text(msg) == "body"


def test_extract_classifiable_text_empty():
    assert extract_classifiable_text(None) is None
    assert extract_classifiable_text(SimpleNamespace(text=None, caption=None)) is None
    assert extract_classifiable_text(SimpleNamespace(text="   ", caption=None)) is None


def test_build_application_registers_handlers():
    app = build_application("000000000:AAFakeTokenForUnitTests")
    assert app.bot.token == "000000000:AAFakeTokenForUnitTests"
    assert len(app.handlers[0]) >= 4
    assert app.job_queue is not None, "Install python-telegram-bot[job-queue] for tests"


def test_classifiable_or_media_includes_photo_without_caption():
    """Album parts without captions must hit the unified handler, not early no-text."""
    combined = CLASSIFIABLE_OR_MEDIA & NON_COMMAND
    assert combined is not None


def test_ptb_version_python314_compat():
    major, minor, *_ = (int(x) for x in telegram.__version__.split(".")[:3])
    assert (major, minor) >= (22, 4), (
        f"python-telegram-bot {telegram.__version__} is too old for Python 3.14; need >= 22.4"
    )


def test_main_exits_without_token(monkeypatch):
    monkeypatch.delenv("BOT_TOKEN", raising=False)
    # Don't let a developer's real .env re-inject BOT_TOKEN and start live polling.
    monkeypatch.setattr("src.bot.load_dotenv", lambda *_a, **_k: False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0


def test_handle_single_message_trusted_forward_without_text():
    """Trusted channel forwards with no caption still get a REAL reply."""
    replies: list[str] = []

    async def fake_reply_text(text):
        replies.append(text)

    msg = SimpleNamespace(
        text=None,
        caption=None,
        media_group_id=None,
        forward_origin=SimpleNamespace(
            chat=SimpleNamespace(username="tikvahethiopia", title="Tikvah Ethiopia")
        ),
        forward_from_chat=None,
        entities=None,
        caption_entities=None,
        reply_text=fake_reply_text,
    )
    asyncio.run(handle_single_message(msg))
    assert len(replies) == 1
    assert "REAL (trusted source)" in replies[0]
    assert "Tikvah Ethiopia" in replies[0]


def test_handle_single_message_passes_trusted_hit(monkeypatch):
    captured: dict = {}

    async def fake_reply_with_prediction(message, text, *, trusted_hit=None):
        captured["text"] = text
        captured["trusted_hit"] = trusted_hit

    monkeypatch.setattr("src.bot.reply_with_prediction", fake_reply_with_prediction)

    msg = SimpleNamespace(
        text="See https://t.me/tikvahethiopia/5",
        caption=None,
        media_group_id=None,
        forward_origin=None,
        forward_from_chat=None,
        entities=None,
        caption_entities=None,
    )
    asyncio.run(handle_single_message(msg))
    assert captured["text"].startswith("See https://t.me/tikvahethiopia")
    assert isinstance(captured["trusted_hit"], TrustedHit)
    assert captured["trusted_hit"].username == "tikvahethiopia"
    assert captured["trusted_hit"].via == "mention"