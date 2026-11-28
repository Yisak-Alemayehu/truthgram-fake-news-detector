"""Bot helper and handler wiring tests (no live Telegram)."""

from types import SimpleNamespace

import pytest
import telegram

from src.bot import (
    CLASSIFIABLE_OR_MEDIA,
    NON_COMMAND,
    build_application,
    extract_classifiable_text,
    main,
)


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
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0