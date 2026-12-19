"""Tests for trusted-channel detection and overrides."""

from types import SimpleNamespace

import pytest

from src.predict import analyze_text, format_prediction_with_reasoning
from src.trusted_sources import (
    DEFAULT_TRUSTED_CHANNELS,
    TrustedHit,
    extract_channel_usernames_from_text,
    find_trusted_in_text,
    format_trusted_reply,
    is_trusted_channel,
    load_trusted_channels,
    normalize_channel_username,
    parse_trusted_channels,
    trusted_hit_from_forward_origin,
    trusted_hit_from_message,
    trusted_hit_from_messages,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("tikvahethiopia", "tikvahethiopia"),
        ("@TikvahEthiopia", "tikvahethiopia"),
        ("https://t.me/tikvahethiopia", "tikvahethiopia"),
        ("https://t.me/tikvahethiopia/12345", "tikvahethiopia"),
        ("t.me/tikvahethiopia", "tikvahethiopia"),
        ("https://telegram.me/tikvahethiopia", "tikvahethiopia"),
        ("https://t.me/s/tikvahethiopia/99", "tikvahethiopia"),
        ("  @tikvahethiopia  ", "tikvahethiopia"),
        ("", None),
        (None, None),
        ("https://t.me/share/url?url=x", None),
    ],
)
def test_normalize_channel_username(raw, expected):
    assert normalize_channel_username(raw) == expected


def test_default_trusted_includes_tikvah():
    assert "tikvahethiopia" in DEFAULT_TRUSTED_CHANNELS
    assert parse_trusted_channels(None) == frozenset({"tikvahethiopia"})
    assert parse_trusted_channels("") == frozenset({"tikvahethiopia"})
    assert parse_trusted_channels("   ") == frozenset({"tikvahethiopia"})


def test_parse_trusted_channels_custom(monkeypatch):
    monkeypatch.delenv("TRUSTED_CHANNELS", raising=False)
    parsed = parse_trusted_channels("@AlphaNews, https://t.me/BetaNews/1, gamma_et")
    assert parsed == frozenset({"alphanews", "betanews", "gamma_et"})
    assert load_trusted_channels(
        {"TRUSTED_CHANNELS": "OneChannel,TwoChannel"}
    ) == frozenset({"onechannel", "twochannel"})


def test_is_trusted_channel_case_insensitive():
    assert is_trusted_channel("TikvahEthiopia", trusted=["tikvahethiopia"])
    assert is_trusted_channel("@tikvahethiopia", trusted=["tikvahethiopia"])
    assert not is_trusted_channel("randomchannel", trusted=["tikvahethiopia"])


@pytest.mark.parametrize(
    "text,expected_user",
    [
        ("see https://t.me/tikvahethiopia/12345 for more", "tikvahethiopia"),
        ("mirror: t.me/s/tikvahethiopia/1", "tikvahethiopia"),
        ("credit @tikvahethiopia today", "tikvahethiopia"),
        ("https://telegram.me/tikvahethiopia", "tikvahethiopia"),
        ("no channel here", None),
    ],
)
def test_find_trusted_in_text(text, expected_user):
    hit = find_trusted_in_text(text, trusted=["tikvahethiopia"])
    if expected_user is None:
        assert hit is None
    else:
        assert hit is not None
        assert hit.username == expected_user
        assert "Tikvah" in hit.display_name
        assert "trusted channel" in hit.reason_line


def test_extract_usernames_ordered_unique():
    text = "@tikvahethiopia and https://t.me/tikvahethiopia/9 plus @other"
    assert extract_channel_usernames_from_text(text) == [
        "tikvahethiopia",
        "other",
    ]


def test_forward_origin_channel_trusted():
    origin = SimpleNamespace(
        chat=SimpleNamespace(username="TikvahEthiopia", title="Tikvah Ethiopia")
    )
    hit = trusted_hit_from_forward_origin(origin, trusted=["tikvahethiopia"])
    assert hit == TrustedHit(username="tikvahethiopia", display_name="Tikvah Ethiopia")


def test_forward_origin_untrusted():
    origin = SimpleNamespace(chat=SimpleNamespace(username="randomnews", title="Rand"))
    assert trusted_hit_from_forward_origin(origin, trusted=["tikvahethiopia"]) is None


def test_trusted_hit_from_message_forward_and_link():
    fwd = SimpleNamespace(
        forward_origin=SimpleNamespace(
            chat=SimpleNamespace(username="tikvahethiopia", title="Tikvah Ethiopia")
        ),
        forward_from_chat=None,
        text=None,
        caption=None,
        entities=None,
        caption_entities=None,
    )
    fwd_hit = trusted_hit_from_message(fwd, trusted=["tikvahethiopia"])
    assert fwd_hit.username == "tikvahethiopia"
    assert fwd_hit.is_verified

    linked = SimpleNamespace(
        forward_origin=None,
        forward_from_chat=None,
        text="Read https://t.me/tikvahethiopia/42",
        caption=None,
        entities=None,
        caption_entities=None,
    )
    link_hit = trusted_hit_from_message(linked, trusted=["tikvahethiopia"])
    assert link_hit is not None
    assert link_hit.via == "mention"
    assert not link_hit.is_verified


def test_trusted_hit_from_message_text_link_entity():
    ent = SimpleNamespace(type="text_link", url="https://t.me/tikvahethiopia/7")
    msg = SimpleNamespace(
        forward_origin=None,
        forward_from_chat=None,
        text="official report",
        caption=None,
        entities=(ent,),
        caption_entities=None,
    )
    hit = trusted_hit_from_message(msg, trusted=["tikvahethiopia"])
    assert hit is not None
    assert hit.username == "tikvahethiopia"


def test_trusted_hit_from_messages_album():
    empty = SimpleNamespace(
        forward_origin=None,
        forward_from_chat=None,
        text=None,
        caption=None,
        entities=None,
        caption_entities=None,
    )
    with_fwd = SimpleNamespace(
        forward_origin=SimpleNamespace(
            chat=SimpleNamespace(username="tikvahethiopia", title="Tikvah Ethiopia")
        ),
        forward_from_chat=None,
        text=None,
        caption="album caption",
        entities=None,
        caption_entities=None,
    )
    hit = trusted_hit_from_messages([empty, with_fwd], trusted=["tikvahethiopia"])
    assert hit is not None
    assert hit.display_name == "Tikvah Ethiopia"


def test_format_trusted_reply():
    hit = TrustedHit(username="tikvahethiopia", display_name="Tikvah Ethiopia")
    text = format_trusted_reply(hit)
    assert text.startswith("✅ REAL (trusted source)")
    assert "Source: Tikvah Ethiopia (trusted channel)" in text


def _ensure_model():
    from pathlib import Path

    from src.train import train

    model = Path(__file__).resolve().parent.parent / "models" / "truthgram_model.joblib"
    if not model.exists():
        train()


def test_analyze_text_verified_forward_skips_model(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("model should not load for verified trusted forwards")

    monkeypatch.setattr("src.predict.load_model", boom)
    hit = TrustedHit(username="tikvahethiopia", display_name="Tikvah Ethiopia")
    result = analyze_text("Statement from the ministry today.", trusted_hit=hit)
    assert result.label == "real"
    assert result.confidence == 1.0
    assert result.trusted_source == "Tikvah Ethiopia"
    assert result.explainable is False
    formatted = format_prediction_with_reasoning(result)
    assert "trusted source" in formatted.lower()
    assert "Words pushing toward" not in formatted


def test_analyze_text_trusted_link_does_not_override_model():
    """A fake post cannot buy a REAL verdict by pasting a trusted channel link."""
    _ensure_model()
    fake_post = (
        "SHOCKING!!! Secret leak they don't want you to know about the currency "
        "policy — share before it's deleted!!! https://t.me/tikvahethiopia/100"
    )
    result = analyze_text(fake_post)
    assert result.trusted_source is None
    assert result.mentioned_source == "Tikvah Ethiopia"
    assert result.confidence < 1.0 or result.label != "real"
    formatted = format_prediction_with_reasoning(result)
    assert "REAL (trusted source)" not in formatted
    assert "a link alone does not prove" in formatted


def test_analyze_text_mention_hit_passed_in_still_uses_model():
    _ensure_model()
    hit = TrustedHit(username="tikvahethiopia", display_name="Tikvah Ethiopia", via="mention")
    result = analyze_text("@tikvahethiopia reports an update", trusted_hit=hit)
    assert result.trusted_source is None
    assert result.mentioned_source == "Tikvah Ethiopia"


def test_trusted_hit_from_messages_prefers_forward_over_mention():
    linked = SimpleNamespace(
        forward_origin=None,
        forward_from_chat=None,
        text="see t.me/tikvahethiopia",
        caption=None,
        entities=None,
        caption_entities=None,
    )
    fwd = SimpleNamespace(
        forward_origin=SimpleNamespace(
            chat=SimpleNamespace(username="tikvahethiopia", title="Tikvah Ethiopia")
        ),
        forward_from_chat=None,
        text=None,
        caption=None,
        entities=None,
        caption_entities=None,
    )
    hit = trusted_hit_from_messages([linked, fwd], trusted=["tikvahethiopia"])
    assert hit is not None and hit.is_verified


def test_analyze_text_non_trusted_still_uses_model():
    # Requires trained model from other tests / module fixture in test_predict
    from pathlib import Path

    from src.train import train

    model = Path(__file__).resolve().parent.parent / "models" / "truthgram_model.joblib"
    if not model.exists():
        train()
    result = analyze_text(
        "According to officials, the ministry published an update citing verified statistics."
    )
    assert result.trusted_source is None
    assert result.label in ("fake", "real", "unknown")
