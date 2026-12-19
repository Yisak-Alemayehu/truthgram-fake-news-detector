"""Tests for HaqCheck rating/claim extraction (no network)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import collect_haqcheck as hc  # noqa: E402


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("Rating: ❌ False — AI-generated Disinformation", "False"),
        ("Therefore, HaqCheck rated the claim False due to its use of a manipulated image.", "False"),
        ("HaqCheck rated the image in the Facebook post ALTERED.", "Altered"),
        ("HaqCheck inspected the post and rendered it misleading .", "Misleading"),
        ("HaqCheck rated the claim False Context.", "Misleading"),
        ("HaqCheck has interrogated the post and rated it as partly true.", "Partly False"),
        ("HaqCheck analyzed the link and classified the post as Scam .", "Scam"),
        ("Therefore, HaqCheck rated the claim as True .", "True"),
        ("HaqCheck has rendered the post as SATIRE.", "Satire"),
        ("ስለዚህ ሀቅቼክ የፌስቡክ ፖስቱን አጣርቶ አሳሳች ብሎታል።", "Misleading"),
        ("ይህም በመሆኑ ሀቅቼክ ምስሉን አጣርቶ ሀሰት ብሎታል።", "False"),
    ],
)
def test_extract_rating(sentence, expected):
    rating, evidence = hc.extract_rating(["Some background paragraph.", sentence])
    assert rating == expected
    assert evidence


def test_advice_sentences_are_not_verdicts():
    paras = ["HaqCheck recommends media outlets be careful and accurate while reporting."]
    assert hc.extract_rating(paras) == ("", "")


def test_no_rating_returns_blank():
    assert hc.extract_rating(["The video was shared widely.", "It has 2,000 views."]) == ("", "")


def test_claim_text_prefers_quote():
    paras = [
        'A Facebook page posted: “The government has banned all imports of fuel starting tomorrow morning”',
        "HaqCheck contacted the ministry.",
    ]
    text, source = hc.extract_claim_text(paras)
    assert source == "quote"
    assert text.startswith("The government has banned")


def test_claim_text_falls_back_to_lead():
    paras = ["A TikTok account with many followers shared a video claiming a new visa rule exists."]
    text, source = hc.extract_claim_text(paras)
    assert source == "lead"


def _post(title, body, cats=(1,), tags=()):
    return {
        "id": 1,
        "date": "2025-01-01T00:00:00",
        "link": "https://haqcheck.org/x/",
        "title": {"rendered": title},
        "content": {"rendered": body},
        "categories": list(cats),
        "tags": list(tags),
    }


def test_build_rows_maps_labels_and_skips_roundups():
    body = (
        '<p>A post claimed “Ethiopia will print its own currency starting next month in Addis”.</p>'
        "<p>Therefore, HaqCheck rated the claim False.</p>"
    )
    posts = [
        _post("Is Ethiopia printing money?", body),
        _post("August: Disinformation Trend Analysis", body),
        _post("Analysis piece", body, cats=(45,)),
        _post("Weekly thing", body, tags=(86,)),
    ]
    rows = hc.build_rows(posts, {86: "weekly"})
    assert len(rows) == 1
    row = rows[0]
    assert row["label"] == "fake" and row["rating"] == "False"
    assert row["channel"] == "haqcheck"
    assert row["source_url"] == "https://haqcheck.org/x/"
    assert row["text_source"] == "quote"
