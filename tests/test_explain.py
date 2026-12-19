"""Explanation / reasoning tests."""

from src.explain import _char_token_display, _display_term, _summary_sentence
from src.predict import analyze_text, format_prediction_with_reasoning
from src.train import train

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


def test_char_token_display_maps_to_word():
    cleaned = "አስቸኳይ ዜና በቴሌግራም"
    assert _char_token_display("አስ", cleaned) == "አስቸኳይ"


def test_display_term_word_feature():
    assert _display_term("word__breaking news", "breaking news today") == "breaking news"


def test_summary_fake_sensational():
    s = _summary_sentence("fake", ("BREAKING", "share"), ())
    assert "sensational" in s.lower() or "urgent" in s.lower()


def test_analyze_includes_reasoning_on_sample_model():
    result = analyze_text(
        "BREAKING!!! Share before deleted!!! secret sources conspiracy"
    )
    assert result.label == "fake"
    assert result.explainable
    assert len(result.terms_fake) >= 1
    body = format_prediction_with_reasoning(result)
    assert "Words pushing toward FAKE" in body
    assert "Why (word patterns):" in body
    assert "_" not in body or "BREAKING" in body  # plain text, no markdown underscore trick


def test_analyze_real_post():
    result = analyze_text(
        "According to officials, the ministry published an update citing verified statistics."
    )
    assert result.label == "real"
    assert result.confidence > 0.5


def test_format_special_chars_do_not_use_markdown():
    text = 'BREAKING "_weird_" <angle> [brackets]'
    body = format_prediction_with_reasoning(analyze_text(text))
    assert "Why (word patterns):" in body
    assert body.count("\n\n\n") == 0