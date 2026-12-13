"""Unit tests for Edge multilingual intent parser."""

import pytest
from edge.ai.intent_parser import parse_intent_edge


@pytest.mark.parametrize(
    ("utterance", "intent", "lang"),
    [
        ("bật quạt", "turn_on_fan", "vi"),
        ("tắt đèn", "turn_off_led", "vi"),
        ("turn on the light", "turn_on_led", "en"),
        ("turn off the fan", "turn_off_fan", "en"),
        ("扇風機をつけて", "turn_on_fan", "ja"),
        ("電気を消して", "turn_off_led", "ja"),
        ("温度を教えて", "query_temperature", "ja"),
    ],
)
def test_edge_intent_multilingual(utterance, intent, lang):
    res = parse_intent_edge(utterance)
    assert res.valid is True
    assert res.intent == intent
    assert res.language == lang
