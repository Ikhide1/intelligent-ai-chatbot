import pytest

from chatbot import FALLBACK, MODEL_PATH, Chatbot
from train_model import main


@pytest.fixture(scope="module")
def bot():
    if not MODEL_PATH.exists():
        main()
    return Chatbot()


def test_model_loads(bot):
    assert len(bot.model.classes_) == len(bot.responses)


@pytest.mark.parametrize("message,intent", [
    ("Hello!", "greeting"),
    ("Good morning", "greeting"),
    ("who are you?", "identity"),
    ("What is Python?", "python"),
    ("tell me a joke", "joke"),
    ("thank you so much", "thanks"),
])
def test_intent_and_response(bot, message, intent):
    result = bot.get_response(message)
    assert result["intent"] == intent
    assert result["reply"] in bot.responses[intent]


@pytest.mark.parametrize("message", ["asdfgh qwerty zxcvb", "purple elephant sandwich"])
def test_unknown_question(bot, message):
    assert bot.get_response(message)["reply"] == FALLBACK


@pytest.mark.parametrize("message", ["", "   ", None, 42, "!!!", "12345", "a" * 301])
def test_empty_and_invalid_input(bot, message):
    result = bot.get_response(message)
    assert result["intent"] is None
    assert result["reply"]


def test_threshold_forces_fallback(bot, monkeypatch):
    monkeypatch.setattr(bot, "threshold", 1.01)
    assert bot.get_response("hello")["reply"] == FALLBACK
