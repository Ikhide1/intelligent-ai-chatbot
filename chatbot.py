"""Chatbot logic: clean the text, predict the intent, choose a reply."""
import json
import random
import re
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "chatbot_model.joblib"
INTENTS_PATH = BASE_DIR / "intents.json"
MAX_LENGTH = 300
FALLBACK = "I'm not sure I understand. Try rephrasing, or ask 'what can you do?'"


def preprocess(text):
    """Lowercase, remove punctuation and tidy spaces."""
    text = text.lower().replace("'", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_intents(path=INTENTS_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)["intents"]


class Chatbot:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError("Model not found. Run: python train_model.py")
        saved = joblib.load(model_path)
        self.model = saved["model"]
        self.threshold = saved["threshold"]
        self.responses = {i["tag"]: i["responses"] for i in load_intents()}

    def get_response(self, message):
        """Return a dictionary with the reply, intent and confidence."""
        if not isinstance(message, str):
            return self._result("Please type a text message.")
        if not message.strip():
            return self._result("Your message is empty. Please type something.")
        if len(message) > MAX_LENGTH:
            return self._result(f"Please keep messages under {MAX_LENGTH} characters.")
        cleaned = preprocess(message)
        if not re.search("[a-z]", cleaned):
            return self._result("Please use words so that I can understand you.")

        probabilities = self.model.predict_proba([cleaned])[0]
        best = probabilities.argmax()
        confidence = float(probabilities[best])
        if confidence < self.threshold:
            return self._result(FALLBACK, confidence=confidence)
        intent = self.model.classes_[best]
        return self._result(random.choice(self.responses[intent]), intent, confidence)

    @staticmethod
    def _result(reply, intent=None, confidence=0.0):
        return {"reply": reply, "intent": intent, "confidence": confidence}
