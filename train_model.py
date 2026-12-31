"""Train, evaluate and save the intent classifier."""
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_union

from chatbot import BASE_DIR, MODEL_PATH, load_intents, preprocess

# Off-topic messages. The first list sets the threshold; the second only tests it.
OFF_TOPIC_TUNE = ["book a flight to paris", "price of bitcoin", "order me a pizza",
                  "who won the football match", "translate this into french",
                  "weather in london", "play some music", "purple elephant sandwich"]
OFF_TOPIC_TEST = ["send an email to my boss", "what is the stock price of apple",
                  "recommend a movie", "asdfgh qwerty zxcvb", "how do i cook rice",
                  "renew my passport"]


def build_model():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2)),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
    )
    return Pipeline([("tfidf", features),
                     ("classifier", LogisticRegression(C=10, max_iter=1000))])


def choose_threshold(x_train, y_train):
    """Balance accepting correct messages against rejecting off-topic ones."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(build_model(), x_train, y_train, cv=folds,
                                      method="predict_proba")
    predicted = np.unique(y_train)[probabilities.argmax(axis=1)]
    cv_accuracy = accuracy_score(y_train, predicted)
    correct = probabilities.max(axis=1)[predicted == np.array(y_train)]
    model = build_model().fit(x_train, y_train)
    off = model.predict_proba([preprocess(t) for t in OFF_TOPIC_TUNE]).max(axis=1)
    options = np.arange(0.10, 0.61, 0.01)
    scores = [(correct >= t).mean() + (off < t).mean() for t in options]
    return float(options[int(np.argmax(scores))]), cv_accuracy, model


def main():
    intents = load_intents()
    texts = [preprocess(p) for i in intents for p in i["patterns"]]
    labels = [i["tag"] for i in intents for _ in i["patterns"]]
    # Split first, so the test examples never influence training.
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42)

    threshold, cv_accuracy, model = choose_threshold(x_train, y_train)
    predicted = model.predict(x_test)
    confidence = model.predict_proba(x_test).max(axis=1)
    off = model.predict_proba([preprocess(t) for t in OFF_TOPIC_TEST]).max(axis=1)
    report = f"""# Model evaluation

Examples: {len(texts)} across {len(intents)} intents ({len(x_train)} train, {len(x_test)} test)

| Measure | Result |
|---|---|
| Cross-validation accuracy (training data) | {cv_accuracy:.1%} |
| Test accuracy | {accuracy_score(y_test, predicted):.1%} |
| Test macro F1 | {f1_score(y_test, predicted, average="macro"):.1%} |
| Confidence threshold | {threshold:.2f} |
| Test messages answered (not sent to fallback) | {(confidence >= threshold).mean():.1%} |
| Off-topic test messages rejected | {(off < threshold).sum()} of {len(off)} |

Accuracy and F1 ignore the threshold. The test sets are small, so treat results as estimates.

```
{classification_report(y_test, predicted, zero_division=0)}```
"""
    (BASE_DIR / "docs" / "evaluation.md").write_text(report, encoding="utf-8")
    print(report)

    # Final model: learn from every example before saving.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": build_model().fit(texts, labels), "threshold": threshold},
                MODEL_PATH)
    print("Saved", MODEL_PATH.name)


if __name__ == "__main__":
    main()
