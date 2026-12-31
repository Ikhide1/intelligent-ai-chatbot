# Intelligent AI Chatbot Using Python, NLP and Machine Learning

A university AI assignment: a chatbot that identifies what a user means and replies with a suitable answer.

## Problem and objectives
Fixed if-else chatbots fail when people word things differently. This project aims to classify intent with machine learning, admit when it is unsure, and provide a simple web interface that runs without paid APIs.

## Technologies
Python 3.12, Streamlit, scikit-learn, TF-IDF, Logistic Regression, JSON, Joblib, pytest.

## How it works
Message → text cleaning → TF-IDF (words and character groups) → Logistic Regression → confidence check → reply or fallback.

## Methodology
- 16 intents and 205 example phrases in `intents.json`.
- Stratified 80/20 train/test split; TF-IDF is fitted on training data only.
- 5-fold cross-validation on the training data.
- The threshold is chosen from training predictions and a separate list of off-topic messages.
- The final saved model is retrained on all examples, so the metrics describe the evaluation model.

## Results
| Measure | Result |
|---|---|
| Cross-validation accuracy | 62.8% |
| Test accuracy | 61.0% |
| Test macro F1 | 55.3% |
| Off-topic test messages rejected | 3 of 6 |

Full report: [docs/evaluation.md](docs/evaluation.md).

## Structure
`app.py` (interface), `chatbot.py` (logic), `train_model.py` (training), `intents.json` (data), `tests/`, `models/`, `docs/`, `screenshots/`.

## Run it
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Tests
```bash
python -m pytest
```

## Limitations and future work
- Not a general-purpose LLM; it only knows its prepared topics.
- The small dataset limits accuracy, and some off-topic messages receive wrong answers.
- English only, with no memory of earlier messages when choosing a reply.
- Improvements: more varied phrases per intent, comparing other classifiers, and a larger off-topic test set.
