# Model evaluation

Examples: 205 across 16 intents (164 train, 41 test)

| Measure | Result |
|---|---|
| Cross-validation accuracy (training data) | 62.8% |
| Test accuracy | 61.0% |
| Test macro F1 | 55.3% |
| Confidence threshold | 0.31 |
| Test messages answered (not sent to fallback) | 73.2% |
| Off-topic test messages rejected | 3 of 6 |

Accuracy and F1 ignore the threshold. The test sets are small, so treat results as estimates.

```
                   precision    recall  f1-score   support

            ai_ml       0.00      0.00      0.00         2
     capabilities       0.50      0.67      0.57         3
            exams       0.50      0.50      0.50         2
general_knowledge       0.67      1.00      0.80         2
          goodbye       0.50      0.33      0.40         3
         greeting       0.50      0.67      0.57         3
      how_are_you       0.25      0.33      0.29         3
         identity       0.60      1.00      0.75         3
             joke       1.00      1.00      1.00         3
      programming       0.00      0.00      0.00         2
          purpose       1.00      0.67      0.80         3
           python       1.00      1.00      1.00         3
       study_tips       1.00      0.50      0.67         2
       technology       0.00      0.00      0.00         2
           thanks       1.00      1.00      1.00         3
        wellbeing       0.50      0.50      0.50         2

         accuracy                           0.61        41
        macro avg       0.56      0.57      0.55        41
     weighted avg       0.59      0.61      0.59        41
```
