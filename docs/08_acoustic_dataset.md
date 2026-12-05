## Observed Dataset Results

Total extracted WAV recordings: 5550
Selected labeled recordings: 1875
Excluded recordings: 3675

| Split | Normal | Anomaly | Total |
|---|---:|---:|---:|
| Training | 200 | 766 | 966 |
| Validation | 100 | 348 | 448 |
| Testing | 100 | 361 | 461 |
| Total | 400 | 1475 | 1875 |

## Dataset Validation

- Audio format verification: PASSED
- Sampling frequency verification: PASSED
- Machine ID separation: PASSED
- Cross-split exact duplicate verification: PASSED
- Dataset manifest generation: PASSED
- Visualization generation: PASSED

## Class Imbalance

Normal recordings: 21.33%
Anomalous recordings: 78.67%

Class weighting will be investigated during model
training using training data only.

Evaluation will include macro F1-score, balanced
accuracy, precision, recall, ROC-AUC and confusion
matrices.

Both window-level and recording-level performance
will be evaluated.

## Status

Dataset preparation completed successfully.
Ready for acoustic feature extraction.