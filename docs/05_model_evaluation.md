# Learning Experiment 05 - Model Evaluation

## Objective

Understand model generalization, training,
validation, testing and classification metrics.

## Concepts

- Training, validation and test datasets
- Underfitting and overfitting
- Model complexity
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Independent test evaluation

## Educational Dataset

- Dataset: Synthetic two-moons dataset
- Total examples: 1200
- Features: 2
- Classes: 2
- Random seed: 42

## Dataset Distribution

| Subset | Examples | Percentage |
|---|---:|---:|
| Training | 720 | 60% |
| Validation | 240 | 20% |
| Testing | 240 | 20% |

## Experimental Methodology

Train 20 Decision Tree models with maximum
depths ranging from 1 to 20.

Select the best model using validation accuracy.

Evaluate the selected model on the independent
test dataset.

## Observed Results

- Selected model depth:
- Training accuracy:
- Validation accuracy:
- Test accuracy:
- Precision:
- Recall:
- F1-score:

## Confusion Matrix

- True positives:
- True negatives:
- False positives:
- False negatives:

## Embedded AI Relevance

The accuracy of an AI model must be evaluated
alongside its memory and computational requirements.

FP32 and INT8 models must be compared using
identical independent test examples.

Model optimization involves compromises between
accuracy, memory, speed and real-time predictability.

## Generated Files

- ml/experiments/05_model_evaluation.py
- media/model_complexity.png
- media/confusion_matrix.png
- media/classification_dataset.png

## Limitations

The dataset is synthetic and the model is
educational.

This experiment does not represent the final
industrial application or actual STM32 performance.
