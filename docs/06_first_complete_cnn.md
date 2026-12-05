# Learning Experiment 06 - Complete Neural Network

## Objective

Develop a complete neural network using TensorFlow
and Keras, including training, validation, testing,
model saving and inference.

## Educational Application

Human Activity Recognition using the UCI HAR dataset.

This experiment does not define the final industrial
application of the TinyML research project.

## Dataset

- Input shape: 128 x 6
- Output classes: 6
- Training participants: 16
- Validation participants: 5
- Test participants: 9
- Independent test windows: 2947
- Subject overlap between subsets: None

## Model Architecture

| Layer | Output | Parameters |
|---|---|---:|
| Input | 128 x 6 | 0 |
| Conv1D + ReLU | 128 x 8 | 152 |
| MaxPooling1D | 64 x 8 | 0 |
| Conv1D + ReLU | 64 x 16 | 400 |
| GlobalAveragePooling1D | 16 | 0 |
| Dense + Softmax | 6 | 102 |

Total parameters: 654

## Training Configuration

- Framework: TensorFlow / Keras
- Optimizer: Adam
- Learning rate: 0.001
- Maximum epochs: 25
- Batch size: 32
- Loss: Sparse categorical cross-entropy
- Early stopping patience: 5
- Random seed: 42

## Observed Results

- Training windows:
- Validation windows:
- Completed epochs:
- Best epoch:
- Training duration:
- Test loss:
- Test accuracy:
- Macro F1-score:
- Saved Keras file size:
- Model reload verification:

## Theoretical Memory Requirements

- FP32 parameters: 2616 bytes
- FP32 input tensor: 3072 bytes

These values exclude runtime work buffers,
intermediate activations and firmware overhead.

## Generated Files

- ml/experiments/06_first_complete_cnn.py
- media/cnn_training_curves.png
- media/cnn_confusion_matrix.png
- models/educational/educational_cnn.keras

## Skills Acquired

- Loading real sensor datasets.
- Preventing subject-based data leakage.
- Building lightweight 1D CNN architectures.
- Training with TensorFlow and Keras.
- Using validation and early stopping.
- Evaluating independent test performance.
- Saving and reloading neural networks.
- Estimating embedded memory requirements.

## Limitations

The CNN architecture and training settings have
not been extensively optimized.

The model has not been quantized or deployed
on STM32 hardware.

No real embedded timing, Flash or RAM measurements
have been performed.

This experiment is part of the learning phase.
