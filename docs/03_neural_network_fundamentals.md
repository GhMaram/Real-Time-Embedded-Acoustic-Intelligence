# Learning Experiment 03 - Artificial Neuron

## Objective

Understand the mathematical operations and learning
mechanisms of artificial neural networks.

## Fundamental Concepts

- Inputs
- Weights and biases
- Weighted sum
- Activation functions
- Forward propagation
- Loss functions
- Gradients and backpropagation
- Gradient descent
- Learning rate
- Epochs

## Practical Experiment

Implementation of a single artificial neuron
using Python and NumPy.

Task: Learn the AND logic function.

Activation: Sigmoid
Loss: Binary cross-entropy
Optimizer: Gradient descent
Learning rate: 0.1
Epochs: 5000

## Experimental Results

- Initial loss:
- Final loss:
- Trained weights:
- Trained bias:
- Training accuracy:

## Embedded Systems Relevance

Neural networks execute mathematical operations
using stored weights, biases and activation functions.

The PC performs training, while the STM32 performs
inference using the trained model.

Reducing parameter precision can reduce storage
requirements, but its effects on accuracy and
execution time must be experimentally evaluated.

## Generated Files

- ml/experiments/03_neural_network_fundamentals.py
- media/neuron_training.png

## Limitations

This is an educational experiment, not the
final application of the TinyML research project.

Training accuracy is not independent test accuracy.
