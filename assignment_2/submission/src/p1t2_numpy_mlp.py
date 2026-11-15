"""Assignment 1 NumPy MLP: He initialization, ReLU, softmax, and batch GD."""

import numpy as np


class NumpyMLP:
    def __init__(self, sizes=(2, 20, 2), seed=42):
        rng = np.random.RandomState(seed)
        self.weights = [rng.standard_normal((a, b)) * np.sqrt(2 / a)
                        for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.activations = [x]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            x = np.maximum(0, x @ weight + bias)
            self.activations.append(x)
        logits = x @ self.weights[-1] + self.biases[-1]
        exp = np.exp(logits - logits.max(1, keepdims=True))
        self.probabilities = exp / exp.sum(1, keepdims=True)
        return self.probabilities

    def gradients(self, labels):
        delta = (self.probabilities - np.eye(len(self.biases[-1]))[labels]) / len(labels)
        gradients = []
        for layer in reversed(range(len(self.weights))):
            gradients.append((self.activations[layer].T @ delta, delta.sum(0)))
            if layer:
                delta = (delta @ self.weights[layer].T) * (self.activations[layer] > 0)
        return gradients[::-1]

    def step(self, gradients, learning_rate=0.01):
        for weight, bias, (dw, db) in zip(self.weights, self.biases, gradients):
            weight -= learning_rate * dw
            bias -= learning_rate * db
