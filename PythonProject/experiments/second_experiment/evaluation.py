import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def evaluate_model(weights, X, y):
    logits = X @ weights.T
    probs = sigmoid(logits)
    predictions = (probs > 0.5).astype(int).flatten()
    accuracy = np.mean(predictions == y)
    return accuracy