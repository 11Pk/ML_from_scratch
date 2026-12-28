
import numpy as np


# 1. Sigmoid Activation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# 2. Tanh Activation
def tanh(x):
    return np.tanh(x)


# 3. ReLU Activation
def relu(x):
    return np.maximum(0, x)


# 4. Softmax Activation
def softmax(x):
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


