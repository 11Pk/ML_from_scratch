
import numpy as np


def gradient_descent(parameters, gradients, learning_rate=0.01):
    for param, grad in zip(parameters, gradients):
        param -= learning_rate * grad

    return parameters

