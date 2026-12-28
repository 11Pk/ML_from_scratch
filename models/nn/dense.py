import numpy as np


class Dense:

    def __init__(self, input_size, output_size):
        self.W = np.random.randn(
            input_size, output_size
        ) * np.sqrt(2.0 / input_size)

        self.b = np.zeros((1, output_size))

        self.input = None

        self.dW = None
        self.db = None

    def forward(self, X):

        self.input = X

        return X @ self.W + self.b

    def backward(self, dZ):

        batch_size = self.input.shape[0]

        self.dW = (self.input.T @ dZ) / batch_size
        self.db = np.sum(dZ, axis=0, keepdims=True) / batch_size

        dX = dZ @ self.W.T

        return dX

    def update(self, learning_rate):

        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db