import numpy as np


class Neuron:

    def __init__(self, input_size):

        # Each neuron receives input_size weights
        self.weights = np.random.randn(input_size)

        # Each neuron has one bias
        self.bias = 0.0

        # Cache for backpropagation
        self.inputs = None

        self.dweights = None
        self.dbias = None

    def forward(self, inputs):

        self.inputs = inputs

        # Weighted sum (matrix multiplication) + bias
        return inputs @ self.weights + self.bias
    def backward(self, d_output):

        self.dweights = self.inputs * d_output

        self.dbias = d_output

        d_inputs = self.weights * d_output

        return d_inputs

    def update(self, learning_rate):

        self.weights -= learning_rate * self.dweights
        self.bias -= learning_rate * self.dbias