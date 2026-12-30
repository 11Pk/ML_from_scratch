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

        inputs = np.asarray(self.inputs)
        d_output = np.asarray(d_output)

        self.dweights = inputs.reshape(-1, self.weights.size).T @ d_output.reshape(-1)
        self.dbias = np.sum(d_output)

        d_inputs = np.expand_dims(d_output, axis=-1) * self.weights

        return d_inputs.reshape(inputs.shape)

    def update(self, learning_rate):

        self.weights -= learning_rate * self.dweights
        self.bias -= learning_rate * self.dbias