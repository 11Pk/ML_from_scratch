
import numpy as np

from ..core.nueron import Neuron

class Dense:

    def __init__(self, input_size, output_size):
        # output size specifies the number of neurons in the layer
        self.trainable = True
        self.neurons = [
            Neuron(input_size)
            for _ in range(output_size)
        ]

        self.input_size = input_size
        self.output_size = output_size

    def forward(self, inputs):

        # Each neuron processes the same input batch
        outputs = []

        for neuron in self.neurons:
            output = neuron.forward(inputs)
            outputs.append(output)

        return np.stack(outputs, axis=-1)

    def backward(self, d_output):

        neuron_gradients = []

        for i, neuron in enumerate(self.neurons):

            d_inputs = neuron.backward(d_output[..., i])
            neuron_gradients.append(d_inputs)

        return np.sum(neuron_gradients, axis=0)

    def update(self, learning_rate):

        for neuron in self.neurons:
            neuron.update(learning_rate)
