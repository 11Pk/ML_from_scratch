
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


class ReLU:

    def forward(self, inputs):
        self.output = relu(inputs)
        return self.output

    def backward(self, d_output):
        return d_output * (self.output > 0)

class Sigmoid:

    def forward(self, inputs):
        self.output = sigmoid(inputs)
        return self.output

    def backward(self, d_output):
        return d_output * self.output * (1 - self.output)
    
    
class Tanh:

    def forward(self, inputs):
        self.output = tanh(inputs)
        return self.output

    def backward(self, d_output):
        return d_output * (1 - self.output ** 2)

class Softmax:

    def forward(self, inputs):
        self.output = softmax(inputs)
        return self.output

    def backward(self, d_output):
        return self.output * (
            d_output - np.sum(
                d_output * self.output,
                axis=-1,
                keepdims=True
            )
        )

