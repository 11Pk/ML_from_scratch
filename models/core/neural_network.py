class NeuralNetwork:

    def forward(self, inputs):

        for layer in self.layers:
            inputs = layer.forward(inputs)

        return inputs

    def backward(self, d_loss):

        for layer in reversed(self.layers):
            d_loss = layer.backward(d_loss)

        return d_loss

    def update(self, learning_rate):

        for layer in self.layers:
            layer.update(learning_rate)

    def predict(self, inputs):

        return self.forward(inputs)