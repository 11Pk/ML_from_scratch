class Sequential:

    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs):

        output = inputs

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def backward(self, d_output):

        gradient = d_output

        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)

        return gradient

    def update(self, learning_rate):

        for layer in self.layers:
            if layer.trainable:
                layer.update(learning_rate)
            
