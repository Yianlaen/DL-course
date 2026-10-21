import numpy as np

class Linear(object):
    def __init__(self, in_features, out_features, rng=None):
        """
        Initializes a linear (fully connected) layer.
        - He initialization scales standard normal weights by sqrt(2 / in_features).
        - Biases are initialized to zeros.
        Formula: output = x * weight + bias
        """
        # Initialize weights and biases with the correct shapes.
        rng = np.random if rng is None else rng
        self.params = {'weight': rng.standard_normal((in_features, out_features)) * np.sqrt(2 / in_features),
                       'bias': np.zeros(out_features)}
        self.grads = {name: np.zeros_like(value) for name, value in self.params.items()}

    def forward(self, x):
        """
        Performs the forward pass using the formula: output = xW + b
        """
        self.x = x
        return x @ self.params['weight'] + self.params['bias']

    def backward(self, dout):
        """
        Backward pass to calculate gradients of loss w.r.t. weights and inputs.
        """
        self.grads['weight'] = self.x.T @ dout
        self.grads['bias'] = dout.sum(axis=0)
        return dout @ self.params['weight'].T

class ReLU(object):
    def forward(self, x):
        """
        Applies the ReLU activation function element-wise to the input.
        Formula: output = max(0, x)
        """
        self.mask = x > 0
        return np.maximum(0, x)

    def backward(self, dout):
        """
        Computes the gradient of the ReLU function.
        Hint: Gradient is 1 for x > 0, otherwise 0.
        """
        return dout * self.mask

class SoftMax(object):
    def forward(self, x):
        """
        Applies the softmax function to the input to obtain output probabilities.
        Formula: softmax(x_i) = exp(x_i) / sum(exp(x_j)) for all j
        """
        exp = np.exp(x - x.max(axis=1, keepdims=True))
        self.probabilities = exp / exp.sum(axis=1, keepdims=True)
        return self.probabilities

    def backward(self, dout):
        """
        Applies the softmax Jacobian to the upstream probability gradients.
        """
        p = self.probabilities
        return p * (dout - (dout * p).sum(axis=1, keepdims=True))

class CrossEntropy(object):
    def forward(self, x, y):
        """
        Computes the CrossEntropy loss between predictions and true labels.
        Formula: L = -sum(y_i * log(p_i)), where p is the softmax probability of the correct class y.
        """
        return -(y * np.log(np.clip(x, 1e-12, 1))).sum(axis=1).mean()

    def backward(self, x, y):
        """
        Computes the gradient of CrossEntropy loss with respect to the input.
        Returns gradients with respect to probabilities. SoftMax.backward
        then produces the combined logits gradient (x - y) / batch size.
        """
        return -y / np.clip(x, 1e-12, 1) / len(y)
