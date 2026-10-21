import numpy as np

class Perceptron(object):

    def __init__(self, n_inputs, max_epochs=1000, learning_rate=0.01):
        """
        Initializes the perceptron object.
        - n_inputs: Number of inputs.
        - max_epochs: Maximum number of training cycles.
        - learning_rate: Magnitude of weight changes at each training cycle.
        - weights: Initialize weights (including bias).
        """
        self.n_inputs = n_inputs
        self.max_epochs = max_epochs
        self.learning_rate = learning_rate
        self.weights = np.zeros(n_inputs + 1)  # First weight is the bias

    def forward(self, input_vec):
        """
        Predicts label from input.
        Args:
            input_vec (np.ndarray): Input array of training data, input vec must be all samples
        Returns:
            int: Predicted label (1 or -1) or Predicted lables.
        """
        return np.where(input_vec @ self.weights[1:] + self.weights[0] >= 0, 1, -1)

    def train(self, training_inputs, labels):
        """
        Trains the perceptron.
        Args:
            training_inputs (list of np.ndarray): List of numpy arrays of training points.
            labels (np.ndarray): Array of expected output values for the corresponding point in training_inputs.
        """
        training_inputs = np.asarray(training_inputs)
        labels = np.asarray(labels)
        inputs = np.concatenate((np.ones((len(training_inputs), 1)), training_inputs), axis=1)
        # we need max_epochs to train our model
        for _ in range(self.max_epochs):
            """
                What we should do in one epoch ?
                you are required to write code for
                1.do forward pass
                2.calculate the error
                3.compute parameters' gradient
                4.Using gradient descent method to update parameters(not Stochastic gradient descent!,
                please follow the algorithm procedure in "perceptron_tutorial.pdf".)
            """
            predictions = self.forward(training_inputs)
            misclassified = predictions * labels < 0
            if not np.any(misclassified):
                break
            gradient = -(inputs[misclassified] * labels[misclassified, None]).mean(axis=0)
            self.weights -= self.learning_rate * gradient
