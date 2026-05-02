import numpy as np


class Perceptron:
   def __init__(self, learning_rate=0.01, epochs=100, activation="step"):
       self.learning_rate = learning_rate
       self.epochs = epochs
       self.activation = activation
       self.weights = None
       self.bias = 0
       self.history = {"accuracy": []}

   def _activate(self, z):
       if self.activation == "step":
           return np.where(z >= 0, 1, 0)
       if self.activation == "sigmoid":
           return np.where(1 / (1 + np.exp(-z)) >= 0.5, 1, 0)
       raise ValueError("Activation must be 'step' or 'sigmoid'")

   def fit(self, X, y):
       y = y.flatten()
       n_samples, n_features = X.shape

       self.weights = np.zeros(n_features)
       self.bias = 0

       for _ in range(self.epochs):
           for i in range(n_samples):
               linear_output = np.dot(X[i], self.weights) + self.bias
               y_pred = self._activate(linear_output)

               error = y[i] - y_pred

               self.weights += self.learning_rate * error * X[i]
               self.bias += self.learning_rate * error

           predictions = self.predict(X)
           acc = np.mean(predictions == y)
           self.history["accuracy"].append(acc)

       return self.history

   def predict(self, X):
       linear_output = X @ self.weights + self.bias
       return self._activate(linear_output)
