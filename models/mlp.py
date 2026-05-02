import numpy as np

from training.forward import forward_pass
from training.backward import backward_pass
from training.optimizer import gradient_descent_update, create_mini_batches
from training.regularization import l2_penalty, EarlyStopping
from utils.loss import compute_loss


class MLP:
   def __init__(
       self,
       input_size,
       hidden_layers,
       output_size,
       hidden_activation="relu",
       output_activation="sigmoid",
       loss_name="binary_crossentropy",
       learning_rate=0.01,
       epochs=100,
       batch_size=None,
       l2_lambda=0.0,
       early_stopping=False,
       patience=10
   ):
       self.input_size = input_size
       self.hidden_layers = hidden_layers
       self.output_size = output_size
       self.hidden_activation = hidden_activation
       self.output_activation = output_activation
       self.loss_name = loss_name
       self.learning_rate = learning_rate
       self.epochs = epochs
       self.batch_size = batch_size
       self.l2_lambda = l2_lambda
       self.early_stopping = early_stopping
       self.patience = patience

       self.weights = []
       self.biases = []
       self.activations = []

       self.history = {
           "loss": [],
           "accuracy": []
       }

       self._initialize_parameters()

   def _initialize_parameters(self):
       layer_sizes = [self.input_size] + self.hidden_layers + [self.output_size]

       for i in range(len(layer_sizes) - 1):
           input_dim = layer_sizes[i]
           output_dim = layer_sizes[i + 1]

           W = np.random.randn(input_dim, output_dim) * np.sqrt(2 / input_dim)
           b = np.zeros((1, output_dim))

           self.weights.append(W)
           self.biases.append(b)

       self.activations = [self.hidden_activation] * len(self.hidden_layers)
       self.activations.append(self.output_activation)

   def fit(self, X, y):
       stopper = EarlyStopping(self.patience)

       for epoch in range(self.epochs):
           if self.batch_size:
               batches = create_mini_batches(X, y, self.batch_size)
           else:
               batches = [(X, y)]

           for X_batch, y_batch in batches:
               y_pred, cache = forward_pass(
                   X_batch,
                   self.weights,
                   self.biases,
                   self.activations
               )

               gradients_w, gradients_b = backward_pass(
                   y_batch,
                   y_pred,
                   self.weights,
                   cache,
                   self.activations,
                   self.loss_name,
                   self.l2_lambda
               )

               self.weights, self.biases = gradient_descent_update(
                   self.weights,
                   self.biases,
                   gradients_w,
                   gradients_b,
                   self.learning_rate
               )

           full_pred = self.predict_proba(X)
           loss = compute_loss(y, full_pred, self.loss_name)

           if self.l2_lambda > 0:
               loss += l2_penalty(self.weights, self.l2_lambda, X.shape[0])

           self.history["loss"].append(loss)

           if self.output_activation in ["sigmoid", "softmax"]:
               acc = self._calculate_accuracy(y, full_pred)
               self.history["accuracy"].append(acc)

           if self.early_stopping:
               if stopper.check(loss):
                   break

       return self.history

   def predict_proba(self, X):
       y_pred, _ = forward_pass(
           X,
           self.weights,
           self.biases,
           self.activations
       )
       return y_pred

   def predict(self, X):
       y_pred = self.predict_proba(X)

       if self.output_activation == "sigmoid":
           return (y_pred >= 0.5).astype(int).flatten()

       if self.output_activation == "softmax":
           return np.argmax(y_pred, axis=1)

       return y_pred

   def _calculate_accuracy(self, y_true, y_pred):
       if self.output_activation == "sigmoid":
           y_pred_class = (y_pred >= 0.5).astype(int)
           return np.mean(y_true == y_pred_class)

       if self.output_activation == "softmax":
           y_true_class = np.argmax(y_true, axis=1)
           y_pred_class = np.argmax(y_pred, axis=1)
           return np.mean(y_true_class == y_pred_class)

       return None
