import os

# This project uses Keras 3 with the Torch backend.
# NOTE: Newer PyTorch CUDA builds (e.g. cu12x) dropped support for Pascal GPUs
# like the GTX 1060 (compute capability sm_61). To keep this script runnable on
# such machines, we default to CPU unless explicitly overridden.
os.environ.setdefault("KERAS_BACKEND", "torch")
if os.environ.get("USE_GPU", "0").lower() not in {"1", "true", "yes"}:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import keras
import keras.losses


class CustomModel(keras.Model):
    def train_step(self, data):
        # Unpack the data. Its structure depends on your model and
        # on what you pass to `fit()`.
        x_batch, y_batch = data

        # Call torch.nn.Module.zero_grad() to clear the leftover gradients
        # for the weights from the previous train step.
        self.zero_grad()

        # Compute loss
        y_pred = self(x_batch, training=True)  # Forward pass
        loss = self.compute_loss(y=y_batch, y_pred=y_pred)

        # Call torch.Tensor.backward() on the loss to compute gradients
        # for the weights.
        loss.backward()

        trainable_weights = [v for v in self.trainable_weights]
        gradients = [v.value.grad for v in trainable_weights]

        # Update weights
        with torch.no_grad():
            self.optimizer.apply(gradients, trainable_weights)

        # Update metrics (includes the metric that tracks the loss)
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss)
            else:
                metric.update_state(y_batch, y_pred)

        # Return a dict mapping metric names to current value
        # Note that it will include the loss (tracked in self.metrics).
        return {m.name: m.result() for m in self.metrics}


inputs = keras.Input(shape=(32,))
outputs = keras.layers.Dense(1)(inputs)
model = CustomModel(inputs, outputs)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

x_train = np.random.random((1000, 32))
y_train = np.random.random((1000, 1))

model.fit(x_train, y_train, epochs=3)
