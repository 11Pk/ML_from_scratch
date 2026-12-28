
import numpy as np


# 1. Mean Squared Error (MSE)
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# 2. Mean Absolute Error (MAE)
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


# 3. Binary Cross Entropy (BCE)
def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-15
    # Clip predictions to avoid log(0) error
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


# 4. Categorical Cross Entropy (CCE)
def categorical_cross_entropy(y_true, y_pred):
    epsilon = 1e-15
    # Clip predictions to avoid log(0) error
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))

    return loss


