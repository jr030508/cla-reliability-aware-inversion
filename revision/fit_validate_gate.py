import numpy as np

def sigmoid(value):
    value = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


def fit_monotone_logistic(X, y, gate_config):
    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    Z = (X - mean) / scale
    weights = np.zeros(Z.shape[1], dtype=np.float64)
    prevalence = np.clip(np.mean(y), 1e-4, 1.0 - 1e-4)
    intercept = float(np.log(prevalence / (1.0 - prevalence)))
    learning_rate = float(gate_config["learning_rate"])
    l2 = float(gate_config["l2"])
    for step in range(int(gate_config["iterations"])):
        probability = sigmoid(intercept + Z.dot(weights))
        residual = probability - y
        gradient_w = Z.T.dot(residual) / len(y) + l2 * weights
        gradient_b = float(np.mean(residual))
        rate = learning_rate / np.sqrt(1.0 + step / 500.0)
        weights = np.maximum(weights - rate * gradient_w, 0.0)
        intercept -= rate * gradient_b
    return {"mean": mean, "scale": scale, "weights": weights, "intercept": intercept}


def predict_risk(X, model):
    Z = (X - model["mean"]) / model["scale"]
    return sigmoid(model["intercept"] + Z.dot(model["weights"]))
