import numpy as np
import matplotlib.pyplot as plt

from federated.hospital_node import HospitalNode
from federated.aggregator import Aggregator
from federated.federated_training import federated_training

np.random.seed(42)

NUM_FEATURES = 5
NUM_HOSPITALS = 3
SAMPLES = 200

hospitals = []

for i in range(NUM_HOSPITALS):

    X = np.random.randn(SAMPLES, NUM_FEATURES)
    true_w = np.random.randn(NUM_FEATURES)
    y = (X @ true_w > 0).astype(float)
    hospitals.append(HospitalNode(i, X, y))

aggregator = Aggregator(model_shape=NUM_FEATURES)
history = federated_training(hospitals, aggregator, num_rounds=30)
plt.plot(history)
plt.xlabel("Federated Round")
plt.ylabel("Loss")
plt.title("Federated Learning Convergence")
plt.show()