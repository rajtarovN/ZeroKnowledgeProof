import numpy as np
from zkp.proof_generation import generate_proof

class HospitalNode:

    def __init__(self, hospital_id, X, y, lr=0.01, local_epochs=5):
        self.hospital_id = hospital_id
        self.X = X
        self.y = y
        self.lr = lr
        self.local_epochs = local_epochs


    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))


    def compute_loss(self, weights):
        weights = weights.flatten()
        preds = self.sigmoid(self.X @ weights)
        eps = 1e-8

        loss = -np.mean(
            self.y * np.log(preds + eps)
            + (1 - self.y) * np.log(1 - preds + eps)
        )
        return loss


    def local_train(self, global_weights):
        weights = global_weights.copy()

        for _ in range(self.local_epochs):
            preds = self.sigmoid(self.X @ weights)
            gradient = self.X.T @ (preds - self.y) / len(self.y)
            weights -= self.lr * gradient

        update = weights - global_weights
        return update


    def generate_zk_proof(self, update):
        return generate_proof(self.hospital_id, update)


    def send_update(self, global_weights):
        update = self.local_train(global_weights)
        proof = self.generate_zk_proof(update)
        return update, proof