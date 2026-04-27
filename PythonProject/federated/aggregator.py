import numpy as np
from zkp.verification import verify_proof

class Aggregator:

    def __init__(self, model_shape):
        self.global_weights = np.zeros(model_shape)

    def aggregate(self, updates, proofs):

        valid_updates = []
        for update, proof in zip(updates, proofs):

            if verify_proof(update, proof):
                valid_updates.append(update)
                print(f"Accepted update from Hospital {proof['hospital_id']}")
            else:
                print(f"Rejected update from Hospital {proof['hospital_id']}")

        if len(valid_updates) == 0:
            print("No valid updates received.")
            return self.global_weights

        mean_update = np.mean(valid_updates, axis=0)
        self.global_weights += mean_update
        return self.global_weights

    def get_global_weights(self):
        return self.global_weights