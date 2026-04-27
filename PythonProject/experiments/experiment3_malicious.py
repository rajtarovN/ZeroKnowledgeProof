import numpy as np
import matplotlib.pyplot as plt

from federated.hospital_node import HospitalNode
from federated.aggregator import Aggregator

NUM_HOSPITALS = 3
NUM_ROUNDS = 20
FEATURE_DIM = 5
SAMPLES = 200


def create_hospitals():
    hospitals = []

    for i in range(NUM_HOSPITALS):
        X = np.random.randn(SAMPLES, FEATURE_DIM)
        true_w = np.random.randn(FEATURE_DIM)
        y = (X @ true_w > 0).astype(float)
        hospital = HospitalNode(i, X, y)
        hospitals.append(hospital)

    return hospitals

class MaliciousHospital(HospitalNode):

    def local_train(self, global_weights):
        malicious_update = np.random.randn(*global_weights.shape) * 100
        return malicious_update


def inject_attack(hospitals):

    malicious = MaliciousHospital(
        hospitals[0].hospital_id,
        hospitals[0].X,
        hospitals[0].y
    )
    hospitals[0] = malicious
    return hospitals


def run_experiment():
    print("\n--- EXPERIMENT 2: MALICIOUS HOSPITAL ---")
    hospitals = create_hospitals()
    hospitals = inject_attack(hospitals)
    aggregator = Aggregator(model_shape=FEATURE_DIM)
    loss_history = []

    for round_id in range(NUM_ROUNDS):

        print(f"\n--- Round {round_id + 1} ---")
        global_weights = aggregator.get_global_weights()
        updates = []
        proofs = []

        for h in hospitals:
            update, proof = h.send_update(global_weights)
            updates.append(update)
            proofs.append(proof)
            print(f"Hospital {h.hospital_id} update norm: {proof['update_norm']:.2f}")

        new_weights = aggregator.aggregate(
            updates,
            proofs
        )

        loss = np.linalg.norm(new_weights)
        loss_history.append(loss)
        print(f"Global model norm: {loss:.2f}")

    plt.plot(loss_history)
    plt.title("Malicious Hospital Attack (No Effective ZKP)")
    plt.xlabel("Round")
    plt.ylabel("Model Norm (Instability Proxy)")
    plt.show()


if __name__ == "__main__":
    run_experiment()