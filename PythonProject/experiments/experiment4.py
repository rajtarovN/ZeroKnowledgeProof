import time
import numpy as np

from federated.hospital_node import HospitalNode
from federated.aggregator import Aggregator
from zkp.proof_generation import generate_proof
from zkp.verification import verify_proof
from data.synthetic_fhir_dataset import generate_synthetic_hospital_data

NUM_HOSPITALS = 3
FEATURE_DIM = 3
SAMPLES = 200
NUM_ROUNDS = 10


def create_hospitals():
    hospitals = []

    for i in range(NUM_HOSPITALS):
        X, y = generate_synthetic_hospital_data(
            n_samples=SAMPLES,
            hospital_bias=i
        )
        hospitals.append(
            HospitalNode(
                hospital_id=i,
                X=X,
                y=y
            )
        )

    return hospitals


def run_experiment():

    print("\n=== Experiment 3: Prover vs Verifier Cost ===\n")
    hospitals = create_hospitals()
    aggregator = Aggregator(model_shape=(FEATURE_DIM,))
    prover_times = []
    verifier_times = []

    for round_id in range(NUM_ROUNDS):

        print(f"\n--- Round {round_id+1} ---")
        global_weights = aggregator.get_global_weights()
        updates = []
        proofs = []

        for hospital in hospitals:
            update = hospital.local_train(global_weights)
            start = time.time()
            proof = generate_proof(update, hospital.hospital_id, False)
            prover_time = time.time() - start
            prover_times.append(prover_time)
            updates.append(update)
            proofs.append(proof)
            print(
                f"Hospital {hospital.hospital_id} "
                f"proof generation time: {prover_time:.6f}s"
            )

        for update, proof in zip(updates, proofs):
            start = time.time()
            verify_proof(update, proof)
            verifier_time = time.time() - start
            verifier_times.append(verifier_time)
            print(
                f"Verification time: {verifier_time:.6f}s"
            )

        aggregator.aggregate(updates, proofs)

    print("\n=== RESULTS ===")
    print(f"Average Prover Time: {np.mean(prover_times):.6f}s")
    print(f"Average Verifier Time: {np.mean(verifier_times):.6f}s")


if __name__ == "__main__":
    run_experiment()