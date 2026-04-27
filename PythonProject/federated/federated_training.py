import numpy as np

def evaluate_global_loss(hospitals, global_weights):
    losses = []
    for hospital in hospitals:
        loss = hospital.compute_loss(global_weights)
        losses.append(loss)

    return np.mean(losses)

def federated_training(hospitals, aggregator, num_rounds=20):
    history = []

    for round_id in range(num_rounds):
        print(f"\n--- Federated Round {round_id + 1} ---")
        global_weights = aggregator.get_global_weights()
        updates = []
        proofs = []

        for hospital in hospitals:
            update, proof = hospital.send_update(global_weights)
            updates.append(update)
            proofs.append(proof)

            print(
                f"Hospital {hospital.hospital_id} "
                f"update norm={proof['update_norm']:.4f}"
            )

        new_global_weights = aggregator.aggregate(updates, proofs)
        loss = evaluate_global_loss(hospitals, new_global_weights)
        history.append(loss)
        print(f"Global loss: {loss:.4f}")

    return history