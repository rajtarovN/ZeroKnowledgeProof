import matplotlib.pyplot as plt

from federated.hospital_node import HospitalNode
from federated.aggregator import Aggregator
from federated.federated_training import federated_training
from data.synthetic_fhir_dataset import generate_synthetic_hospital_data
from second_experiment.evaluation import evaluate_model

NUM_HOSPITALS = 3
FEATURE_DIM = 3
SAMPLES_PER_HOSPITAL = 200
NUM_ROUNDS = 5

def create_hospitals():
    hospitals = []

    for i in range(NUM_HOSPITALS):
        X, y = generate_synthetic_hospital_data(
            n_samples=SAMPLES_PER_HOSPITAL,
            hospital_bias=i
        )
        hospital = HospitalNode(hospital_id=i, X=X, y=y)
        hospitals.append(hospital)

    return hospitals


def main():
    print("\nStarting Federated Learning Experiment")
    print("--------------------------------------")
    hospitals = create_hospitals()
    X_test, y_test = generate_synthetic_hospital_data(
        n_samples=300,
        hospital_bias=99
    )

    aggregator = Aggregator(model_shape=(FEATURE_DIM,))
    accuracy_history = []

    for round_id in range(NUM_ROUNDS):
        print(f"\n--- Federated Round {round_id+1} ---")
        federated_training(hospitals, aggregator, num_rounds=1)
        global_weights = aggregator.get_global_weights()
        acc = evaluate_model(global_weights, X_test, y_test)
        print(f"Global accuracy: {acc:.3f}")
        accuracy_history.append(acc)

    print("\nTraining Finished.")
    print("Final Global Weights:")
    print(aggregator.global_weights)
    print("\nAccuracy History:")
    print(accuracy_history)

    plt.plot(accuracy_history)
    plt.xlabel("Federated Round")
    plt.ylabel("Accuracy")
    plt.title("Baseline Federated Learning Performance")
    plt.show()


if __name__ == "__main__":
    main()