from federated.hospital_node import HospitalNode
from federated.aggregator import Aggregator
from federated.federated_training import federated_training
from data.synthetic_fhir_dataset import generate_synthetic_hospital_data

NUM_HOSPITALS = 3
FEATURE_DIM = 3
SAMPLES_PER_HOSPITAL = 200
NUM_ROUNDS = 5

def create_hospitals():
    hospitals = []

    for i in range(NUM_HOSPITALS):
        X, y = generate_synthetic_hospital_data(
            n_samples=SAMPLES_PER_HOSPITAL,
            n_features=FEATURE_DIM,
            hospital_bias=i
        )
        hospital = HospitalNode(hospital_id=i, X=X, y=y)
        hospitals.append(hospital)
    return hospitals

def main():

    print("\nStarting Federated Learning Experiment")
    print("--------------------------------------")
    hospitals = create_hospitals()
    aggregator = Aggregator(model_shape=(FEATURE_DIM,))
    federated_training(hospitals, aggregator, num_rounds=NUM_ROUNDS)
    print("\nTraining Finished.")
    print("Final Global Weights:")
    print(aggregator.global_weights)


if __name__ == "__main__":
    main()