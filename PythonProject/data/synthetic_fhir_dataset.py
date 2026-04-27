import random
import pandas as pd
import numpy as np

def generate_patient(id):
    return {
        "id": id,
        "age": random.randint(20, 90),
        "gender": random.choice(["male", "female"])
    }

def generate_observation(patient):
    glucose = random.uniform(4, 12)
    bmi = random.uniform(18, 40)

    return {
        "patient_id": patient["id"],
        "age": patient["age"],
        "glucose": glucose,
        "bmi": bmi,
        "risk": 1 if glucose > 8 or bmi > 30 else 0
    }

def generate_dataset(n=500):
    data = []

    for i in range(n):
        patient = generate_patient(f"p{i}")
        obs = generate_observation(patient)
        data.append(obs)

    return pd.DataFrame(data)

def generate_synthetic_hospital_data(
    n_samples=200,
    n_features=5,
    hospital_bias=0
):

    df = generate_dataset(n_samples)

    df["age"] += hospital_bias * 2
    df["glucose"] += hospital_bias * 0.5

    X = df[["age", "glucose", "bmi"]].values

    y = df["risk"].values

    return X, y