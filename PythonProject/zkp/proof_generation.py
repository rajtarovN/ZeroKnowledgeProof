import hashlib
import numpy as np

def generate_proof(hospital_id, update, use_commitment=True):
    proof = {
        "hospital_id": hospital_id,
        "update_norm": float(np.linalg.norm(update)),
        "statement": "valid_local_training"
    }
    if use_commitment:
        update_bytes = update.tobytes()
        proof["commitment"] = hashlib.sha256(update_bytes).hexdigest()

    return proof
