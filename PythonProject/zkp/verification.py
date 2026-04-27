
def verify_proof(update, proof):
    if proof["statement"] != "valid_local_training":
        return False

    if proof["update_norm"] > 1000:
        return False

    return True