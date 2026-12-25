"""Policy-gated linear inference with the two adaptive attribute-based schemes (experimental).

Ciphertext-policy (``sife/cp_ab_pairing_adaptive``): a data owner encrypts a
feature vector under a policy over attribute labels; a model holder whose key
carries attributes that satisfy the policy computes the score ``<x, w>`` and
learns nothing else about ``x``. Key-policy (``sife/kp_ab_pairing_adaptive``,
NPP22 Sec. 4 with the boxed components): the features carry attributes and the
key of the weights a policy. A key whose policy and attributes do not fit is
refused.

The scheme is the adaptively secure construction of ACGU20 Sec. 3.2 with the
function encoding of App. C.4 (experimental). Its ciphertext holds
``2 + 3 eta (rows + 1)`` group elements: keep the feature vector short (tens
of entries).

    Data owner                       Model holder (attributes)
    ----------                       -------------------------
    x = [3.5, 1.2, 0.8]
    enc_x = encrypt(x, policy)
           ──enc_x──►
                                     w = [0.5, -1.0, 2.0]
                                     score = <x, w> if attributes satisfy policy
"""

import numpy as np

import pyfe4ai
from pyfe4ai.ml import FESchemeWrapper, compute_linear, encrypt_features


def main() -> None:
    features = np.array([3.5, 1.2, 0.8])
    model_weights = np.array([0.5, -1.0, 2.0])
    policy = "and(purpose:diagnosis, or(org:hospital, org:lab))"

    # --- set-up by a trusted key authority ---
    wrapper = FESchemeWrapper(
        "sife",
        "cp_ab_pairing_adaptive",
        keygen_config={
            "eta": len(features),
            "bound_x": 100,       # |quantized feature| <= 100 at precision 1
            "bound_y": 100,
            "universe": ["purpose:diagnosis", "purpose:marketing", "org:hospital", "org:lab"],
            "max_columns": 4,     # the public parameters grow with eta * (max_columns + slots)
            "max_copies": 1,
        },
        precision=1,
    )

    # --- data owner: encrypt under the policy ---
    enc = encrypt_features(features, wrapper, policy=policy)

    expected = float(np.dot(features, model_weights))
    print("policy:", policy)
    print("plaintext <x, w> =", round(expected, 6))
    for attributes in (["purpose:diagnosis", "org:lab"], ["purpose:marketing", "org:lab"]):
        try:
            score = compute_linear(enc, wrapper, model_weights, attributes=attributes)
            print("key for {}: score = {}".format(attributes, round(score, 6)))
        except pyfe4ai.FEKeyError:
            print("key for {}: refused (the attributes do not satisfy the policy)".format(attributes))

    # --- key-policy: the attributes on the features, the policy on the key ---
    kp = FESchemeWrapper("sife", "kp_ab_pairing_adaptive",
                         keygen_config={"eta": len(features), "bound_x": 100, "bound_y": 100}, precision=1)
    enc = encrypt_features(features, kp, attributes=["purpose:diagnosis", "org:hospital"])
    for key_policy in (policy, "and(purpose:marketing, org:hospital)"):
        try:
            score = compute_linear(enc, kp, model_weights, policy=key_policy)
            print("key-policy {}: score = {}".format(key_policy, round(score, 6)))
        except pyfe4ai.FEKeyError:
            print("key-policy {}: refused (the attributes do not satisfy the policy)".format(key_policy))


if __name__ == "__main__":
    main()
