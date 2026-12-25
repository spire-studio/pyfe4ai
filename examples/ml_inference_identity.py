"""Identity-gated linear inference through the ML adapter (``sife/ib_pairing``, experimental).

A client encrypts its feature vector for its own identity with the public
parameters alone (``encrypt_features(..., identity=)``); the score of a model is
released only through a key issued for that identity
(``compute_linear(..., identity=)``), and a key of another identity is refused.
The wrapper plays the key generator here (it holds the master key): pass the
identity verified for the requester. Both identity-based schemes are
single-input, so this is for inference, not for gradient aggregation.
"""

import numpy as np

import pyfe4ai
from pyfe4ai.ml import FESchemeWrapper, compute_linear, encrypt_features


def main() -> None:
    x = np.array([3.5, 1.2, 0.8])
    w = np.array([0.5, -1.0, 2.0])
    wrapper = FESchemeWrapper("sife", "ib_pairing", {"eta": 3, "bound_x": 100, "bound_y": 100}, precision=1)
    enc = encrypt_features(x, wrapper, identity="hospital-a")
    print("plain score = {:.2f}".format(float(np.dot(x, w))))
    for identity in ("hospital-a", "hospital-b"):
        try:
            print("key of {}: score = {:.2f}".format(identity, compute_linear(enc, wrapper, w, identity=identity)))
        except pyfe4ai.FEKeyError:
            print("key of {}: refused (the features are encrypted for another identity)".format(identity))


if __name__ == "__main__":
    main()
