"""Encrypted federated training on real data with ``mcfe/ring_lwe``.

Three hospitals train a logistic regression on the Wisconsin breast-cancer data (scikit-learn's bundled copy:
569 tumours, 30 features; 80 % for training, split at random among the hospitals, 20 % for testing). Every round
each hospital encrypts the gradient of its own rows under the round's label; the server decrypts the sum of the
three gradients only, the value plain federated gradient descent hands it, and updates the model. The script
compares the result with the same rounds in the clear and with scikit-learn on the pooled data.

Needs scikit-learn (``pip install scikit-learn``). About 12 seconds with the native extension (one thread, Apple
M2 Max); much slower on the Python backend.

Read before use (``docs/api/ml.rst``, ``docs/security.rst``):

* one ``FESchemeWrapper`` plays every party here and holds the master key: for experiments and measurements,
  not a deployment;
* the server learns each round's sum of gradients, and what that sum leaks (as in plain federated learning) is
  not hidden by the encryption;
* a hospital encrypts once per label: each round takes a new label;
* gradients are rounded to 4 decimal places (``precision=4``) and clipped to [-1, 1] (``bound_x`` = 10^4).
"""

import json
import tempfile
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient

HOSPITALS = ["hospital_a", "hospital_b", "hospital_c"]
ROUNDS = 200
LEARNING_RATE = 1.0


def main() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr = np.hstack([scaler.transform(Xtr), np.ones((len(Xtr), 1))])      # a constant column for the bias
    Xte = np.hstack([scaler.transform(Xte), np.ones((len(Xte), 1))])
    rows = dict(zip(HOSPITALS, np.array_split(np.random.default_rng(0).permutation(len(Xtr)), len(HOSPITALS))))

    def local_gradient(w, idx):
        """The gradient of the logistic loss on one hospital's rows, divided by the size of the whole training
        set (so that the three of them add up to the full-batch gradient), clipped to [-1, 1]."""
        p = 1.0 / (1.0 + np.exp(-Xtr[idx] @ w))
        return np.clip(Xtr[idx].T @ (p - ytr[idx]) / len(Xtr), -1.0, 1.0)

    w = np.zeros(Xtr.shape[1])
    enc_ms, agg_ms = [], []
    # the key generator's record (parameters and master key) in a directory of its own, not in the user's
    # parameter cache; a real deployment keeps it
    with tempfile.TemporaryDirectory() as state:
        wrapper = FESchemeWrapper(
            "mcfe", "ring_lwe",
            {"n": len(HOSPITALS), "lst_nid": HOSPITALS, "eta": 1, "bound_x": 10**4, "bound_y": 1,
             "security_profile": "standard", "cache_dir": state},
            precision=4,
        )
        for t in range(ROUNDS):
            label = "round-{}".format(t)
            grads = {h: local_gradient(w, rows[h]) for h in HOSPITALS}
            enc = {}
            for h in HOSPITALS:                 # each hospital, on its own machine
                t0 = time.perf_counter()
                enc[h] = encrypt_gradient(grads[h], wrapper, nid=h, label=label)
                enc_ms.append(1000 * (time.perf_counter() - t0))
            t0 = time.perf_counter()            # the server: the sum of the three gradients, nothing else
            g = aggregate_gradients(enc, wrapper, {h: 1 for h in HOSPITALS}, label=label)
            agg_ms.append(1000 * (time.perf_counter() - t0))
            # the sum is exact up to the rounding of each gradient to 4 decimal places
            assert np.abs(g - sum(grads.values())).max() <= len(HOSPITALS) * 0.5e-4 + 1e-9
            w -= LEARNING_RATE * g

    # the same rounds in the clear, and scikit-learn on the pooled data
    wp = np.zeros(Xtr.shape[1])
    for _ in range(ROUNDS):
        wp -= LEARNING_RATE * sum(local_gradient(wp, rows[h]) for h in HOSPITALS)
    sk = LogisticRegression(max_iter=1000).fit(Xtr[:, :-1], ytr)

    pred, pred_plain = Xte @ w >= 0, Xte @ wp >= 0
    ct_kb = len(json.dumps(enc[HOSPITALS[0]].to_dict())) / 1000
    print("training rows per hospital: {}".format(", ".join("{} {}".format(h, len(rows[h])) for h in HOSPITALS)))
    print("encrypted federated training, {} rounds: test accuracy {:.3f}".format(ROUNDS, (pred == yte).mean()))
    print("the same rounds in the clear: test accuracy {:.3f}, same predictions on {}/{} test rows".format(
        (pred_plain == yte).mean(), int((pred == pred_plain).sum()), len(yte)))
    print("scikit-learn on the pooled data: test accuracy {:.3f}".format(sk.score(Xte[:, :-1], yte)))
    print("per round: {:.1f} ms to encrypt per hospital, {:.1f} ms to decrypt the sum; "
          "ciphertext {:.0f} KB per hospital (JSON)".format(np.median(enc_ms), np.median(agg_ms), ct_kb))


if __name__ == "__main__":
    main()
