"""Encrypted diagnosis on real data: a risk score per patient (``sife/ring_lwe``) or the diagnosis only
(``bcfe/gc_ristretto255``, experimental).

A model owner holds a logistic regression trained with scikit-learn on the Wisconsin breast-cancer data
(scikit-learn's bundled copy: 569 tumours, 30 features); a hospital holds the 114 test patients' features. In
both variants the model owner does not see the features. They differ in what it gets:

* inner-product FE: a functional key for the model's weights decrypts each patient's score ``<x, w> + b`` (the
  logit); one ciphertext holds up to ``ring_n`` patients (8192 here), so the batch is cheap;
* bounded-key FE: the key of the weights decrypts the 0 / 1 decision of the circuit and nothing else; one
  ciphertext per patient.

Needs scikit-learn (``pip install scikit-learn``). About 7 seconds with the native extension (one thread, Apple
M2 Max); much slower on the Python backend.

Read before use (``docs/security.rst``; for the second variant also "Bounded-key FE" there and
``bcfe_ml_inference.py``):

* the key authority sees the weights it issues a key for, and the decryptor knows them (it passes them to
  ``decrypt``; the circuit key carries them);
* scores leak more than decisions: each inner-product key gives one linear function of every patient's
  features, so keys for 30 independent weight vectors give the features away (the authority decides which keys
  it issues), and a score near 0 tells the model owner the patient is a borderline case;
* the bounded-key scheme assumes the hospital encrypts honestly, and its decision is not authenticated; its key
  opens only ciphertexts made after the key was issued, and an authority issues at most ``max_keys`` keys;
* features are fixed point: two decimal places for the inner product (after standardising, clipped to +-15),
  the circuit's 8-bit format for the bounded-key scheme (clipped to its range).
"""

import json
import tempfile
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import pyfe4ai
from pyfe4ai.ml import CircuitModel, ModelInputEncryptor, issue_model_key, predict

#: Fixed point of the inner-product variant: two decimal places.
S = 100


def scores_with_inner_product_fe(clf, Xte, yte) -> None:
    xq = np.round(np.clip(Xte, -15, 15) * S).astype(int)
    xq = np.hstack([xq, np.full((len(xq), 1), S)])                         # a constant feature carries the bias
    wq = np.round(np.append(clf.coef_[0], clf.intercept_[0]) * S).astype(int)

    # --- the key authority; its record (parameters and master key) in a directory of its own, not in the user's
    # parameter cache: a real authority keeps it
    with tempfile.TemporaryDirectory() as state:
        kg, SIFE = pyfe4ai.create("sife/ring_lwe", {"eta": xq.shape[1], "bound_x": 15 * S,
                                                    "bound_y": int(np.abs(wq).max()),
                                                    "security_profile": "standard", "cache_dir": state})
        kg.setup()
        pp = kg.get_public_parameters()
        ek = kg.get_private_keys()              # the encryption key: public (Ring-LWE public-key IPFE)
        dk = kg.get_decryption_keys("risk-model", credentials={"fusion_weight": wq.tolist()})

    # --- the hospital: one ciphertext for the whole batch, one patient per column
    hospital = SIFE({"keys": {"pp": pp, "sk": ek}})
    t0 = time.perf_counter()
    ct = hospital.encrypt(xq.T.tolist())
    enc_ms = 1000 * (time.perf_counter() - t0)

    # --- the model owner: <x, w> for every patient, nothing else about x
    model_owner = SIFE({"keys": {"pp": pp}})
    t0 = time.perf_counter()
    scores = np.array(model_owner.decrypt(ct, dk, wq.tolist()))
    dec_ms = 1000 * (time.perf_counter() - t0)
    assert (scores == xq @ wq).all()            # exact: the inner products of the fixed-point values

    logits = scores / S**2
    pred, pred_float = (logits >= 0).astype(int), clf.predict(Xte)
    print("inner-product FE (sife/ring_lwe): {} patients in one ciphertext (up to {}), {:.1f} MB (JSON)".format(
        len(xq), pp["ring_n"], len(json.dumps(ct)) / 1e6))
    print("  the model owner gets a risk score per patient: accuracy {:.3f}, same predictions as the float model "
          "on {}/{} patients, largest score difference {:.3f}".format(
              (pred == yte).mean(), int((pred == pred_float).sum()), len(pred),
              np.abs(logits - clf.decision_function(Xte)).max()))
    print("  {:.0f} ms to encrypt, {:.0f} ms to decrypt the batch".format(enc_ms, dec_ms))


def decisions_with_bounded_key_fe(clf, Xte, yte) -> None:
    model = CircuitModel.logistic_regression(n_features=Xte.shape[1])      # public: the architecture, 8-bit
    params = {"weights": clf.coef_[0], "bias": clf.intercept_[0]}

    with tempfile.TemporaryDirectory() as state:
        # --- the key authority (a real one keeps its state directory: the slot secrets and its signing key)
        kg, _ = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model.circuit, max_keys=1, cache_dir=state)
        kg.setup()
        key = issue_model_key(kg, model, params, requester="diagnosis-model")   # the model owner's key
        pp, authority_vk = kg.get_public_parameters(), kg.verification_key

        # --- the hospital pins the authority's verification key; one ciphertext per patient
        hospital = ModelInputEncryptor(model, authority_vk=authority_vk, security_profile="standard")
        pred, enc_ms, dec_ms = [], [], []
        for x in Xte:
            t0 = time.perf_counter()
            enc = hospital.encrypt(x, pp, clip=True)
            enc_ms.append(1000 * (time.perf_counter() - t0))
            # --- the model owner: the decision 0 / 1, nothing else
            t0 = time.perf_counter()
            pred.append(predict(enc, model, key, pp))
            dec_ms.append(1000 * (time.perf_counter() - t0))
            assert pred[-1] == model.predict_plain(params, x, clip=True)  # the circuit in the clear
        pred = np.array(pred)

    print("bounded-key FE (bcfe/gc_ristretto255): one ciphertext per patient, {:.0f} KB (JSON)".format(
        len(json.dumps(enc.to_dict())) / 1000))
    print("  the model owner gets the decision 0 / 1 only: accuracy {:.3f}, same predictions as the float model "
          "on {}/{} patients".format((pred == yte).mean(), int((pred == clf.predict(Xte)).sum()), len(pred)))
    print("  {:.1f} ms to encrypt, {:.1f} ms to decrypt per patient (medians)".format(
        np.median(enc_ms), np.median(dec_ms)))


def main() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)                  # the model owner's model
    print("float model: test accuracy {:.3f} on {} patients".format(clf.score(Xte, yte), len(Xte)))
    scores_with_inner_product_fe(clf, Xte, yte)
    decisions_with_bounded_key_fe(clf, Xte, yte)


if __name__ == "__main__":
    main()
