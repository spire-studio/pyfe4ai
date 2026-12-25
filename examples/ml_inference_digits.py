"""Encrypted handwritten-digit recognition on real data: ten class scores per image (``sife/ring_lwe``, ten
functional keys) or the recognised digit only (``bcfe/gc_ristretto255``, experimental, a 64-16-10 network).

scikit-learn's bundled digits data: 1797 images of 8 x 8 pixels, values 0 to 16; 360 of them for testing. A
phone encrypts its images; a server recognises the digits without seeing the pixels.

* inner-product FE: a 10-class logistic regression; one functional key per class decrypts that class's score of
  every image; one ciphertext holds all 360 images (up to ``ring_n``); the server takes the largest score;
* bounded-key FE: a network with one hidden ReLU layer of 16 units (scikit-learn's ``MLPClassifier``); its key
  decrypts the predicted digit and nothing else; one ciphertext per image, about 5 MB and about a second per
  image, so by default only the first 20 test images (``--mlp-images 360`` for all of them).

Needs scikit-learn (``pip install scikit-learn``). About 30 seconds with the native extension (one thread, Apple
M2 Max, 20 images for the network); much slower on the Python backend.

Read before use (``docs/security.rst``; for the second variant also "Bounded-key FE" there and
``bcfe_ml_inference.py``): ten scores reveal more than one digit, and the inner-product variant is linear only;
the bounded-key variant assumes the phone encrypts honestly, does not authenticate the digit, and its key opens
only ciphertexts made after it was issued (issue the model's key first).
"""

import argparse
import json
import tempfile
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

import pyfe4ai
from pyfe4ai.ml import CircuitModel, ModelInputEncryptor, issue_model_key, predict

#: Fixed point of the inner-product weights: three decimal places.
S = 1000


def class_scores_with_inner_product_fe(clf, Xte, yte) -> None:
    # weights per raw pixel value (the model was trained on pixels / 16), the bias in the last column
    W = np.round(np.hstack([clf.coef_ / 16, clf.intercept_[:, None]]) * S).astype(int)    # 10 x 65
    xq = np.hstack([Xte, np.ones((len(Xte), 1))]).astype(int)                            # 360 x 65, pixels 0..16

    # --- the key authority: one functional key per class; its record (parameters and master key) in a directory
    # of its own, not in the user's parameter cache: a real authority keeps it
    with tempfile.TemporaryDirectory() as state:
        kg, SIFE = pyfe4ai.create("sife/ring_lwe", {"eta": W.shape[1], "bound_x": 16,
                                                    "bound_y": int(np.abs(W).max()),
                                                    "security_profile": "standard", "cache_dir": state})
        kg.setup()
        pp, ek = kg.get_public_parameters(), kg.get_private_keys()     # the encryption key is public
        keys = [kg.get_decryption_keys("class-{}".format(c), credentials={"fusion_weight": W[c].tolist()})
                for c in range(10)]

    # --- the phone: one ciphertext for all images, one image per column
    phone = SIFE({"keys": {"pp": pp, "sk": ek}})
    t0 = time.perf_counter()
    ct = phone.encrypt(xq.T.tolist())
    enc_ms = 1000 * (time.perf_counter() - t0)

    # --- the server: ten scores per image, then the largest
    server = SIFE({"keys": {"pp": pp}})
    t0 = time.perf_counter()
    scores = np.array([server.decrypt(ct, keys[c], W[c].tolist()) for c in range(10)])  # 10 x 360
    dec_ms = 1000 * (time.perf_counter() - t0)
    assert (scores == W @ xq.T).all()           # exact: the inner products of the fixed-point values
    pred = scores.argmax(axis=0)

    print("inner-product FE (sife/ring_lwe), 10 keys: {} images in one ciphertext, {:.1f} MB (JSON)".format(
        len(xq), len(json.dumps(ct)) / 1e6))
    print("  the server gets 10 class scores per image: accuracy {:.3f}, same predictions as the float model "
          "on {}/{} images".format((pred == yte).mean(), int((pred == clf.predict(Xte / 16)).sum()), len(pred)))
    print("  {:.0f} ms to encrypt the batch, {:.0f} ms to decrypt it with the 10 keys".format(enc_ms, dec_ms))


def digit_with_bounded_key_fe(mlp, Xte, yte, n_images: int) -> None:
    model = CircuitModel.mlp(n_features=64, hidden=16, n_classes=10, weight_frac_bits=5)   # public: 64-16-10
    params = {"w1": mlp.coefs_[0].T, "b1": mlp.intercepts_[0], "w2": mlp.coefs_[1].T, "b2": mlp.intercepts_[1]}

    with tempfile.TemporaryDirectory() as state:
        # --- the key authority (a real one keeps its state directory: the slot secrets and its signing key)
        kg, _ = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model.circuit, max_keys=1, cache_dir=state)
        kg.setup()
        key = issue_model_key(kg, model, params, requester="digit-model")      # the server's key
        pp, authority_vk = kg.get_public_parameters(), kg.verification_key

        # --- the phone pins the authority's verification key; one ciphertext per image
        phone = ModelInputEncryptor(model, authority_vk=authority_vk, security_profile="standard")
        pred, enc_ms, dec_ms = [], [], []
        for x in Xte[:n_images] / 16:
            t0 = time.perf_counter()
            enc = phone.encrypt(x, pp)
            enc_ms.append(1000 * (time.perf_counter() - t0))
            # --- the server: the digit, nothing else
            t0 = time.perf_counter()
            pred.append(predict(enc, model, key, pp))
            dec_ms.append(1000 * (time.perf_counter() - t0))
            assert pred[-1] == model.predict_plain(params, x)      # the circuit in the clear
        pred = np.array(pred)

    float_pred = mlp.predict(Xte[:n_images] / 16)
    print("bounded-key FE (bcfe/gc_ristretto255), MLP 64-16-10: one ciphertext per image, {:.1f} MB (JSON)".format(
        len(json.dumps(enc.to_dict())) / 1e6))
    print("  the server gets the digit only: {}/{} of the first {} test images right, same predictions as the "
          "float network on {}/{}".format(int((pred == yte[:n_images]).sum()), n_images, n_images,
                                         int((pred == float_pred).sum()), n_images))
    print("  {:.0f} ms to encrypt, {:.0f} ms to decrypt per image (medians)".format(
        np.median(enc_ms), np.median(dec_ms)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Encrypted digit recognition: ten class scores per image "
                                                 "(sife/ring_lwe) or the digit only (bcfe/gc_ristretto255).")
    parser.add_argument("--mlp-images", type=int, default=20,
                        help="test images for the bounded-key network (default 20, at most 360)")
    args = parser.parse_args()

    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    clf = LogisticRegression(max_iter=2000).fit(Xtr / 16, ytr)
    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0).fit(Xtr / 16, ytr)
    print("float models: logistic regression {:.3f}, MLP {:.3f} test accuracy on {} images".format(
        clf.score(Xte / 16, yte), mlp.score(Xte / 16, yte), len(Xte)))
    class_scores_with_inner_product_fe(clf, Xte, yte)
    digit_with_bounded_key_fe(mlp, Xte, yte, max(1, min(args.mlp_images, len(Xte))))


if __name__ == "__main__":
    main()
