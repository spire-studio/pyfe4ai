"""Encrypted inference of a small classifier with bounded-key FE (``bcfe/gc_ristretto255``, experimental).

A model owner holds a network with one hidden ReLU layer (4 features, 8 hidden units, 3 classes). A data
owner encrypts its features; the model owner, with the key of its weights, decrypts the predicted class and
learns nothing else about the features. A key authority issues the key (the key is the model) and signs the
list of the keys' public slots; the data owner pins the authority's verification key, obtained once over a
channel it trusts, and encrypts only to a slot list signed under it.

Read before use (``pyfe4ai.ml.circuit_inference`` and ``docs/security.rst``, "Bounded-key FE"):

* the model owner learns its own weights (the key carries them) and the authority sees them at issuance:
  the scheme hides the features from the model owner and the weights from the data owner;
* a key opens only ciphertexts made after its slot existed: issue the model's key first, then hand the
  public parameters to the data owners;
* every slot a ciphertext is encrypted to gets a prediction of its own model: a data owner selects the
  slots it accepts (``slots=``);
* the data owner is assumed honest, and a prediction is NOT authenticated: a data owner who garbles
  dishonestly makes the model owner decrypt any class it wants; do not send predictions or failures back to
  it unless that is the purpose;
* the circuit fixes the architecture, not the weights: crafted weights (or several slots) read features
  out, and only the authority sees the weights it issues, so the authority vets them and the data owner
  encrypts to the slots it accepts;
* sizes: about a megabyte per slot for a logistic regression over 100 features; small models only;
* classical security only: a ciphertext recorded today gives the features up to a future quantum computer.

Weights and features are floats, rounded to fixed point (here 4 fractional bits, 8-bit words; the
activations saturate at 8 bits): ``CircuitModel.predict_plain`` gives the same fixed-point prediction in the
clear, to compare with the float model before issuing.
"""

import tempfile

import numpy as np

import pyfe4ai
from pyfe4ai.ml import CircuitModel, encrypt_model_input, issue_model_key, predict

#: The model owner's float weights (rows of W1 and W2 per unit, as torch.nn.Linear stores them).
W1 = np.array([[0.75, -0.5, 1.25, 0.5], [-1.0, 0.25, 0.5, -0.75], [0.5, 1.0, -0.25, 0.0],
               [0.0, -0.75, 1.5, 1.0], [1.25, 0.5, 0.0, -0.5], [-0.5, -0.5, -1.0, 0.75],
               [0.25, 1.5, 0.5, -1.25], [-0.75, 0.0, 0.75, 1.5]])
B1 = np.array([0.25, -0.5, 0.0, 0.5, -0.25, 0.75, 0.0, -0.5])
W2 = np.array([[1.0, -0.5, 0.75, -1.0, 1.25, 0.0, 0.5, -0.75],
               [-0.5, 1.0, 0.25, 0.5, -0.75, 1.25, 0.0, 0.5],
               [0.25, -0.25, -1.0, 1.5, 0.0, -0.5, 0.75, 1.0]])
B2 = np.array([0.0, 0.25, -0.25])
SAMPLES = {
    "sample 1": [1.5, -0.25, 0.5, -1.0],
    "sample 2": [-0.75, 1.25, -1.5, 0.5],
    "sample 3": [0.25, -1.0, 1.75, 1.25],
}


def float_prediction(x) -> int:
    hidden = np.maximum(W1 @ np.asarray(x) + B1, 0.0)
    return int(np.argmax(W2 @ hidden + B2))


def main() -> None:
    # --- the public model: the architecture and the fixed-point scales (not the weights)
    model = CircuitModel.mlp(n_features=4, hidden=8, n_classes=3)
    params = {"w1": W1, "b1": B1, "w2": W2, "b2": B2}

    with tempfile.TemporaryDirectory() as state:
        # --- the key authority, for the model's circuit. Its state lives in <cache_dir>/authority/bcfe/...;
        # a real authority keeps that directory (it holds the slot secrets and its signing key).
        kg, _ = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model.circuit, max_keys=2, cache_dir=state)
        kg.setup()

        # --- the model owner gets the key of its weights (h1: the authority makes it). The requester id is
        # the one your application authenticated.
        key = issue_model_key(kg, model, params, requester="svc-model-owner", label="classifier-v1")

        # --- the public parameters list the model's slot (not its weights), signed by the authority; its
        # verification key reaches the data owners once, over a channel they trust
        pp = kg.get_public_parameters()
        authority_vk = kg.verification_key

        for name, x in SAMPLES.items():
            # the data owner encrypts its features, only to a slot list signed under the pinned key
            enc = encrypt_model_input(x, model, pp, authority_vk=authority_vk, security_profile="standard")
            # the model owner decrypts the predicted class, and nothing else about x
            label = predict(enc, model, key, pp)
            assert label == model.predict_plain(params, x)
            print("{}: class {} (the float model: class {})".format(name, label, float_prediction(x)))

        # --- a key issued later does not open a ciphertext made before its slot existed
        later = issue_model_key(kg, model, {**params, "b2": B2 + 0.5}, requester="svc-model-owner-2")
        try:
            predict(enc, model, later, kg.get_public_parameters())
        except pyfe4ai.FEKeyError:
            print("a key issued after the ciphertext: refused (the data owner encrypts again)")
        else:
            raise SystemExit("a key opened a ciphertext made before its slot existed")


if __name__ == "__main__":
    main()
