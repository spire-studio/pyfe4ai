"""Identity-based IPFE over pairings in the standard model (``sife/ib_pairing``, experimental).

ET25 Sec. 3 (Edamura and Takayasu, PKC 2025) over the adaptively secure IPFE
of ACGU20 Sec. 3.2 with the identity encoding of its App. C.1. An encryptor
needs the public parameters and an identity string, nothing registered per
identity; the key generator issues a key for ``(identity, y)``, which opens
``<x, y>`` of the ciphertexts made for that identity and is refused on any
other identity's.

Security: simulation security for one challenge ciphertext, from SXDH in the
standard model; the composition of the two papers, and the condition it needs,
were checked by the library (experimental). A ciphertext holds
``2 + 3 (eta + 1)`` elements of G1 and names its identity; each decryption
computes a discrete log in a base of its own; the key generator holds every
identity's keys (key escrow).
"""

import json

import pyfe4ai


def main() -> None:
    x = [3, -1, 2, 5]
    y = [1, 2, 4, -1]
    kg, Scheme = pyfe4ai.create("sife/ib_pairing", eta=len(x), bound_x=10, bound_y=10)
    kg.setup()
    crypto = Scheme({"keys": {"pp": kg.get_public_parameters()}})

    ct = crypto.encrypt(x, identity="hospital-a")
    print("x =", x, " y =", y, " plain <x, y> =", sum(a * b for a, b in zip(x, y)))
    for identity in ("hospital-a", "hospital-b"):
        dk = kg.get_decryption_keys("sid_0", credentials={"identity": identity, "fusion_weight": y})
        try:
            print("key of {}: <x, y> = {}".format(identity, crypto.decrypt(ct, dk)))
        except pyfe4ai.FEKeyError:
            print("key of {}: refused (the ciphertext is for another identity)".format(identity))
    print("sizes: ciphertext {} B, key {} B, public parameters {} B (JSON)".format(
        len(json.dumps(ct)), len(json.dumps(dk)), len(json.dumps(kg.get_public_parameters()))))


if __name__ == "__main__":
    main()
