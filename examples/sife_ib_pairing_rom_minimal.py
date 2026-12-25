"""Identity-based IPFE over pairings, tight in the random-oracle model (``sife/ib_pairing_rom``, experimental).

ET25 Sec. 5 (Edamura and Takayasu, PKC 2025) on BLS12-381. An encryptor needs
the public parameters and an identity string, nothing registered per identity;
the key generator issues a key for ``(identity, y)``, which opens ``<x, y>`` of
the ciphertexts made for that identity and is refused on any other identity's.

The paper's group is symmetric; on the asymmetric BLS12-381 the proof rests on
an asymmetric DBDH assumption of our own reading (``a`` given in both groups),
which is why the scheme is experimental. A ciphertext holds ``eta + 1``
elements of GT (576 bytes each) and names its identity; the key generator
holds every identity's keys (key escrow).
"""

import json

import pyfe4ai


def main() -> None:
    x = [3, -1, 2, 5]
    y = [1, 2, 4, -1]
    kg, Scheme = pyfe4ai.create("sife/ib_pairing_rom", eta=len(x), bound_x=10, bound_y=10)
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
