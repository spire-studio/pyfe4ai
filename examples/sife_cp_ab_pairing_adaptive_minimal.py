"""Adaptively secure ciphertext-policy attribute-based IPFE (``sife/cp_ab_pairing_adaptive``, experimental).

ACGU20 Sec. 3.2 (Fig. 7) with the function encoding of App. C.4 for read-once
span programs. A key whose attributes satisfy the policy opens ``<x, y>``, and
a key whose attributes do not satisfy the policy is refused.

Unlike ``sife/cp_ab_pairing`` (selective), the security notion is adaptive
(AD-IND): the policy and the plaintexts of the challenge may be chosen after
the public parameters and some keys are seen. The price is size: a ciphertext
holds ``2 + 3 eta (rows + 1)`` group elements and the public parameters grow
with ``eta``, so keep ``eta`` small.
"""

import json

import pyfe4ai


def main() -> None:
    x = [3, -1, 2]
    y = [1, 2, 4]
    config = {
        "eta": len(x),
        "bound_x": 10,
        "bound_y": 10,
        "universe": ["org:A", "role:auditor", "role:regulator"],
        "max_columns": 4,
        "max_copies": 2,
    }
    kg, Scheme = pyfe4ai.create("sife/cp_ab_pairing_adaptive", config)
    kg.setup()
    crypto = Scheme({"keys": {"pp": kg.get_public_parameters()}})

    policy = "and(org:A, or(role:auditor, role:regulator))"
    ct = crypto.encrypt(x, policy=policy)
    print("x =", x, " y =", y, " plain <x, y> =", sum(a * b for a, b in zip(x, y)))
    print("policy:", policy)
    for attributes in (["org:A", "role:regulator"], ["org:A"]):
        dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": y, "attributes": attributes})
        try:
            print("key for {}: <x, y> = {}".format(attributes, crypto.decrypt(ct, dk)))
        except pyfe4ai.FEKeyError:
            print("key for {}: refused (the attributes do not satisfy the policy)".format(attributes))
    print("sizes: ciphertext {} B, key {} B, public parameters {} B (JSON)".format(
        len(json.dumps(ct)), len(json.dumps(dk)), len(json.dumps(kg.get_public_parameters()))))


if __name__ == "__main__":
    main()
