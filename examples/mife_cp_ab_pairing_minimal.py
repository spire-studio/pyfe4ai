"""Multi-input IPFE with a ciphertext policy per slot (``mife/cp_ab_pairing``, experimental).

ACGU20 Sec. 6 (Fig. 13) over the scheme of Sec. 3.1: each slot encrypts its
vector with its own key under the policy fixed for it at setup; a functional
key for some slots opens ``sum_j <x_j, y_j>`` over their ciphertexts. The key
authority issues no key whose attributes fail a slot's policy.

The scheme has **no labels**: one key opens any combination of the slots'
ciphertexts, so ciphertexts of different rounds mix, and the difference of two
ciphertexts of one slot is read. That is why it is not for federated
aggregation (use an MCFE scheme there); the last lines show it.
"""

import pyfe4ai


def main() -> None:
    config = {
        "n": 3,
        "eta": 2,
        "bound_x": 10,
        "bound_y": 10,
        "universe": ["org:A", "org:B", "role:auditor"],
        "policies": {"nid_0": "org:A", "nid_1": "and(org:A, role:auditor)", "nid_2": "or(org:B, role:auditor)"},
    }
    kg, Scheme = pyfe4ai.create("mife/cp_ab_pairing", config)
    kg.setup()
    pp = kg.get_public_parameters()
    clients = {nid: Scheme({"keys": {"pp": pp, "sk": kg.get_private_keys(nid)}}) for nid in kg.lst_nid}
    decryptor = Scheme({"keys": {"pp": pp}})

    xs = {"nid_0": [1, 2], "nid_1": [3, -4], "nid_2": [5, 6]}
    ys = {"nid_0": [1, 1], "nid_1": [2, 1], "nid_2": [-1, 1]}
    attributes = {"nid_0": ["org:A"], "nid_1": ["org:A", "role:auditor"], "nid_2": ["role:auditor"]}
    cts = {nid: clients[nid].encrypt(xs[nid]) for nid in kg.lst_nid}
    dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": ys, "attributes": attributes})
    print("sum_j <x_j, y_j> =", decryptor.decrypt(cts, dk))

    try:
        kg.get_decryption_keys("sid_1", credentials={"fusion_weight": {"nid_1": [1, 1]},
                                                     "attributes": {"nid_1": ["org:A"]}})
    except pyfe4ai.FEKeyError:
        print("key for slot nid_1 with ['org:A']: refused (the attributes do not satisfy the policy)")

    # no labels: a later ciphertext of slot nid_0 combines with the others, and the difference leaks
    later = clients["nid_0"].encrypt([4, 2])
    mixed = decryptor.decrypt(dict(cts, nid_0=later), dk)
    print("with a later ciphertext of nid_0:", mixed, "-> difference", mixed - decryptor.decrypt(cts, dk))


if __name__ == "__main__":
    main()
