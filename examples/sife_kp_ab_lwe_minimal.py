"""Key-policy attribute-based inner-product FE from LWE: sife/kp_ab_lwe (experimental, toy parameters only).

PD21 Sec. 4 (LATINCRYPT 2021) with the evaluation algorithms of BGG+14: the key
centre fixes a universe of attribute labels; an encryptor encrypts a vector for
a set of those labels with the public parameters alone; a key for (policy, y)
decrypts <x, y> of the ciphertexts whose labels satisfy the policy, and no
others.

Toy only: at 128-bit parameters the public key would hold hundreds of
gigabytes, so ``security_profile="standard"`` refuses the scheme. The project's security
argument covers one policy that accepts the challenge ciphertext's labels (with any
number of keys for it). For attribute-based access control in practice use
``sife/kp_ab_pairing``. Read *Attribute-based IPFE from LWE* in
``docs/security.rst`` before use.
"""

import pyfe4ai


def main() -> None:
    # --- the key centre: a fixed universe of labels ---
    kg, SIFEKPABLWE = pyfe4ai.create("sife/kp_ab_lwe", universe=["org:lab", "role:analyst", "role:auditor"],
                                     max_depth=2, eta=3, bound_x=10, bound_y=10)
    kg.setup()
    pp = kg.get_public_parameters()
    print("universe:", ", ".join(pp["universe"]), " q of", int(pp["q"]).bit_length(), "bits")

    encryptor = SIFEKPABLWE({"keys": {"pp": pp}})
    x, y = [3, -1, 2], [2, 5, 1]
    ct = encryptor.encrypt(x, attributes=["org:lab", "role:analyst"])
    print("plain <x, y> =", sum(a * b for a, b in zip(x, y)))

    # --- a key whose policy the labels satisfy ---
    dk = kg.get_decryption_keys("s", credentials={"policy": "and(org:lab, or(role:analyst, role:auditor))",
                                                  "fusion_weight": y})
    print("key for and(org:lab, or(role:analyst, role:auditor)): <x, y> =", encryptor.decrypt(ct, dk, y))

    # --- a key whose policy they do not satisfy is refused ---
    dk_auditor = kg.get_decryption_keys("s", credentials={"policy": "role:auditor", "fusion_weight": y})
    try:
        encryptor.decrypt(ct, dk_auditor, y)
    except pyfe4ai.FESchemeError:
        print("key for role:auditor: refused (the labels do not satisfy the policy)")

    # --- the standard profile refuses the scheme ---
    try:
        pyfe4ai.create("sife/kp_ab_lwe", security_profile="standard", universe=["org:lab"])
    except pyfe4ai.FEValidationError:
        print("security_profile='standard': refused (toy only)")


if __name__ == "__main__":
    main()
