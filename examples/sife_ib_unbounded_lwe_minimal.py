"""Identity-based unbounded inner-product FE from LWE: sife/ib_unbounded_lwe (experimental, toy parameters only).

CT26 Sec. 5 (a preprint): one key centre for every identity and every vector
length up to max_length. An encryptor encrypts for an identity with the public
parameters alone; a key for (identity, y) decrypts <x, y> of the ciphertexts
made for that identity whose length is that of y (strict), and no others.

Toy only, and no security proof (see the security page), and at 128-bit
parameters the public key would hold terabytes, so
``security_profile="standard"`` refuses the scheme. For identity-based access
control in practice use the identity directory of ``pyfe4ai.ac``. Read
*Identity-based unbounded IPFE from LWE* in ``docs/security.rst`` before use.
"""

import pyfe4ai


def main() -> None:
    # --- the key centre: one set of public parameters for every identity and length ---
    kg, SIFEIBUnboundedLWE = pyfe4ai.create("sife/ib_unbounded_lwe", lwe_n=8, max_length=4, bound_x=10, bound_y=10)
    kg.setup()
    pp = kg.get_public_parameters()
    print("public parameters: lengths up to", pp["max_length"], " q of", int(pp["q"]).bit_length(), "bits")

    encryptor = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    for x, y in (([3, -1], [2, 5]), ([3, -1, 2, 7], [1, 2, 4, -1])):
        ct = encryptor.encrypt(x, identity="alice")
        dk = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": y})
        print("length", len(x), " plain <x, y> =", sum(a * b for a, b in zip(x, y)),
              " key of alice: <x, y> =", encryptor.decrypt(ct, dk, y))

    # --- strict: another identity or another length is refused ---
    ct = encryptor.encrypt([3, -1], identity="alice")
    dk_bob = kg.get_decryption_keys("s", credentials={"identity": "bob", "fusion_weight": [2, 5]})
    try:
        encryptor.decrypt(ct, dk_bob, [2, 5])
    except pyfe4ai.FESchemeError:
        print("key of bob: refused (the ciphertext is for alice)")
    dk_long = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [2, 5, 1]})
    try:
        encryptor.decrypt(ct, dk_long, [2, 5, 1])
    except pyfe4ai.FESchemeError:
        print("key of length 3: refused (the ciphertext has length 2)")

    # --- the standard profile refuses the scheme ---
    try:
        pyfe4ai.create("sife/ib_unbounded_lwe", security_profile="standard")
    except pyfe4ai.FEValidationError:
        print("security_profile='standard': refused (toy only)")


if __name__ == "__main__":
    main()
