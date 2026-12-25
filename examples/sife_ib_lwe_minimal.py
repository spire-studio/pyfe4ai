"""Identity-based inner-product FE from LWE: sife/ib_lwe (experimental, toy parameters only).

ACGU20 Sec. 4: the key centre publishes one trapdoored matrix; an encryptor
encrypts for an identity with the public parameters alone (no per-identity
entry); a functional key for (identity, y) decrypts <x, y> of the ciphertexts
made for that identity and no others.

Toy only: at 128-bit parameters the public key would hold gigabytes and every
ciphertext megabytes, so ``security_profile="standard"`` refuses the scheme.
For identity-based access control in practice use the identity directory of
``pyfe4ai.ac``. Read *Identity-based IPFE from LWE* in ``docs/security.rst``
before use.
"""

import pyfe4ai


def main() -> None:
    x = [3, -1, 2]
    y = [1, 2, 4]

    # --- the key centre: one public matrix for every identity ---
    kg, SIFEIBLWE = pyfe4ai.create("sife/ib_lwe", eta=len(x), lwe_n=32, bound_x=10, bound_y=10)
    kg.setup()
    pp = kg.get_public_parameters()
    print("public matrix: n =", pp["lwe_n"], " m =", pp["m"], " q of", int(pp["q"]).bit_length(), "bits")

    # --- an encryptor: the public parameters and an identity, nothing else ---
    encryptor = SIFEIBLWE({"keys": {"pp": pp}})
    ct = encryptor.encrypt(x, identity="alice")
    print("x =", x, " y =", y, " plain <x, y> =", sum(a * b for a, b in zip(x, y)))
    print("ciphertext for:", ct["identity"])

    # --- decryption: a key of alice decrypts, a key of bob is refused ---
    dk_alice = kg.get_decryption_keys("s1", credentials={"identity": "alice", "fusion_weight": y})
    print("key of alice: <x, y> =", encryptor.decrypt(ct, dk_alice, y))
    dk_bob = kg.get_decryption_keys("s2", credentials={"identity": "bob", "fusion_weight": y})
    try:
        encryptor.decrypt(ct, dk_bob, y)
    except pyfe4ai.FESchemeError:
        print("key of bob: refused (the ciphertext is for alice)")

    # --- anonymous ciphertexts: the identity is not recorded ---
    anonymous = SIFEIBLWE({"keys": {"pp": pp}, "anonymous": True})
    ct = anonymous.encrypt(x, identity="alice")
    print("anonymous ciphertext names an identity:", "identity" in ct)
    print("anonymous ciphertext, key of alice: <x, y> =", anonymous.decrypt(ct, dk_alice, y))

    # --- the standard profile refuses the scheme ---
    try:
        pyfe4ai.create("sife/ib_lwe", security_profile="standard")
    except pyfe4ai.FEValidationError:
        print("security_profile='standard': refused (toy only)")


if __name__ == "__main__":
    main()
