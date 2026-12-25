"""Policy-gated federated aggregation with per-client attributes (``mcfe/ab_uipfe_pairing``).

Three FL clients each hold a small statistic (a 3-element vector). Each encrypts it for a set of attributes of its own
(``encrypt_gradient(..., attributes=...)``), and ``aggregate_gradients(..., policy=...)`` issues the key for the
weighted sum only if every client's set satisfies the policy; otherwise the adapter refuses before any key is issued.

This is DMPT25 Sec. 6.1 (multi-client attribute-based unbounded IPFE, standard model, SXDH) behind the ML adapter.
Every element is a ciphertext of its own: 41 + 15 |S| elements of ``G1`` per element and client (about 3.4 KB with
two attributes), and the aggregation pairs ``sum_k (41 + 15 rows_k)`` per element. The scheme is for small vectors
and statistics, up to about 10^3 elements per aggregate (``docs/api/ml.rst``), not for the gradients of a large model:
use ``ml_fl_aggregation.py`` or the Ring-LWE schemes (``mcfe/ring_lwe``) for those. One wrapper plays every party,
for experiments only.

**Experimental** (2026-11): selective security (inputs fixed before the key; in FL the key comes first) and one
ciphertext per client and label (the adapter refuses a second one); the published security argument does not cover
the construction as printed, and the details will be published once the authors have been notified; see
``docs/security.rst``.
"""

import numpy as np

import pyfe4ai
from pyfe4ai.ml import (
    FESchemeWrapper,
    aggregate_gradients,
    encrypt_gradient,
)


def main() -> None:
    # --- 3 clients, each with a 3-element statistic (one decimal) ---
    stats = {
        "nid_0": np.array([1.0, 2.0, 0.5]),
        "nid_1": np.array([3.0, 4.0, -1.5]),
        "nid_2": np.array([5.0, 6.0, 2.0]),
    }
    weights = {"nid_0": 1, "nid_1": 2, "nid_2": 3}
    # each client has attributes of its own
    attributes = {
        "nid_0": ["purpose:research", "region:EU"],
        "nid_1": ["purpose:research", "region:CH", "org:hospital"],
        "nid_2": ["purpose:research", "region:EU", "org:lab"],
    }
    label = "round-1"

    wrapper = FESchemeWrapper(
        "mcfe",
        "ab_uipfe_pairing",
        keygen_config={
            "n": len(stats),
            "lst_nid": list(stats.keys()),
            "bound_x": 1000,
            "bound_y": 10,
        },
        precision=1,
    )

    encrypted = {}
    for nid, stat in stats.items():
        encrypted[nid] = encrypt_gradient(stat, wrapper, nid=nid, label=label, attributes=attributes[nid])

    expected = sum(w * stats[nid] for nid, w in weights.items())
    print("weights:", weights)
    print(f"expected sum: {expected}")

    # --- a policy that every client's set satisfies releases the weighted sum ---
    policy = "and(purpose:research, or(region:EU, region:CH))"
    result = aggregate_gradients(encrypted, wrapper, weights, label=label, policy=policy)
    print(f"policy {policy}: FE result {result}")

    # --- a policy that one client's set does not satisfy is refused before a key is issued ---
    policy = "and(purpose:research, region:EU)"
    try:
        aggregate_gradients(encrypted, wrapper, weights, label=label, policy=policy)
        print(f"policy {policy}: aggregated")
    except pyfe4ai.FEKeyError:
        print(f"policy {policy}: refused (nid_1's attributes do not satisfy the policy)")


if __name__ == "__main__":
    main()
