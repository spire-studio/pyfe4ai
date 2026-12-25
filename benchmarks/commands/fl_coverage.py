"""Enumerate which registered schemes support the FL aggregation path of the ML adapter.

For every scheme of the registry (``pyfe4ai.core.registry``, in its order)
this script builds a :class:`FESchemeWrapper` with the variant's own test
configuration (``eta`` forced to 1, because the FL helpers are defined for
``eta = 1``), encrypts one small integer gradient per client with
``encrypt_gradient()``, aggregates with ``aggregate_gradients()`` using integer
weight 1 for every client, and compares the result with the plaintext sum.

Status per entry:

* ``usable``     -- the aggregate equals the expected sum;
* ``unusable``   -- an exception or a wrong result (the reason is printed);
* ``unverified`` -- pairing-based entry and ``charm-crypto`` is not installed.

The run happens in a temporary directory, which holds the parameter cache
(``PYFE4AI_CACHE_DIR``). Usage::

    python benchmarks/run.py fl-coverage             # Markdown table
    python benchmarks/run.py fl-coverage --output json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import traceback
from unittest import mock

import numpy as np

import pyfe4ai
from pyfe4ai.ml import (
    FESchemeWrapper,
    aggregate_gradients,
    encrypt_gradient,
)
from pyfe4ai.core.registry import PAIRING_GROUP, SCHEMES, get_scheme
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, pairing_available

NIDS = ["nid_0", "nid_1", "nid_2"]
SIDS = ["sid_0", "sid_1", "sid_2"]
LABEL = "fl-round-1"

_MULTI = {"n": 3, "s": 1, "lst_nid": NIDS}
_THRESHOLD = {"n": 3, "s": 3, "t": 2, "lst_nid": NIDS, "lst_sid": SIDS}

# Configurations taken from each variant's test fixture (tests/<family>/test_*.py).
CONFIGS: dict[tuple[str, str], dict] = {
    ("sife", "ddh"): {"sec_param": 128},
    ("sife", "ddh_ristretto255"): {},
    ("sife", "lwe"): {"sec_param": 64, "lwe_n": 16, "bound_x": 8, "bound_y": 8},
    ("sife", "paillier"): {"sec_param": 64, "bit_length": 64, "bound_x": 10, "bound_y": 10},
    ("sife", "damgard"): {"sec_param": 64, "modulus_length": 64, "bound": 10},
    ("sife", "ring_lwe"): {"sec_param": 64, "ring_n": 16, "bound_x": 2, "bound_y": 2},
    ("sife", "fullysec_lwe"): {"sec_param": 64, "lwe_n": 24, "bound_x": 10, "bound_y": 10},
    ("sife", "ib_lwe"): {"lwe_n": 8, "eta": 2, "bound_x": 4, "bound_y": 4},
    ("sife", "ib_unbounded_lwe"): {"lwe_n": 4, "max_length": 2, "bound_x": 4, "bound_y": 4},
    ("sife", "kp_ab_lwe"): {"universe": ["org:x", "role:a"], "lwe_n": 4, "max_depth": 1, "eta": 2, "bound_x": 4,
                            "bound_y": 4},
    ("sife", "fullysec_ring_lwe"): {"sec_param": 64, "bound_x": 4, "bound_y": 4},
    ("sife", "ddh_dynamic"): {"sec_param": 128},
    ("sife", "fh_ipe_pairing"): {"sec_param": 64, "bound_x": 8, "bound_y": 8, "pairing_group_param": DEFAULT_PAIRING_GROUP},
    ("sife", "part_fh_ipe_pairing"): {
        "sec_param": 64, "bound": 10, "subspace_dim": 3, "coeff_bound": 1,
        "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
    ("sife", "cp_ab_pairing"): {
        "sec_param": 64, "bound_x": 8, "bound_y": 8, "universe": ["org:A", "org:B", "role:auditor"],
        "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
    ("sife", "kp_ab_pairing"): {
        "sec_param": 64, "bound_x": 8, "bound_y": 8, "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
    ("sife", "cp_ab_pairing_adaptive"): {
        "sec_param": 64, "bound_x": 8, "bound_y": 8, "universe": ["org:A", "org:B", "role:auditor"],
        "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
    ("sife", "kp_ab_pairing_adaptive"): {
        "sec_param": 64, "bound_x": 8, "bound_y": 8, "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
    ("sife", "ma_ab_pairing"): {"bound_x": 8, "bound_y": 8, "max_columns": 2},
    ("sife", "ib_pairing"): {"bound_x": 8, "bound_y": 8},
    ("sife", "ib_pairing_rom"): {"bound_x": 8, "bound_y": 8},
    ("mife", "ddh"): {"sec_param": 256, **_MULTI},
    ("mife", "ddh_ristretto255"): {**_MULTI},
    ("mife", "lwe"): {"sec_param": 64, "lwe_n": 16, "bound_x": 6, "bound_y": 6, **_MULTI},
    ("mife", "paillier"): {"sec_param": 64, "bit_length": 64, "bound_x": 10, "bound_y": 10, **_MULTI},
    ("mife", "damgard"): {"sec_param": 64, "modulus_length": 64, "bound": 10, **_MULTI},
    ("mife", "ring_lwe"): {"sec_param": 64, "ring_n": 16, "bound_x": 2, "bound_y": 2, **_MULTI},
    ("mife", "fullysec_lwe"): {"sec_param": 64, "lwe_n": 24, "bound_x": 8, "bound_y": 8, **_MULTI},
    ("mife", "fh_ipe_pairing"): {
        "sec_param": 64, "bound_x": 6, "bound_y": 6, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    ("mife", "fh_multi_ipe_pairing"): {
        "sec_param": 64, "sec_level": 2, "bound_x": 5, "bound_y": 5,
        "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    ("mife", "ddh_threshold"): {"sec_param": 256, **_THRESHOLD},
    ("mife", "lwe_threshold"): {"sec_param": 64, "lwe_n": 16, "bound_x": 6, "bound_y": 6, **_THRESHOLD},
    ("mife", "cp_ab_pairing"): {
        "sec_param": 64, "bound_x": 8, "bound_y": 8, "universe": ["org:A", "org:B", "role:auditor"],
        "policies": "and(org:A, role:auditor)", "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    ("mcfe", "ddh"): {"sec_param": 256, **_MULTI},
    ("mcfe", "ddh_ristretto255"): {**_MULTI},
    ("mcfe", "lwe"): {
        "sec_param": 64, "lwe_n": 16, "bound_x": 6, "bound_y": 6, "bound_u": 2,
        "label_modulus": 8, **_MULTI,
    },
    ("mcfe", "paillier"): {"sec_param": 64, "bit_length": 64, "bound_x": 10, "bound_y": 10, **_MULTI},
    ("mcfe", "damgard"): {"sec_param": 64, "modulus_length": 64, "bound": 10, **_MULTI},
    ("mcfe", "ring_lwe"): {
        "sec_param": 64, "ring_n": 16, "bound_x": 2, "bound_y": 2, "bound_u": 1,
        "label_modulus": 8, **_MULTI,
    },
    ("mcfe", "fullysec_lwe"): {
        "sec_param": 64, "lwe_n": 24, "bound_x": 8, "bound_y": 8, "bound_u": 2,
        "label_modulus": 8, **_MULTI,
    },
    ("mcfe", "fh_multi_ipe_pairing"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP,
        **_MULTI,
    },
    ("mcfe", "fh_multi_ipe_pairing_threshold"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP,
        **_THRESHOLD,
    },
    ("mcfe", "fh_multi_ipe_pairing_decentralized"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP,
        **_MULTI,
    },
    ("mcfe", "ddh_threshold"): {"sec_param": 128, **_THRESHOLD},
    ("mcfe", "ddh_decentralized"): {"sec_param": 128, **_MULTI},
    ("mcfe", "lwe_threshold"): {
        "sec_param": 64, "lwe_n": 16, "bound_x": 6, "bound_y": 6, "bound_u": 2,
        "label_modulus": 8, **_THRESHOLD,
    },
    ("mcfe", "lwe_decentralized"): {
        "sec_param": 64, "lwe_n": 16, "bound_x": 6, "bound_y": 6, "bound_u": 2,
        "label_modulus": 8, **_MULTI,
    },
    ("mcfe", "ring_lwe_threshold"): {
        "sec_param": 64, "ring_n": 16, "bound_x": 4, "bound_y": 3, "bound_u": 1,
        "label_modulus": 8, **_THRESHOLD,
    },
    ("mcfe", "ring_lwe_decentralized"): {
        "sec_param": 64, "ring_n": 16, "bound_x": 4, "bound_y": 3, "bound_u": 1,
        "label_modulus": 8, **_MULTI,
    },
    ("mcfe", "paillier_decentralized"): {
        "sec_param": 64, "bit_length": 64, "bound_x": 10, "bound_y": 10, **_MULTI,
    },
    ("mcfe", "kp_ab_pairing"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    # the per-client version: the ML adapter refuses it (the clients of one label may hold different sets of
    # attributes), so the entry is recorded as unusable there; the scheme classes are used directly
    ("mcfe", "kp_ab_pairing_per_client"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    # DMPT25 App. A.1 and Sec. 7.1: the adapter refuses both (multi-input: no labels; decentralized key issuance)
    ("mife", "ab_uipfe_pairing"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    ("mcfe", "uipfe_pairing_decentralized"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    # DMPT25 Sec. 6.1: every client encrypts for a set of its own, each must satisfy the policy
    ("mcfe", "ab_uipfe_pairing"): {
        "sec_param": 64, "bound_x": 4, "bound_y": 4, "pairing_group_param": DEFAULT_PAIRING_GROUP, **_MULTI,
    },
    ("quadratic", "quad"): {"sec_param": 64, "n": 4, "m": 3, "bound": 5, "pairing_group_param": DEFAULT_PAIRING_GROUP},
    ("quadratic", "sgp"): {"sec_param": 64, "n": 5, "bound": 6, "pairing_group_param": DEFAULT_PAIRING_GROUP},
    ("quadratic", "miqfe"): {
        "sec_param": 64, "n": 2, "m": 1, "lst_nid": ["client_0", "client_1"], "s": 1,
        "bound_x": 5, "bound_c": 3, "pairing_group_param": DEFAULT_PAIRING_GROUP,
    },
}
# 0.6: the bounded-key family has no FL path (FESchemeWrapper refuses it, NotImplementedError: a circuit of one data
# owner's x, nothing aggregated; its inference path is pyfe4ai.ml.CircuitModel): listed so that every registry entry
# has a row, which reads "unusable" with that reason
CONFIGS[("bcfe", "gc_ristretto255")] = {}
CONFIGS[("bcfe", "gc_mlkem")] = {}
# the stateless bounded-collusion schemes (GVW12 Sec. 5): no FL path either (FESchemeWrapper refuses them too, and
# pyfe4ai.ml.circuit_inference does not run them; bounded-degree circuits only, sizes q^4)
CONFIGS[("bcfe", "gvw12_ristretto255")] = {}
CONFIGS[("bcfe", "gvw12_ristretto255_adaptive")] = {}


#: The attribute-based multi-client scheme: every client encrypts for the same attributes (``encrypt_gradient(...,
#: attributes=)``) and the key is for a policy that they satisfy (``aggregate_gradients(..., policy=)``). No other
#: scheme takes either argument.
ATTRIBUTES = ["org:A", "role:auditor"]
POLICY = "and(org:A, role:auditor)"
ENCRYPT_ARGS: dict[tuple[str, str], dict] = {("mcfe", "kp_ab_pairing"): {"attributes": ATTRIBUTES},
                                              ("mcfe", "ab_uipfe_pairing"): {"attributes": ATTRIBUTES}}
AGGREGATE_ARGS: dict[tuple[str, str], dict] = {("mcfe", "kp_ab_pairing"): {"policy": POLICY},
                                               ("mcfe", "ab_uipfe_pairing"): {"policy": POLICY}}


def _needs_pairing(scheme_type: str, variant: str) -> bool:
    return get_scheme((scheme_type, variant)).has(PAIRING_GROUP)


def _gradients(scheme_type: str, config: dict) -> dict[str, np.ndarray]:
    """One small integer gradient per client (|x| <= 2 fits every bound_x)."""
    if scheme_type in ("mife", "mcfe"):
        nids = config["lst_nid"]
    else:
        nids = ["nid_default"]
    return {nid: np.array([1.0, -1.0, float(i % 3)]) for i, nid in enumerate(nids)}


def _describe(exc: Exception) -> str:
    """Exception type and first message line; for an empty message, the
    pyfe4ai function that raised it."""
    message = str(exc).splitlines()[0][:160] if str(exc) else ""
    if not message:
        pkg_dir = os.path.dirname(os.path.abspath(pyfe4ai.__file__))
        frames = [
            f for f in traceback.extract_tb(exc.__traceback__)
            if os.path.abspath(f.filename).startswith(pkg_dir + os.sep)
        ]
        if frames:
            rel = os.path.relpath(frames[-1].filename, os.path.dirname(pkg_dir))
            message = "raised without message in {}:{} {}()".format(
                rel, frames[-1].lineno, frames[-1].name
            )
    return "{}: {}".format(type(exc).__name__, message)


def check_entry(scheme_type: str, variant: str) -> tuple[str, str]:
    if _needs_pairing(scheme_type, variant) and not pairing_available():
        return "unverified", "no backend for pairing group {}".format(DEFAULT_PAIRING_GROUP)
    config = dict(CONFIGS[(scheme_type, variant)])
    if scheme_type != "quadratic":
        config["eta"] = 1
    label = LABEL if scheme_type == "mcfe" else None
    try:
        wrapper = FESchemeWrapper(scheme_type, variant, config)
        grads = _gradients(scheme_type, config)
        key = (scheme_type, variant)
        encrypted = {
            nid: encrypt_gradient(g, wrapper, nid=nid, label=label, **ENCRYPT_ARGS.get(key, {}))
            for nid, g in grads.items()
        }
        result = aggregate_gradients(
            encrypted, wrapper, {nid: 1 for nid in grads}, label=label, **AGGREGATE_ARGS.get(key, {})
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a data point
        return "unusable", _describe(exc)
    expected = sum(grads.values())
    try:
        ok = np.allclose(np.asarray(result, dtype=float).ravel(), expected.ravel())
    except (TypeError, ValueError) as exc:
        return "unusable", "result not numeric ({}): {!r}".format(type(exc).__name__, result)
    if not ok:
        return "unusable", "wrong result: got {} expected {}".format(
            np.asarray(result).ravel().tolist(), expected.ravel().tolist()
        )
    return "usable", ""


def main(argv=None, prog=None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("--output", choices=["md", "json"], default="md")
    args = parser.parse_args(argv)
    logging.disable(logging.CRITICAL)

    missing = sorted(set(scheme.key for scheme in SCHEMES) - set(CONFIGS))
    if missing:
        raise SystemExit("no configuration for registry entries: {}".format(missing))

    rows = []
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        cache = mock.patch.dict(os.environ, {"PYFE4AI_CACHE_DIR": os.path.join(tmp, "config")})
        cache.start()
        try:
            for scheme_type, variant in (scheme.key for scheme in SCHEMES):
                status, reason = check_entry(scheme_type, variant)
                rows.append(
                    {"scheme": "{}/{}".format(scheme_type, variant), "status": status, "reason": reason}
                )
        finally:
            cache.stop()
            os.chdir(cwd)

    counts = {s: sum(r["status"] == s for r in rows) for s in ("usable", "unusable", "unverified")}
    if args.output == "json":
        print(json.dumps({"total": len(rows), "counts": counts, "entries": rows}, indent=2))
        return
    print("| # | Scheme | FL path | Reason |")
    print("|---|---|---|---|")
    for i, row in enumerate(rows, 1):
        reason = row["reason"].replace("|", "\\|")
        print("| {} | `{}` | {} | {} |".format(i, row["scheme"], row["status"], reason))
    print()
    print("Total {}: {} usable, {} unusable, {} unverified (pairing group {} {}).".format(
        len(rows), counts["usable"], counts["unusable"], counts["unverified"], DEFAULT_PAIRING_GROUP,
        "available" if pairing_available() else "missing",
    ))

