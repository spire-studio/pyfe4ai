"""Known-answer tests of the experimental ACGU20 and NPP22 schemes: ``sife/cp_ab_pairing_adaptive`` and
``mife/cp_ab_pairing`` (ACGU20), ``sife/kp_ab_pairing_adaptive`` (NPP22).

::

    python tests/sife/kat/acgu20_kat.py --write

writes ``tests/sife/kat/cp_ab_pairing_adaptive_v1.json``, ``tests/mife/kat/cp_ab_pairing_v1.json`` and
``tests/sife/kat/kp_ab_pairing_adaptive_v1.json``. Each case runs
the scheme on BLS12-381 with every random draw taken from SHAKE-256 of a domain string, the case's name and a counter
(:class:`SeededGroup`: a scalar is that stream mod the group order, an element of G1 or G2 a fixed base of the file to
such a scalar), and keeps the records it makes (public parameters, keys, ciphertexts) with the results of the
decryptions. The tests decrypt the frozen records with the code under test (the answers), and run the cases again to
compare the records byte for byte (every exponent of setup, key generation and encryption). The bases are written
once, from the group's random elements, and read back from the file afterwards.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

if not __package__:  # run as a script: the repository's package before an installed one
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pyfe4ai.primitives.pairing import bls12_381  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, ZR  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_utils import to_zr  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ADAPTIVE = ROOT / "tests" / "sife" / "kat" / "cp_ab_pairing_adaptive_v1.json"
MIFE = ROOT / "tests" / "mife" / "kat" / "cp_ab_pairing_v1.json"
KP = ROOT / "tests" / "sife" / "kat" / "kp_ab_pairing_adaptive_v1.json"
DOMAIN = b"pyfe4ai/kat/acgu20/v1|"
FORMAT = 1
REFUSED = "refused"


class SeededGroup(bls12_381.PairingGroup):
    """BLS12-381 whose ``random`` reads a SHAKE-256 stream (for known answers only: the stream is public)."""

    def __init__(self, name: str, seed: str, bases: dict) -> None:
        super().__init__(name)
        self._seed, self._counter = seed.encode("utf-8"), 0
        self._bases = {G1: self.deserialize(bases["g1"].encode("ascii")),
                       G2: self.deserialize(bases["g2"].encode("ascii"))}

    def _scalar(self) -> int:
        self._counter += 1
        digest = hashlib.shake_256(DOMAIN + self._seed + b"|" + str(self._counter).encode("ascii")).digest(64)
        return int.from_bytes(digest, "big") % int(self.order())

    def random(self, kind=ZR, count: int = 1, seed=None):
        if kind == ZR:
            return to_zr(self, self._scalar())
        return self._bases[kind] ** to_zr(self, self._scalar())


@contextlib.contextmanager
def seeded(seed: str, bases: dict):
    """Every ``PairingGroup`` the two schemes (and ``sife/cp_ab_pairing`` under the MIFE) make is one seeded group."""
    group = SeededGroup(bls12_381.NAME, seed, bases)
    factory = lambda *args, **kwargs: group  # noqa: E731
    with contextlib.ExitStack() as stack:
        for module in ("pyfe4ai.schemes.sife.cp_ab_pairing_adaptive", "pyfe4ai.schemes.sife.cp_ab_pairing",
                       "pyfe4ai.schemes.mife.cp_ab_pairing", "pyfe4ai.schemes.sife.kp_ab_pairing_adaptive",
                       "pyfe4ai.schemes.common.ac_codec"):
            stack.enter_context(mock.patch(module + ".PairingGroup", factory))
        yield group


def new_bases() -> dict:
    group = bls12_381.PairingGroup()
    return {"g1": group.serialize(group.random(G1)).decode("ascii"),
            "g2": group.serialize(group.random(G2)).decode("ascii")}


UNIVERSE = ["org:A", "org:B", "role:auditor"]

ADAPTIVE_CASES = [
    {"name": "and-or", "config": {"eta": 3, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE, "max_copies": 2,
                                  "max_columns": 3},
     "x": [3, -1, 7], "policy": "and(org:A, or(org:B, role:auditor))",
     "keys": [{"y": [1, -2, 4], "attributes": ["org:A", "role:auditor"]},
              {"y": [5, 0, -3], "attributes": ["org:A", "org:B"]},
              {"y": [1, 1, 1], "attributes": ["org:B", "role:auditor"]}]},
    {"name": "copies", "config": {"eta": 2, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE, "max_copies": 2,
                                  "max_columns": 3},
     "x": [-10, 10], "policy": "or(and(org:A, org:B), and(org:A, role:auditor))",
     "keys": [{"y": [10, 10], "attributes": ["org:A", "role:auditor"]},
              {"y": [0, 0], "attributes": ["org:A", "org:B"]},
              {"y": [1, 2], "attributes": ["org:A"]}]},
]

MIFE_CASES = [
    {"name": "three-slots", "config": {"n": 3, "eta": 2, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE,
                                       "max_copies": 1, "max_columns": 2,
                                       "policies": {"nid_0": "org:A", "nid_1": "and(org:A, role:auditor)",
                                                    "nid_2": "or(org:B, role:auditor)"}},
     "x": {"nid_0": [1, 2], "nid_1": [3, -4], "nid_2": [5, 6]},
     "keys": [{"y": {"nid_0": [1, 1], "nid_1": [2, 1], "nid_2": [-1, 1]},
               "attributes": {"nid_0": ["org:A"], "nid_1": ["org:A", "role:auditor"], "nid_2": ["role:auditor"]}},
              {"y": {"nid_1": [-3, 2]}, "attributes": {"nid_1": ["org:A", "role:auditor"]}}]},
]


def run_adaptive(case: dict, bases: dict) -> dict:
    from pyfe4ai.core.exceptions import FEKeyError
    from pyfe4ai.schemes.sife.cp_ab_pairing_adaptive import (
        SIFECPABPairingAdaptive,
        SIFECPABPairingAdaptiveKeyGenerator,
    )

    with seeded("adaptive/" + case["name"], bases):
        kg = SIFECPABPairingAdaptiveKeyGenerator(dict(case["config"], pairing_group_param=bls12_381.NAME))
        kg.setup()
        pp = kg.get_public_parameters()
        dks = [kg.get_decryption_keys("s", credentials={"fusion_weight": k["y"], "attributes": k["attributes"]})
               for k in case["keys"]]
        crypto = SIFECPABPairingAdaptive({"keys": {"pp": pp}})
        ct = crypto.encrypt(case["x"], policy=case["policy"])
    results = []
    for dk in dks:
        try:
            results.append(crypto.decrypt(ct, dk))
        except FEKeyError:
            results.append(REFUSED)
    return {"name": case["name"], "inputs": case, "pp": pp, "dks": dks, "ct": ct, "results": results}


def run_mife(case: dict, bases: dict) -> dict:
    from pyfe4ai.schemes.mife.cp_ab_pairing import MIFECPABPairing, MIFECPABPairingKeyGenerator

    with seeded("mife/" + case["name"], bases):
        kg = MIFECPABPairingKeyGenerator(dict(case["config"], pairing_group_param=bls12_381.NAME))
        kg.setup()
        pp = kg.get_public_parameters()
        eks = {nid: kg.get_private_keys(nid) for nid in kg.lst_nid}
        dks = [kg.get_decryption_keys("s", credentials={"fusion_weight": k["y"], "attributes": k["attributes"]})
               for k in case["keys"]]
        cts = {nid: MIFECPABPairing({"keys": {"pp": pp, "sk": eks[nid]}}).encrypt(case["x"][nid])
               for nid in kg.lst_nid}
    decryptor = MIFECPABPairing({"keys": {"pp": pp}})
    results = [decryptor.decrypt({nid: cts[nid] for nid in dk["nids"]}, dk) for dk in dks]
    return {"name": case["name"], "inputs": case, "pp": pp, "eks": eks, "dks": dks, "cts": cts, "results": results}


KP_CASES = [
    {"name": "repeated", "config": {"eta": 3, "bound_x": 10, "bound_y": 10, "max_rows": 6, "max_attributes": 4,
                                    "max_copies": 2},
     "x": [3, -1, 7], "attributes": ["org:A", "org:C", "role:auditor"],
     "keys": [{"y": [1, -2, 4], "policy": "or(and(org:A, org:B), and(org:A, org:C))"},
              {"y": [5, 0, -3], "policy": "2of(org:A, or(org:A, org:B), role:auditor)"},
              {"y": [1, 1, 1], "policy": "and(org:A, org:B)"}]},
]


def run_kp(case: dict, bases: dict) -> dict:
    from pyfe4ai.core.exceptions import FEKeyError
    from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import (
        SIFEKPABPairingAdaptive,
        SIFEKPABPairingAdaptiveKeyGenerator,
    )

    with seeded("kp-adaptive/" + case["name"], bases):
        kg = SIFEKPABPairingAdaptiveKeyGenerator(dict(case["config"], pairing_group_param=bls12_381.NAME))
        kg.setup()
        pp = kg.get_public_parameters()
        dks = [kg.get_decryption_keys("s", credentials={"fusion_weight": k["y"], "policy": k["policy"]})
               for k in case["keys"]]
        crypto = SIFEKPABPairingAdaptive({"keys": {"pp": pp}})
        ct = crypto.encrypt(case["x"], attributes=case["attributes"])
    results = []
    for dk in dks:
        try:
            results.append(crypto.decrypt(ct, dk))
        except FEKeyError:
            results.append(REFUSED)
    return {"name": case["name"], "inputs": case, "pp": pp, "dks": dks, "ct": ct, "results": results}


def generate(path: Path, run, cases: list, scheme: str) -> dict:
    bases = json.loads(path.read_text("utf-8"))["bases"] if path.exists() else new_bases()
    return {"format": FORMAT, "scheme": scheme, "group": bls12_381.NAME, "bases": bases,
            "cases": [run(case, bases) for case in cases]}


def adaptive_fixture() -> dict:
    return generate(ADAPTIVE, run_adaptive, ADAPTIVE_CASES, "sife/cp_ab_pairing_adaptive")


def mife_fixture() -> dict:
    return generate(MIFE, run_mife, MIFE_CASES, "mife/cp_ab_pairing")


def kp_fixture() -> dict:
    return generate(KP, run_kp, KP_CASES, "sife/kp_ab_pairing_adaptive")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the two fixture files")
    args = parser.parse_args(argv)
    for path, build in ((ADAPTIVE, adaptive_fixture), (MIFE, mife_fixture), (KP, kp_fixture)):
        data = build()
        text = json.dumps(data, indent=1, sort_keys=False) + "\n"
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, "utf-8")
            print("wrote", path.relative_to(ROOT), len(text), "bytes")
        else:
            print(path.relative_to(ROOT), [case["results"] for case in data["cases"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
