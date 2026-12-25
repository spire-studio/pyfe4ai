"""Known-answer tests of the pairing identity-based IPFEs: ``sife/ib_pairing_rom`` (ET25 Sec. 5) and
``sife/ib_pairing`` (ET25 Sec. 3 over ACGU20 Fig. 7 with App. C.1).

::

    python tests/sife/kat/ib_pairing_kat.py --write

writes ``tests/sife/kat/ib_pairing_rom_v1.json`` and ``tests/sife/kat/ib_pairing_v1.json``. As in
:mod:`tests.sife.kat.acgu20_kat` (whose :class:`~tests.sife.kat.acgu20_kat.SeededGroup` this uses), every random draw
of a case is SHAKE-256 of a domain string, the case's name and a counter; the RFC 9380 hashes are deterministic
anyway. The tests decrypt the frozen records with the code under test (the answers) and run the cases again to compare
the records byte for byte.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from unittest import mock

if not __package__:  # run as a script: the repository's package before an installed one
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pyfe4ai.primitives.pairing import bls12_381  # noqa: E402
from tests.sife.kat.acgu20_kat import SeededGroup, new_bases  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ROM = ROOT / "tests" / "sife" / "kat" / "ib_pairing_rom_v1.json"
STD = ROOT / "tests" / "sife" / "kat" / "ib_pairing_v1.json"
FORMAT = 1
REFUSED = "refused"
MODULES = ("pyfe4ai.schemes.sife.ib_pairing_rom", "pyfe4ai.schemes.sife.ib_pairing",
           "pyfe4ai.schemes.common.ac_codec")


@contextlib.contextmanager
def seeded(seed: str, bases: dict):
    """Every ``PairingGroup`` the two schemes make is one seeded group."""
    group = SeededGroup(bls12_381.NAME, "ib/" + seed, bases)
    factory = lambda *args, **kwargs: group  # noqa: E731
    with contextlib.ExitStack() as stack:
        for module in MODULES:
            stack.enter_context(mock.patch(module + ".PairingGroup", factory))
        yield group


CASES = [
    {"name": "signed", "config": {"eta": 4, "bound_x": 10, "bound_y": 10},
     "x": [3, -1, 7, -10], "identity": "alice@example.org",
     "keys": [{"identity": "alice@example.org", "y": [1, -2, 4, 10]},
              {"identity": "alice@example.org", "y": [0, 0, 0, 0]},
              {"identity": "alice@example.org", "y": [-10, -10, -10, -10]},
              {"identity": "bob@example.org", "y": [1, -2, 4, 10]}]},
    {"name": "unicode", "config": {"eta": 2, "bound_x": 100, "bound_y": 100},
     "x": [-100, 57], "identity": "Zoë 研究所",
     "keys": [{"identity": "Zoë 研究所", "y": [3, 100]},
              {"identity": "Zoe 研究所", "y": [3, 100]}]},
]


def _run(case: dict, bases: dict, scheme: str) -> dict:
    from pyfe4ai.core import registry
    from pyfe4ai.core.exceptions import FEKeyError

    entry = registry.get_scheme(scheme)
    with seeded(scheme + "/" + case["name"], bases):
        kg = entry.key_generator(dict(case["config"], pairing_group_param=bls12_381.NAME))
        kg.setup()
        pp = kg.get_public_parameters()
        dks = [kg.get_decryption_keys("s", credentials={"fusion_weight": k["y"], "identity": k["identity"]})
               for k in case["keys"]]
        crypto = entry.crypto({"keys": {"pp": pp}})
        ct = crypto.encrypt(case["x"], identity=case["identity"])
    results = []
    for dk in dks:
        try:
            results.append(crypto.decrypt(ct, dk))
        except FEKeyError:
            results.append(REFUSED)
    return {"name": case["name"], "inputs": case, "pp": pp, "dks": dks, "ct": ct, "results": results}


def generate(path: Path, scheme: str) -> dict:
    bases = json.loads(path.read_text("utf-8"))["bases"] if path.exists() else new_bases()
    return {"format": FORMAT, "scheme": scheme, "group": bls12_381.NAME, "bases": bases,
            "cases": [_run(case, bases, scheme) for case in CASES]}


def rom_fixture() -> dict:
    return generate(ROM, "sife/ib_pairing_rom")


def std_fixture() -> dict:
    return generate(STD, "sife/ib_pairing")


FIXTURES = {ROM: rom_fixture, STD: std_fixture}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the fixture files")
    parser.add_argument("--only", choices=("rom", "std"), help="one of the two fixtures")
    args = parser.parse_args(argv)
    for path, build in FIXTURES.items():
        if args.only and path != {"rom": ROM, "std": STD}[args.only]:
            continue
        data = build()
        text = json.dumps(data, indent=1, sort_keys=False, ensure_ascii=False) + "\n"
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, "utf-8")
            print("wrote", path.relative_to(ROOT), len(text), "bytes")
        else:
            print(path.relative_to(ROOT), [case["results"] for case in data["cases"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
