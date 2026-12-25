"""Sizes and times of the stateless bounded-collusion schemes ``bcfe/gvw12_ristretto255`` and
``bcfe/gvw12_ristretto255_adaptive``, per toy circuit, collusion bound and ``stat_param``.

No library circuit has a data degree low enough (GVW12 Sec. 5 covers bounded-degree circuits only), so the
circuits are built here: selected parities (degree 1), sums of selected products of two data bits (degree 2) and a
comparison of 3-bit numbers (degree 3). For each setting: the parameters, the exact sizes of
:meth:`estimate` (public key, ciphertext, key, scalar multiplications), the measured JSON bytes of one ciphertext
and one key, and the median times of setup, key issuance, encryption and decryption. One JSON line per setting. A
setting the scheme refuses (above ``max_bytes`` / ``max_group_ops``) is reported with its refusal.

Usage::

    python benchmarks/run.py bcfe-gvw12 [--runs 3] [--settings na,ad] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import tempfile
import time

import pyfe4ai
from pyfe4ai import backend
from pyfe4ai.circuits import Builder, DataLayout, Field, KeyLayout, OutputLayout, ParamCircuit
from pyfe4ai.core.exceptions import FEValidationError


def _circuit(name: str, m: int, n: int, outputs) -> ParamCircuit:
    b = Builder(m, n)
    for h in outputs(b):
        b.output(h)
    return ParamCircuit(name, {}, b.build(), KeyLayout([Field("w", m, 1, False)]),
                        DataLayout([Field("x", n, 1, False)]), OutputLayout([Field("y", 1, 1, False)]))


def parity(n: int) -> ParamCircuit:
    """``XOR_i w_i x_i`` (data degree 1)."""
    def out(b):
        acc = b.zero
        for i in range(n):
            acc = b.xor(acc, b.and_(b.key(i), b.data(i)))
        return [acc]
    return _circuit("parity{}".format(n), n, n, out)


def pairs(n: int) -> ParamCircuit:
    """``XOR_i w_i x_{2i} x_{2i+1}`` (data degree 2)."""
    def out(b):
        acc = b.zero
        for i in range(n // 2):
            acc = b.xor(acc, b.and_(b.key(i), b.and_(b.data(2 * i), b.data(2 * i + 1))))
        return [acc]
    return _circuit("pairs{}".format(n), n // 2, n, out)


def greater3() -> ParamCircuit:
    """``x > w`` for 3-bit unsigned ``x`` (data) and ``w`` (key): a threshold on one small feature (degree 3)."""
    def out(b):
        gt = b.zero
        for i in range(3):                       # from the least significant bit: gt = x_i & !w_i | (x_i == w_i) & gt
            xi, wi = b.data(i), b.key(i)
            eq = b.inv(b.xor(xi, wi))
            gt = b.xor(b.and_(xi, b.inv(wi)), b.and_(eq, gt))
        return [gt]
    return _circuit("greater3", 3, 3, out)


CIRCUITS = {"parity2": lambda: parity(2), "parity8": lambda: parity(8), "parity32": lambda: parity(32),
            "pairs8": lambda: pairs(8), "greater3": greater3}

#: (scheme, circuit, q, stat_param)
SETTINGS = {
    "na": [("bcfe/gvw12_ristretto255", c, q, s) for c in ("parity8", "parity32", "pairs8", "greater3")
           for q in (1, 2, 3) for s in (40, 128)],
    "ad": [("bcfe/gvw12_ristretto255_adaptive", c, q, s) for c in ("parity2", "parity8")
           for q, s in ((1, 40), (2, 8), (2, 16), (2, 40))],
}


def _median(fn, runs: int):
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), out


def measure(scheme: str, circuit_name: str, q: int, sigma: int, runs: int, rng: random.Random) -> dict:
    pc = CIRCUITS[circuit_name]()
    row = {"scheme": scheme, "circuit": circuit_name, "q": q, "stat_param": sigma, "backend": backend.active_backend()}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            kg, cls = pyfe4ai.create(scheme, circuit=pc, q=q, stat_param=sigma, cache_dir=tmp)
        except FEValidationError as exc:
            return dict(row, status="refused", note=str(exc)[:300])
        row.update(kg.estimate())
        t = time.perf_counter()
        kg.setup()
        row["setup_sec"] = time.perf_counter() - t
        crypto = cls({"keys": {"pp": kg.get_public_parameters()}})
        w = {"w": [rng.randint(0, 1) for _ in range(pc.circuit.m)]}
        x = {"x": [rng.randint(0, 1) for _ in range(pc.circuit.n)]}
        row["keygen_sec"], key = _median(lambda: kg.issue_key(w), runs)
        row["encrypt_sec"], ct = _median(lambda: crypto.encrypt(x), runs)
        crypto.decrypt(ct, key)                                   # the key check, once (cached)
        row["decrypt_sec"], y = _median(lambda: crypto.decrypt(ct, key), runs)
        assert y == pc.evaluate(w, x)
        row["pp_json_bytes"] = len(json.dumps(kg.get_public_parameters()))
        row["ct_json_bytes"] = len(json.dumps(ct))
        row["key_json_bytes"] = len(json.dumps(key))
        row["status"] = "ok"
    return row


def main(argv=None, prog=None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--settings", default="na,ad")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    rng = random.Random(2026)
    out = open(args.out, "a") if args.out else sys.stdout
    head = {"host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
            "backend": backend.active_backend(), "threads": os.environ.get("PYFE4AI_THREADS", "")}
    try:
        for group in args.settings.split(","):
            for scheme, circuit_name, q, sigma in SETTINGS[group]:
                row = dict(head, **measure(scheme, circuit_name, q, sigma, args.runs, rng))
                out.write(json.dumps(row) + "\n")
                out.flush()
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
