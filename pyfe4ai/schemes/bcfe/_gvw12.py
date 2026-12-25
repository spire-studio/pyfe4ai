"""The common core of the stateless bounded-collusion schemes ``bcfe/gvw12_ristretto255`` and
``bcfe/gvw12_ristretto255_adaptive``: the construction of Gorbunov, Vaikuntanathan and Wee, "Functional Encryption
with Bounded Collusions via Multi-Party Computation" (CRYPTO 2012, ePrint 2012/521, GVW12), Sec. 5.

**The construction (GVW12 Sec. 5.1, "BdFE").** ``N`` independent single-key instances. A key for ``w`` picks a
set ``Gamma`` of ``D t + 1`` instances and a set ``Delta`` of ``v`` of the ``S`` zero-sharings, and is the
single-key key of every instance of ``Gamma`` for the function ``G_{w,Delta}(u, z) = C(w, u) + sum_{a in Delta}
z_a``. A ciphertext of ``x`` shares every data bit ``x_l`` with a random polynomial ``mu_l`` of degree ``t``
(``mu_l(0) = x_l``) and draws ``S`` random polynomials ``zeta_a`` of degree ``D t`` with ``zeta_a(0) = 0`` (one
per output of ``C``); instance ``i`` encrypts the values at its point. A key holder decrypts the instances of its
``Gamma``, gets ``eta(i) = C(w, mu(i)) + sum_{a in Delta} zeta_a(i)``, a polynomial of degree ``D t``, and
interpolates ``eta(0) = C(w, x)``.

* **The field and the degree.** ``C`` is a boolean circuit (``CIRC v1``); it is evaluated on shares in
  ``GF(2^k)`` (:mod:`pyfe4ai.primitives.gf2k`): XOR is ``+``, AND is ``*``, INV is ``+ 1``; wires that depend on
  ``w`` only stay bits. ``D`` is the formal degree of the outputs in the data bits (:func:`data_degree`). GVW12
  Sec. 5 covers exactly these bounded-degree functions; general circuits need its Sec. 6 (constant-degree
  randomized encodings), which is not implemented: circuits of large degree are refused.
* **The parameters** follow from ``(q, D, sigma)`` (:func:`choose_parameters`): ``|Gamma| = D t + 1`` with the
  union of the pairwise intersections of ``q`` sets at most ``t`` except with probability ``2^-(sigma+1)``, and
  ``|Delta| = v`` with every set holding an element of none of the earlier ones except with probability
  ``2^-(sigma+1)``. The bounds are ours (:func:`gamma_bound_ok`, :func:`delta_bound_ok`), exact for ``q = 2`` and
  a Chernoff bound otherwise; GVW12's Lemma B.1 argues with independent pairwise intersections, which they are
  not.
* **Keys are deterministic** (GVW12 Sec. 5.2, p. 18: "a pseudorandom function applied to C"): ``Gamma``,
  ``Delta`` and every random choice of a key come from SHAKE-256 keyed with the authority's 32-byte PRF key on
  the canonical bits of ``w`` (:func:`prf_stream`), so the same ``w`` always gets the same key, and the
  authority keeps no state but its master key.

**The two kinds of instance** (the module of each scheme says which it uses):

* ``"ss10"`` -- Sahai and Seyalioglu (CCS 2010) Sec. 3.3, as the slots of ``bcfe/gc_ristretto255``: ``guard(G)``
  garbled with half-gates, the ``2 m' + 1`` key-wire labels under hashed ElGamal over ristretto255
  (:mod:`pyfe4ai.primitives.bcfe_kem`); here both secret keys of every position exist (derived from the master
  seed, :func:`instance_scalar`) and every table is fixed at setup. 1-NA-SIM, so the scheme is (q, many)-NA-SIM.
* ``"gvw12-4.3"`` -- GVW12 Sec. 4.3: the whole randomized encoding (tables, decoding bits, and the labels of both
  values of every key bit) under the non-committing encryption of Sec. 4.1 -- two hashed-ElGamal bit encryptions
  per bit, a key revealing a random bit ``r`` and the secret key of side ``r`` -- through the "brute force" FE of
  Sec. 4.2 for each key bit. 1-AD-SIM, so the scheme is (q, one)-AD-SIM and (q, many)-AD-IND.

The project's construction note (the papers checked, the steps relied on and their status) is kept with the
project's records; the scheme modules state the claims.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction

from pyfe4ai import backend
from pyfe4ai.circuits import Builder, Circuit
from pyfe4ai.circuits.circuit import AND, XOR
from pyfe4ai.core.exceptions import FESchemeError, FEValidationError
from pyfe4ai.primitives import bcfe_nc, garbling, gf2k
from pyfe4ai.primitives.groups import ec_group as eg
from pyfe4ai.primitives.groups import ristretto255 as r255

#: Kinds of single-key instance.
KIND_SS10 = "ss10"
KIND_GVW12 = "gvw12-4.3"

#: Hard bounds (refused above, before any work).
MAX_Q = 16
MAX_DEGREE = 16
MAX_INSTANCES = (1 << gf2k.MAX_FIELD_BITS) - 1
MAX_SIGMA = 256
MAX_ZERO_SHARES = 1 << 16

LABEL_BITS = 128
LABEL_BYTES = 16
POINT = 32
SCALAR = 32
NONCE_BYTES = 16
SEED_BYTES = 32
DIGEST_BYTES = 32

#: Domain-separation strings.
PP_DST = b"PYFE4AI-BCFE-GVW12-PP"
SK_DST = b"PYFE4AI-BCFE-GVW12-SK"
SETS_DST = b"PYFE4AI-BCFE-GVW12-SETS"
NCR_DST = b"PYFE4AI-BCFE-GVW12-NCR"

#: The one error of a decryption that fails (malformed component, key of another setup, a value that is not a bit).
DECRYPTION_FAILED = ("the ciphertext does not decrypt with this key (malformed, or made for another setup, "
                     "ciphertext or key)")
#: The error of the calls that draw randomness while the tests' hook is set (as ``bcfe/gc_ristretto255``).
TEST_RANDOMNESS_REFUSED = ("pyfe4ai.backend._random_override is set: the gvw12 schemes refuse to set up or encrypt "
                           "with test randomness")


def refuse_test_randomness() -> None:
    """Raise :class:`~pyfe4ai.core.exceptions.FESchemeError` while the backend's test hook for random bytes is set (a hook left set would give
    every ciphertext attacker-known garbling seeds: a total break)."""
    if backend.ops().random_override_active():
        raise FESchemeError(TEST_RANDOMNESS_REFUSED)


def _u32(v: int) -> bytes:
    return int(v).to_bytes(4, "little")


def _u64(v: int) -> bytes:
    return int(v).to_bytes(8, "little")


def _field(data: bytes) -> bytes:
    return _u32(len(data)) + data


# ---------------------------------------------------------------------------
# the degree of a circuit in its data bits


def data_degree(circuit: Circuit, cap: int = MAX_DEGREE + 1) -> int:
    """The formal degree of the outputs of *circuit* in its data bits, at least 1: key wires 0, data wires 1, XOR
    the larger of its inputs, AND their sum, INV its input; capped at *cap* (a circuit of a larger degree reports
    *cap*)."""
    m, n = circuit.m, circuit.n
    deg = [0] * m + [1] * n
    for op, a, b in circuit.gates:
        if op == XOR:
            deg.append(max(deg[a], deg[b]))
        elif op == AND:
            deg.append(min(cap, deg[a] + deg[b]))
        else:
            deg.append(deg[a])
    return max(1, max(deg[o] for o in circuit.outputs))


# ---------------------------------------------------------------------------
# the parameters (the combinatorial events of GVW12 Sec. 5.2)


def _check_int(value, lo: int, hi: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise FEValidationError("{} must be an int in [{}, {}], got {!r}".format(what, lo, hi, value))
    return value


def gamma_bound_ok(n_inst: int, t: int, q: int, degree: int, sigma: int) -> bool:
    """Whether ``q`` uniform ``(D t + 1)``-subsets of ``[N]`` have a union of pairwise intersections of more than
    ``t`` elements with probability at most ``2^-(sigma+1)``, decided exactly in rational arithmetic.

    ``q = 2``: the hypergeometric tail ``Pr[|G1 & G2| > t]``. ``q >= 3``: ``|I| <= sum_j |G_j & (G_1 | ... |
    G_{j-1})|``; given the earlier sets each term is hypergeometric with at most ``(j - 1) m`` successes, whose
    moment generating function is at most that of ``Bin(m, (j - 1) m / N)`` (Hoeffding 1963, convex order;
    monotone in the successes), so ``Pr[|I| > t] <= prod_j (1 - p_j + p_j z)^m / z^(t+1)`` for any ``z > 1``; ``z``
    is the minimizer for ``Bin((q - 1) m, (q - 1) m / N)``. ``q = 1``: always true.
    """
    if q <= 1:
        return True
    m = degree * t + 1
    if m > n_inst:
        return False
    a = t + 1
    limit = 1 << (sigma + 1)
    if q == 2:
        tail = sum(math.comb(m, j) * math.comb(n_inst - m, m - j) for j in range(a, m + 1))
        return tail * limit <= math.comb(n_inst, m)
    big_m = (q - 1) * m
    if a > big_m:
        return True
    ps = [min(Fraction(1), Fraction((j - 1) * m, n_inst)) for j in range(2, q + 1)]
    p = ps[-1]
    if p >= 1 or a <= big_m * p:
        return False
    if a == big_m:
        bound = Fraction(1)
        for pj in ps:
            bound *= pj ** m
    else:
        z = Fraction(a) * (1 - p) / (p * (big_m - a))
        bound = Fraction(1)
        for pj in ps:
            bound *= (1 - pj + pj * z) ** m
        bound /= z ** a
    return bound * limit <= 1


def delta_bound_ok(zero_shares: int, v: int, q: int, sigma: int) -> bool:
    """Whether ``q`` uniform ``v``-subsets ``Delta_j`` of ``[S]`` fail "``Delta_j`` has an element of none of
    ``Delta_1 .. Delta_{j-1}``" (the step 2(a) of GVW12's simulator, p. 19) with probability at most
    ``2^-(sigma+1)``: the union bound ``sum_j C(min(S, (j - 1) v), v) / C(S, v)``, exact."""
    if q <= 1:
        return True
    if not 1 <= v <= zero_shares:
        return False
    total = sum(math.comb(min(zero_shares, (j - 1) * v), v) for j in range(2, q + 1))
    return total * (1 << (sigma + 1)) <= math.comb(zero_shares, v)


def _lcomb(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)


def _gamma_log2(n_inst: int, t: int, q: int, degree: int) -> float:
    """A float estimate of the log2 of the bound of :func:`gamma_bound_ok` (for the search only)."""
    m = degree * t + 1
    if m > n_inst:
        return 0.0
    a = t + 1
    if q == 2:
        terms = [_lcomb(m, j) + _lcomb(n_inst - m, m - j) - _lcomb(n_inst, m) for j in range(a, m + 1)
                 if m - j <= n_inst - m]
        if not terms:
            return -math.inf
        top = max(terms)
        return top + math.log2(sum(2.0 ** (x - top) for x in terms))
    big_m = (q - 1) * m
    if a > big_m:
        return -math.inf
    ps = [min(1.0, (j - 1) * m / n_inst) for j in range(2, q + 1)]
    p = ps[-1]
    if p >= 1 or a <= big_m * p:
        return 0.0
    if a == big_m:
        return sum(m * math.log2(pj) for pj in ps)
    z = a * (1 - p) / (p * (big_m - a))
    return sum(m * math.log2(1 - pj + pj * z) for pj in ps) - a * math.log2(z)


def _delta_log2(zero_shares: int, v: int, q: int) -> float:
    terms = [_lcomb(min(zero_shares, (j - 1) * v), v) for j in range(2, q + 1) if min(zero_shares, (j - 1) * v) >= v]
    if not terms:
        return -math.inf
    top = max(terms)
    return top + math.log2(sum(2.0 ** (x - top) for x in terms)) - _lcomb(zero_shares, v)


class Parameters(tuple):
    """``(q, sigma, degree, t, n_instances, gamma_size, zero_shares, delta_size, field_bits)``."""

    __slots__ = ()
    _FIELDS = ("q", "sigma", "degree", "t", "n_instances", "gamma_size", "zero_shares", "delta_size", "field_bits")

    def __new__(cls, *values):
        return tuple.__new__(cls, values)

    def __getattr__(self, name):
        try:
            return self[self._FIELDS.index(name)]
        except ValueError:
            raise AttributeError(name) from None

    def as_dict(self) -> dict:
        return dict(zip(self._FIELDS, self))


def choose_parameters(q: int, degree: int, sigma: int) -> Parameters:
    """The parameters of ``(q, D, sigma)``: the smallest ``N`` (over ``t``) that passes :func:`gamma_bound_ok`,
    then the smallest ``S`` (over ``v``) that passes :func:`delta_bound_ok`, and ``k`` with ``2^k > N``. The search
    runs on float estimates and every result is checked exactly. ``q = 1``: one instance, ``t = 0``, ``S = v = 1``.

    Raises:
        FEValidationError: For ``q``, ``D`` or ``sigma`` out of range, or no ``N`` below ``2^16``.
    """
    _check_int(q, 1, MAX_Q, "q")
    _check_int(degree, 1, MAX_DEGREE, "the data degree D")
    _check_int(sigma, 1, MAX_SIGMA, "stat_param")
    if q == 1:
        return Parameters(q, sigma, degree, 0, 1, 1, 1, 1, gf2k.field_bits_for(1))
    target = -(sigma + 1) - 1e-6
    best = None
    t = 1
    while True:
        m = degree * t + 1
        if m > MAX_INSTANCES:
            break
        lo, hi = m, m
        while hi <= MAX_INSTANCES and _gamma_log2(hi, t, q, degree) > target:
            hi *= 2
        hi = min(hi, MAX_INSTANCES)
        if _gamma_log2(hi, t, q, degree) <= target:
            while lo < hi:
                mid = (lo + hi) // 2
                if _gamma_log2(mid, t, q, degree) <= target:
                    hi = mid
                else:
                    lo = mid + 1
            if best is None or lo < best[0]:
                best = (lo, t)
        if best is not None and t > 2 * best[1] + 16:
            break
        t += 1
    if best is None:
        raise FEValidationError("no number of instances below 2^16 reaches stat_param = {} for q = {}, D = {}".format(
            sigma, q, degree))
    n_inst, t = best
    while not gamma_bound_ok(n_inst, t, q, degree, sigma):
        n_inst += 1
        if n_inst > MAX_INSTANCES:
            raise FEValidationError("no number of instances below 2^16 for q = {}, D = {}, stat_param = {}".format(
                q, degree, sigma))
    best_s = None
    v = 1
    while True:
        lo, hi = v + 1, v + 1
        while hi <= MAX_ZERO_SHARES and _delta_log2(hi, v, q) > target:
            hi *= 2
        hi = min(hi, MAX_ZERO_SHARES)
        if _delta_log2(hi, v, q) <= target:
            while lo < hi:
                mid = (lo + hi) // 2
                if _delta_log2(mid, v, q) <= target:
                    hi = mid
                else:
                    lo = mid + 1
            if best_s is None or lo < best_s[0]:
                best_s = (lo, v)
        if best_s is not None and v > 2 * best_s[1] + 16:
            break
        v += 1
        if v > MAX_ZERO_SHARES:
            break
    zero_shares, v = best_s
    while not delta_bound_ok(zero_shares, v, q, sigma):
        zero_shares += 1
    return Parameters(q, sigma, degree, t, n_inst, degree * t + 1, zero_shares, v, gf2k.field_bits_for(n_inst))


def check_parameters(p: Parameters) -> None:
    """Check recorded parameters: the ranges, ``|Gamma| = D t + 1``, ``k`` of ``N``, and both bounds exactly.

    Raises:
        FEValidationError: Otherwise.
    """
    _check_int(p.q, 1, MAX_Q, "q")
    _check_int(p.degree, 1, MAX_DEGREE, "degree")
    _check_int(p.sigma, 1, MAX_SIGMA, "stat_param")
    _check_int(p.n_instances, 1, MAX_INSTANCES, "n_instances")
    _check_int(p.t, 0, MAX_INSTANCES, "threshold")
    _check_int(p.zero_shares, 1, MAX_ZERO_SHARES, "zero_shares")
    _check_int(p.delta_size, 1, p.zero_shares, "delta_size")
    if p.gamma_size != p.degree * p.t + 1 or p.gamma_size > p.n_instances:
        raise FEValidationError("gamma_size must be degree * threshold + 1 and at most n_instances")
    if p.field_bits != gf2k.field_bits_for(p.n_instances):
        raise FEValidationError("field_bits must be the smallest k with 2^k > n_instances")
    if p.q == 1:
        if (p.t, p.n_instances, p.zero_shares, p.delta_size) != (0, 1, 1, 1):
            raise FEValidationError("q = 1 has one instance, threshold 0 and one zero-sharing")
        return
    if p.t < 1 or not gamma_bound_ok(p.n_instances, p.t, p.q, p.degree, p.sigma):
        raise FEValidationError("n_instances and threshold do not reach stat_param for q (the pairwise "
                                "intersections of the key sets)")
    if not delta_bound_ok(p.zero_shares, p.delta_size, p.q, p.sigma):
        raise FEValidationError("zero_shares and delta_size do not reach stat_param for q (the zero-sharings)")


# ---------------------------------------------------------------------------
# the instance circuit G_{w, Delta}(u, z) = C(w, u) + sum_{a in Delta} z_a over GF(2^k)


def compile_instance_circuit(circuit: Circuit, field_bits: int, zero_shares: int) -> Circuit:
    """``G`` as a ``CIRC v1`` circuit: key bits ``w`` (``m``) then the indicator ``delta`` of ``Delta`` (``S``);
    data bits the ``k``-bit elements ``u_0 .. u_{n-1}`` then ``z_{a,o}`` (``a`` major, ``o`` minor); outputs
    ``eta_o`` (``k`` bits each, ``o`` major). Every element is its bits least significant first."""
    k, poly = field_bits, gf2k.IRREDUCIBLE[field_bits]
    m, n, n_out = circuit.m, circuit.n, circuit.n_out
    b = Builder(m + zero_shares, k * (n + zero_shares * n_out))
    zero = b.zero
    taps = [i for i in range(k) if (poly >> i) & 1]

    def el(rep):
        return rep[1] if rep[0] == "el" else [rep[1]] + [zero] * (k - 1)

    def add(ra, rb):
        if ra[0] == "bit" and rb[0] == "bit":
            return ("bit", b.xor(ra[1], rb[1]))
        ea, eb = el(ra), el(rb)
        return ("el", [b.xor(x, y) for x, y in zip(ea, eb)])

    def mul(ra, rb):
        if ra[0] == "bit" and rb[0] == "bit":
            return ("bit", b.and_(ra[1], rb[1]))
        if ra[0] == "bit" or rb[0] == "bit":
            bit, e = (ra[1], rb[1]) if ra[0] == "bit" else (rb[1], ra[1])
            return ("el", [b.and_(bit, x) for x in e])
        ea, eb = ra[1], rb[1]
        prod = [zero] * (2 * k - 1)
        for i in range(k):
            for j in range(k):
                prod[i + j] = b.xor(prod[i + j], b.and_(ea[i], eb[j]))
        for d in range(2 * k - 2, k - 1, -1):
            for tap in taps:
                prod[d - k + tap] = b.xor(prod[d - k + tap], prod[d])
        return ("el", prod[:k])

    def inv(ra):
        if ra[0] == "bit":
            return ("bit", b.inv(ra[1]))
        e = list(ra[1])
        e[0] = b.inv(e[0])
        return ("el", e)

    rep = [("bit", b.key(i)) for i in range(m)]
    rep += [("el", [b.data(l * k + j) for j in range(k)]) for l in range(n)]
    for op, a, c in circuit.gates:
        if op == XOR:
            rep.append(add(rep[a], rep[c]))
        elif op == AND:
            rep.append(mul(rep[a], rep[c]))
        else:
            rep.append(inv(rep[a]))
    for o, wire in enumerate(circuit.outputs):
        e = el(rep[wire])
        for a in range(zero_shares):
            d = b.key(m + a)
            base = k * (n + a * n_out + o)
            e = [b.xor(e[j], b.and_(d, b.data(base + j))) for j in range(k)]
        b.output_word(e)
    return b.build()


class Geometry:
    """Everything the records' lengths follow from, for one setup: the circuit ``C``, the parameters, the mode
    and the kind of instance."""

    def __init__(self, circuit: Circuit, params: Parameters, data_wires: str, kind: str) -> None:
        self.circuit = circuit
        self.params = params
        self.data_wires = data_wires
        self.kind = kind
        self.m, self.n, self.n_out = circuit.m, circuit.n, circuit.n_out
        self.k = params.field_bits
        self.S = params.zero_shares
        self.m_key = self.m + self.S                   # m' = key bits of G
        self.n_elems = self.n + self.S * self.n_out
        self.n_data = self.k * self.n_elems            # data bits of G
        self.n_o = self.k * self.n_out                 # output bits of G
        g = compile_instance_circuit(circuit, self.k, self.S)
        self.g_circuit = g
        if kind == KIND_SS10:
            self.garbled = g.guard()
        else:
            self.garbled = g
        self.garbled_encoding = self.garbled.encode()
        self.table_entries = garbling.table_entries(garbling.parse_circuit(self.garbled_encoding), data_wires)
        self.n_data_labels = self.n_data if data_wires == garbling.MODE_LABELS else 0
        # Sec. 4.3: U_0 = tables || decoding bits || data labels
        self.u0_bits = LABEL_BITS * self.table_entries + self.n_o + LABEL_BITS * self.n_data_labels
        if kind == KIND_SS10:
            self.table_points = 2 * self.m_key + 1
        else:
            self.table_points = bcfe_nc.table_points(self.u0_bits, self.m_key)

    def sizes(self) -> dict:
        """Exact byte counts and group operations (variable-base scalar multiplications) of this setup."""
        p = self.params
        n_inst, gamma = p.n_instances, p.gamma_size
        if self.kind == KIND_SS10:
            comp = (POINT + LABEL_BYTES * (2 * self.m_key + 1) + LABEL_BYTES * self.table_entries
                    + (self.n_o + 7) // 8 + LABEL_BYTES * self.n_data_labels)
            enc_ops = 2 * self.m_key + 2
            inst_key = SCALAR * (self.m_key + 1)
            dec_ops = self.m_key + 1
        else:
            pke = self.table_points
            comp = POINT + (pke + 7) // 8
            enc_ops = pke + 1
            revealed = self.u0_bits + LABEL_BITS * self.m_key
            inst_key = SCALAR * revealed + (revealed + 7) // 8
            dec_ops = revealed
        return {
            "n_instances": n_inst, "gamma_size": gamma, "key_bits_G": self.m_key, "table_entries": self.table_entries,
            "table_points": self.table_points,
            "public_key_bytes": POINT * self.table_points * n_inst,
            "ciphertext_bytes": comp * n_inst, "component_bytes": comp,
            "key_bytes": inst_key * gamma, "instance_key_bytes": inst_key,
            "encrypt_group_ops": enc_ops * n_inst, "decrypt_group_ops": dec_ops * gamma,
            "setup_group_ops": self.table_points * n_inst,
        }


# ---------------------------------------------------------------------------
# keys of the instances, the PRF, the shares


def instance_scalar(msk_seed: bytes, instance: int, position: int) -> int:
    """The secret scalar of position *position* of instance *instance*: ``SHAKE-256("PYFE4AI-BCFE-GVW12-SK" ||
    seed(32) || u32(instance) || u32(position))[0:64]`` little-endian mod ``l`` (0 raises, probability
    ``2^-252``)."""
    s = int.from_bytes(hashlib.shake_256(SK_DST + msk_seed + _u32(instance) + _u32(position)).digest(64),
                       "little") % r255.L
    if s == 0:
        raise FESchemeError("a derived secret scalar is 0 (probability 2^-252): set up again")
    return s


def _scalar_bytes(s: int) -> bytes:
    return s.to_bytes(SCALAR, "little")


def _encode_point(point) -> bytes:
    return eg._b(point)


def table_of(msk_seed: bytes, instance: int, points: int) -> bytes:
    """The public-key table of *instance*: ``s B`` for positions ``0 .. points - 1``."""
    ops = backend.ops()
    return b"".join(_encode_point(ops.r255_mul_base(instance_scalar(msk_seed, instance, pos)))
                    for pos in range(points))


class Stream:
    """Bytes of ``SHAKE-256(material)`` read in order (the XOF output is prefix-consistent)."""

    def __init__(self, material: bytes, hint: int = 256) -> None:
        self._material = material
        self._buf = hashlib.shake_256(material).digest(hint)
        self._pos = 0

    def read(self, n: int) -> bytes:
        while self._pos + n > len(self._buf):
            self._buf = hashlib.shake_256(self._material).digest(2 * len(self._buf) + n)
        out = self._buf[self._pos:self._pos + n]
        self._pos += n
        return out

    def below(self, bound: int) -> int:
        """A uniform int in ``[0, bound)`` (rejection sampling on 4 bytes)."""
        limit = (1 << 32) // bound * bound
        while True:
            v = int.from_bytes(self.read(4), "little")
            if v < limit:
                return v % bound


def _subset(stream: Stream, n: int, size: int) -> list:
    """A uniform *size*-subset of ``[0, n)``, sorted (partial Fisher-Yates)."""
    items = list(range(n))
    for i in range(size):
        j = i + stream.below(n - i)
        items[i], items[j] = items[j], items[i]
    return sorted(items[:size])


def prf_stream(dst: bytes, prf_key: bytes, pp_digest: bytes, w_packed: bytes, extra: bytes = b"") -> Stream:
    """The PRF of a key: ``SHAKE-256(dst || prf_key(32) || pp_digest(32) || u32(len(w)) || w || extra)``."""
    return Stream(dst + prf_key + pp_digest + _u32(len(w_packed)) + w_packed + extra)


def key_sets(prf_key: bytes, pp_digest: bytes, w_packed: bytes, params: Parameters) -> tuple:
    """``(Gamma, Delta)`` of the key bits *w_packed*: two sorted lists, from one PRF stream (``Gamma`` first)."""
    stream = prf_stream(SETS_DST, prf_key, pp_digest, w_packed)
    gamma = _subset(stream, params.n_instances, params.gamma_size)
    delta = _subset(stream, params.zero_shares, params.delta_size)
    return gamma, delta


def key_bits_of(w_bits: list, delta: list, zero_shares: int) -> list:
    """``kappa = w || indicator(Delta)``, the key bits of ``G``."""
    ind = [0] * zero_shares
    for a in delta:
        ind[a] = 1
    return list(w_bits) + ind


def make_shares(x_bits: list, geo: Geometry, rand) -> list:
    """The packed plaintext of every instance (instance ``i`` at point ``i + 1``): ``mu_l(i + 1)`` for every data
    bit, then ``zeta_{a,o}(i + 1)``. Coefficients from *rand*, ``ceil(k / 8)`` bytes each masked to ``k`` bits, in
    the order: ``t`` coefficients of every ``mu_l`` (``l`` in order), then ``D t`` of every ``zeta_{a,o}`` (``a``
    major)."""
    p, k = geo.params, geo.k
    nb = (k + 7) // 8
    mask = (1 << k) - 1

    def coeff() -> int:
        return int.from_bytes(rand(nb), "little") & mask

    polys = [[bit] + [coeff() for _ in range(p.t)] for bit in x_bits]
    polys += [[0] + [coeff() for _ in range(p.degree * p.t)] for _ in range(geo.S * geo.n_out)]
    out = []
    for i in range(p.n_instances):
        x = i + 1
        bits = []
        for poly in polys:
            v = gf2k.evaluate(poly, x, k)
            bits.extend((v >> j) & 1 for j in range(k))
        out.append(garbling.pack_bits(bits, geo.n_data))
    return out


def interpolate_outputs(geo: Geometry, gamma: list, outputs: list) -> list:
    """``C(w, x)`` from the packed outputs of ``G`` at the instances of *gamma*; ``None`` if an output is not a
    bit."""
    k = geo.k
    lam = gf2k.lagrange_at_zero([i + 1 for i in gamma], k)
    out = []
    for o in range(geo.n_out):
        acc = 0
        for coef, packed in zip(lam, outputs):
            bits = garbling.unpack_bits(packed, geo.n_o)
            val = sum(bits[o * k + j] << j for j in range(k))
            acc ^= gf2k.mul(coef, val, k)
        if acc not in (0, 1):
            return None
        out.append(acc)
    return out


# ---------------------------------------------------------------------------
# the Sec. 4.3 instance (the bit encryption itself: pyfe4ai.primitives.bcfe_nc)


def gvw12_key_positions(geo: Geometry, kappa: list, r_bits: list) -> list:
    """The table positions a Sec. 4.3 instance key reveals (:func:`~pyfe4ai.primitives.bcfe_nc.key_positions`)."""
    return bcfe_nc.key_positions(geo.u0_bits, geo.m_key, kappa, r_bits)


def gvw12_r_bits(prf_key: bytes, pp_digest: bytes, w_packed: bytes, instance: int, count: int) -> list:
    """The key's random bits ``r`` of Sec. 4.1 in *instance* (PRF on ``w``, so the key is deterministic)."""
    stream = prf_stream(NCR_DST, prf_key, pp_digest, w_packed, _u32(instance))
    return garbling.unpack_bits(stream.read((count + 7) // 8), 8 * ((count + 7) // 8))[:count]


# ---------------------------------------------------------------------------
# the digest of the public parameters


def pp_digest(fields: dict, pks: bytes) -> bytes:
    """``SHAKE-256("PYFE4AI-BCFE-GVW12-PP" || ...)[0:32]`` over every field of the public parameters but the digest
    (text fields length-prefixed, ints as ``u32``, the nonce as its 32 bytes, the public keys as ``u64(len) ||
    SHAKE-256(pks)[0:32]``)."""
    out = PP_DST
    for name in ("scheme", "kem", "gc", "gc_hash", "sharing", "data_wires"):
        out += _field(fields[name].encode("utf-8"))
    out += _u32(fields["bcfe_version"]) + _u32(fields["label_bits"])
    out += _field(json.dumps(fields["circuit"], sort_keys=True, separators=(",", ":")).encode("utf-8"))
    out += _field(fields["circuit_encoding"])
    for name in ("q", "stat_param", "degree", "field_bits", "n_instances", "threshold", "gamma_size", "zero_shares",
                 "delta_size", "table_points"):
        out += _u32(fields[name])
    out += fields["setup_nonce"] + _u64(len(pks)) + hashlib.shake_256(pks).digest(DIGEST_BYTES)
    return hashlib.shake_256(out).digest(DIGEST_BYTES)



