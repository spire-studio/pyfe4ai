"""Discrete Gaussian over the integers with an arbitrary centre, ``D_{Z,sigma,c}``.

The trapdoor samplers of :mod:`pyfe4ai.primitives.lattice.trapdoor` need
one-dimensional samples whose centre is a real number that depends on secret
data (Klein's algorithm over the gadget lattice, the randomised rounding of
the perturbation). :func:`~pyfe4ai.primitives.sampling.discrete_gaussian_facct`
samples centred Gaussians only. This module samples ``D_{Z,sigma,c}`` for a
width ``SIGMA_MIN <= sigma <= SIGMA_MAX`` and any centre ``c`` given in fixed
point with :data:`CENTER_BITS` fractional bits.

The algorithm is the isochronous rejection sampler of Falcon's ``SamplerZ``
(Howe, Prest, Ricosset, Rossi, "Isochronous Gaussian Sampling: From Inception
to Implementation", PQCrypto 2020), with a base of its own width. Write
``c = floor(c) + f``, ``0 <= f < 1``. One trial draws

1. ``w = getrandbits(TRIAL_BITS)`` (one call): ``u`` its top
   :data:`CDT_BITS` bits, ``b`` the next bit, ``v`` the low :data:`EXP_BITS`
   bits;
2. ``z0`` = the number of thresholds ``T_i <= u`` of the base table (every
   entry read), so ``z0`` follows the half-Gaussian ``D_{Z>=0, SIGMA_MAX}``;
3. ``z = z0 + 1`` if ``b = 1``, else ``z = -z0``;
4. ``t = (z - f)^2 / (2 sigma^2) - z0^2 / (2 SIGMA_MAX^2) + ln(sigma / SIGMA_MIN)``
   in fixed point (``_trial_exponent``), and accepts ``floor(c) + z`` iff
   ``v < exp(-t)`` in fixed point (:func:`exp_neg_fixed`).

Every integer ``z`` is a candidate of exactly one sign ``b``, with probability
proportional to ``exp(-z0^2 / (2 SIGMA_MAX^2))``, and ``t >= 0`` because
``|z - f| >= z0`` and ``sigma <= SIGMA_MAX``; so an accepted ``z`` follows
``D_{Z, sigma, f}``. The factor ``SIGMA_MIN / sigma`` (the logarithm in ``t``)
makes the acceptance rate ``SIGMA_MIN rho_{sigma,f}(Z) / (2 sigma
rho_{SIGMA_MAX}(Z>=0))``, which does not depend on ``sigma`` or ``f`` while
``sigma`` is above the smoothing parameter of ``Z`` (about 2.13 for
``2^-128``; :data:`SIGMA_MIN` is 2.25): about 0.338, so 3 trials per sample on
average, and the number of trials says nothing about the centre, the width or
the sample.

**The specification is the integer arithmetic below**, not real numbers: the
base thresholds (:func:`base_cdt`, computed once with correctly rounded MPFR
arithmetic), the width constants (:func:`center_table`: ``c = floor(2^130 /
(2 sigma^2))`` and the logarithm), the exponent (``_trial_exponent``:
``t1 = floor(d^2 c / 2^138)`` for ``d = |z 2^64 - frac|``, exact up to the
floors, and ``t2`` with the same scaling) and the exponential
(:func:`exp_neg_fixed`, the algorithm and tables of ``exp_neg_a`` in
``rust/core/src/facct.rs``: error below ``2^-110``). The native kernel
(``rust/core/src/gauss_center.rs``) does the same integer operations in the
same order with the same bit draws, without branches or table lookups on
secret data, so for a given bit source both return the same samples.
Precision: ``t`` is within about ``2^-117`` of its real value for the centre
given, the acceptance probability within ``2^-110`` of ``exp(-t)``, and the
base table cuts the half-Gaussian at ``2^-128``; one sample is within about
``2^-120`` of ``D_{Z,sigma,c}`` in statistical distance, and every probability
within a relative ``2^-104`` (the exact output distribution of the integer
algorithm, computed in the tests for several widths and centres). That is not the ``2^-128`` per
sample of the library's ``standard`` budgets: this sampler serves the
toy-only lattice trapdoor schemes. (An earlier development version of the
exponent used a 64-bit ``1 / (sigma sqrt 2)``, which left ``t`` off by about
``2^-56`` and a sample about ``2^-62`` from the distribution.)

This Python function is the reference. CPython's integers take
data-dependent time, so it is *not* constant-time. The native kernel has no
branch, memory access or division on secret values, but on an Apple M4 Max its
time still depends slightly on the values drawn, hence on the sample (see its
header and *Side channels* in the documentation).
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError

#: Fractional bits of a centre -- ``c = C / 2^CENTER_BITS`` for an integer ``C``.
CENTER_BITS = 64
#: Fractional bits of the exponent and of the acceptance test (``F`` of
#: ``rust/core/src/facct.rs``).
EXP_BITS = 120
#: Bits of the base thresholds.
CDT_BITS = 128
#: Bits of one trial's ``getrandbits`` call: ``u``, ``b``, ``v``.
TRIAL_BITS = CDT_BITS + 1 + EXP_BITS
#: ``c = floor(2^_C_SHIFT / (2 sigma^2))``: about 124 significant bits for the widths of the range.
_C_SHIFT = 130
#: The smallest and largest width (standard deviation) the sampler accepts.
SIGMA_MIN = Fraction(9, 4)
SIGMA_MAX = Fraction(25, 4)

_ONE = 1 << EXP_BITS
_MAX128 = (1 << 128) - 1
#: floor(ln 2 2^120), as facct.rs.
_LN2 = 0xB17217F7D1CF79ABC9E3B39803F2F6
#: floor(2^176 / _LN2), as facct.rs.
_INV_LN2 = 0x171547652B82FE1
#: floor(2^120 exp(-j / 64)), j < 64, as facct.rs.
_EXP_J64 = (
    0x1000000000000000000000000000000, 0xFC07F55FF77D2493E885EEAA756AD5, 0xF81FAB5445AEBC8A58055FCBBB139A,
    0xF446E357F67DFD8E33BD6C7D23C684, 0xF07D5FDE38151E72F18FF03049AC5D, 0xECC2E44E820D18C3CC6F189C52B0B3,
    0xE9173500CBE0159AA3084A1DDD389D, 0xE57A1739D263EC948222E86239E16E, 0xE1EB51276C110C3C3EB1269F2F5D4A,
    0xDE6AA9DCEBDB100B56A61A9A32D7CD, 0xDAF7E94F9261313D5FD7D70A5ED575, 0xD792D8530D3DA5312B5ABCB3CEAC1E,
    0xD43B4096043BDE02C9DD90522BBE5C, 0xD0F0EC9EB43E8078E9AF6BB3A3E274, 0xCDB3A7C7979EBD5C80489DADED79AE,
    0xCA833E3C1BCF93E90747D19AC1D33D, 0xC75F7CF564105743415CBC9D6368F3, 0xC44831B718FAA1D9C29D8D982ED75C,
    0xC13D2B0C44B8AF4A68AA4E7EF9FA53, 0xBE3E38443BB1DFEF65597DAACDCF1B, 0xBB4B296F917BF09A22FBAA27077B85,
    0xB863CF5D19E0354E91DBB1734BD4AD, 0xB587FB96F5C4E712A053451F9FF0EC, 0xB2B7805FABCB5327CDBAD0E5A252D4,
    0xAFF230AF4C747553D8DB804C224277, 0xAD37E030A19E3F45315A9F67EFBE59, 0xAA88633E692C84AB9760AFF641E870,
    0xA7E38EE09AB136588E4FA88F63BE82, 0xA54938C9B7E846B122756D14A7C2C4, 0xA2B9375427DC3EF5FDB601369D6CEA,
    0xA033617F9C893772B7F2708EA14D50, 0x9DB78EEE82D48C8C5E432E3C71DAE4, 0x9B4597E37CB04FF3D675A35530CDD7,
    0x98DD553EE54217FD5F7533AF59A20A, 0x967EA07C5EE56F5527376EFE92EA16, 0x942953B06AE2C503C6E249A5881FE9,
    0x91DD49860AB457FE49ECBC03DE5C55, 0x8F9A5D3C6AB3325DE98839AE4ABEAF, 0x8D606AA49606DEDD68C91A372C64F1,
    0x8B2F4E1F33B3176667EE084844E87B, 0x8906E49A4C9F3D5958A5D1795C6AF8, 0x86E70B8F1A73FBD81858E18D95147B,
    0x84CFA0FFDF2C01BE9229F8BEEBDB8B, 0x82C08375C5354C26FED9D9AF334631, 0x80B991FEC8010361182AA185169DE3,
    0x7EBAAC2BA4E0732D70709E3A7DB50C, 0x7CC3B20DD40E2BE08458B36FA8909D, 0x7AD4843589C2DCD459C11C65AD53FF,
    0x78ED03AFBF35F94BBF0F4CFFC58234, 0x770D1204436AB7A78E839F14AD09A9, 0x75349133D3AA7794A488EE1B42C1FC,
    0x736363B63B8E16B04B525F1016963F, 0x71996C787C78341066BFC732C2072F, 0x6FD68EDAFC62DA2C387C104885E875,
    0x6E1AAEAFBBE37BD9969B58182A099B, 0x6C65B0389348A4783A2244922DCADB, 0x6AB7782576B52D00953B6EA1C5FEC2,
    0x690FEB92C11D37848438F858B46A11, 0x676EF0078609A0CD266EE7B4CDB93C, 0x65D46B73EA0704291E4F81A405658F,
    0x6440442F81A5D8382985CFA3934786, 0x62B260F7B6F194931DB7AF62AD2BC7, 0x612AA8EE354537A06E4AC78BAFA878,
    0x5FA903975B63E9BBEA189925BAC0F8,
)
#: floor(2^120 / i!), i <= 30, as facct.rs (the Horner rule uses i <= 15).
_INV_FACT = tuple((1 << EXP_BITS) // _f for _f in (
    1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800, 87178291200,
    1307674368000,
))
#: Entries of the base table -- the half-Gaussian of width SIGMA_MAX puts less
#: than 2^-130 beyond them.
CDT_SIZE = 83


def exp_neg_fixed(a: int) -> int:
    """``exp(-a / 2^120)`` in fixed point (120 fractional bits) for ``0 <= a < 2^128``.

    The integer algorithm of ``exp_neg_a`` in ``rust/core/src/facct.rs``
    (error below ``2^-110``; 0 for ``a >= 120``): ``a = m ln 2 + j / 64 +
    r2``, a Horner sum of 16 Taylor terms of ``exp(-r2)``, the table entry of
    ``exp(-j / 64)``, a shift by ``m``.
    """
    if a > 120 * _ONE - 1:
        return 0
    est = ((a >> 64) * _INV_LN2) >> 112
    m = est + (1 if a >= (est + 1) * _LN2 else 0)
    r = a - m * _LN2
    j = r >> (EXP_BITS - 6)
    r2 = r - (j << (EXP_BITS - 6))
    p = _INV_FACT[15]
    for i in range(14, -1, -1):
        p = _INV_FACT[i] - ((p * r2) >> EXP_BITS)
    return ((_EXP_J64[j] * p) >> EXP_BITS) >> m


@lru_cache(maxsize=1)
def base_cdt() -> tuple:
    """The thresholds ``T_i = floor(2^128 P[z0 <= i])``, ``i < CDT_SIZE``, of
    ``D_{Z>=0, SIGMA_MAX}`` (MPFR at 640 bits: the same on every platform)."""
    with gp.context(precision=640, round=gp.RoundToNearest):
        s2 = gp.mpfr(SIGMA_MAX.numerator ** 2) / gp.mpfr(SIGMA_MAX.denominator ** 2)
        weights = [gp.exp(-gp.mpfr(i * i) / (2 * s2)) for i in range(CDT_SIZE + 160)]
        total = sum(weights)
        out, acc = [], gp.mpfr(0)
        for w in weights[:CDT_SIZE]:
            acc += w
            out.append(int(gp.floor(acc / total * (gp.mpfr(2) ** CDT_BITS))))
    if out[-1] >= 1 << CDT_BITS:
        raise AssertionError("base table overflow")
    return tuple(out)


class CenterTable(NamedTuple):
    """The constants of one width: ``sigma^2`` (exact), ``c = floor(2^130 /
    (2 sigma^2))``, ``log_ratio = floor(2^120 ln(sigma / SIGMA_MIN))``."""

    sigma_sq: Fraction
    c: int
    log_ratio: int


#: floor(2^130 / (2 SIGMA_MAX^2)).
_C_MAX = ((1 << _C_SHIFT) * SIGMA_MAX.denominator ** 2) // (2 * SIGMA_MAX.numerator ** 2)


def _exact(value) -> Fraction:
    """*value* as a ``Fraction``: an ``int`` (not a ``bool``), a ``Fraction``,
    or a gmpy2 ``mpz`` / ``mpq``; nothing else (floats are not exact)."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    if type(value) in (type(gp.mpz(0)), type(gp.mpq(0))):
        q = gp.mpq(value)
        return Fraction(int(q.numerator), int(q.denominator))
    raise FEValidationError("a width or centre must be an exact rational number (int, Fraction, mpz or mpq), "
                            "got {!r}".format(value))


@lru_cache(maxsize=256)
def _center_table(sigma_sq: Fraction) -> CenterTable:
    if not SIGMA_MIN ** 2 <= sigma_sq <= SIGMA_MAX ** 2:
        raise FEValidationError("sigma^2 = {} outside [{}, {}] (sigma in [SIGMA_MIN, SIGMA_MAX])".format(
            sigma_sq, SIGMA_MIN ** 2, SIGMA_MAX ** 2))
    c = ((1 << _C_SHIFT) * sigma_sq.denominator) // (2 * sigma_sq.numerator)
    with gp.context(precision=400, round=gp.RoundToNearest):
        ratio = gp.mpfr(gp.mpq(sigma_sq.numerator * SIGMA_MIN.denominator ** 2,
                               sigma_sq.denominator * SIGMA_MIN.numerator ** 2))
        log_ratio = int(gp.floor(gp.log(ratio) / 2 * gp.mpfr(2) ** EXP_BITS))
    return CenterTable(sigma_sq, c, log_ratio)


def center_table(sigma_sq) -> CenterTable:
    """The constants of the width ``sqrt(sigma_sq)`` (cached).

    Args:
        sigma_sq: ``sigma^2``, an exact rational (``int``, ``Fraction`` or
            ``mpq``) in ``[SIGMA_MIN^2, SIGMA_MAX^2]``.

    Raises:
        FEValidationError: For a width outside the range or not exact.
    """
    return _center_table(_exact(sigma_sq))


def fixed_center(value) -> int:
    """``floor(value 2^CENTER_BITS)`` for an exact rational *value*: the
    fixed-point centre of :func:`discrete_gaussian_center`."""
    v = _exact(value)
    return (v.numerator << CENTER_BITS) // v.denominator


def _trial_exponent(table: CenterTable, z0: int, z: int, frac: int) -> int:
    """``t`` of one trial, 120 fractional bits, saturated at ``2^128 - 1``:
    ``t1 = floor(d^2 c / 2^138)`` (``d^2`` has 128 fractional bits, ``c``
    130), ``t2 = floor(z0^2 c_max / 2^10)``, ``t = t1 - t2`` (at least 0) plus
    the logarithm."""
    d = abs((z << CENTER_BITS) - frac)
    t1 = min((d * d * table.c) >> (2 * CENTER_BITS + _C_SHIFT - EXP_BITS), _MAX128)
    t2 = (z0 * z0 * _C_MAX) >> (_C_SHIFT - EXP_BITS)
    return min(max(t1 - t2, 0) + table.log_ratio, _MAX128)


def _sample_one(table: CenterTable, cdt: tuple, center: int, rng) -> int:
    base = center >> CENTER_BITS
    frac = center - (base << CENTER_BITS)
    v_mask = _ONE - 1
    while True:
        w = rng.getrandbits(TRIAL_BITS)
        u, b, v = w >> (EXP_BITS + 1), (w >> EXP_BITS) & 1, w & v_mask
        z0 = 0
        for threshold in cdt:
            z0 += u >= threshold
        z = z0 + 1 if b else -z0
        if v < exp_neg_fixed(_trial_exponent(table, z0, z, frac)):
            return base + z


def _gaussian_center_reference(sigma_sq, centers, rng) -> list:
    """:func:`discrete_gaussian_center` in Python (the reference)."""
    from pyfe4ai.primitives import sampling

    table = center_table(sigma_sq)
    cdt = base_cdt()
    rng = rng or sampling._OS_RANDOM
    return [_sample_one(table, cdt, int(c), rng) for c in centers]


def discrete_gaussian_center(sigma_sq, centers, rng=None) -> list:
    """One sample of ``D_{Z, sigma, c}`` per centre ``c`` of *centers*.

    Args:
        sigma_sq: ``sigma^2`` (exact rational), with ``SIGMA_MIN <= sigma <=
            SIGMA_MAX``.
        centers: Centres in fixed point: integers ``C`` for ``c = C /
            2^CENTER_BITS`` (see :func:`fixed_center`).
        rng: Bit source with ``getrandbits`` (default: ``os.urandom`` read in
            blocks); an :class:`~pyfe4ai.primitives.sampling.XofRandom` gives
            derandomised sampling. The samples consume one
            ``getrandbits(TRIAL_BITS)`` per trial, in the order of *centers*.

    Returns:
        A list of ``int``, one per centre.

    With the native backend (:mod:`pyfe4ai.backend`) the extension draws the
    same bits and returns the same samples when *rng* is an
    :class:`~pyfe4ai.primitives.sampling.XofRandom` or ``None``, for centres
    whose integer part fits 63 bits.
    """
    centers = list(centers)
    if not centers:
        center_table(sigma_sq)
        return []
    from pyfe4ai import backend

    return backend.ops().gaussian_center(sigma_sq, centers, rng)
