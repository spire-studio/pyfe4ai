"""ML-KEM-768 (FIPS 203), reference implementation: the lattice half of the hybrid label KEM of ``bcfe/gc_mlkem``.

The algorithms of FIPS 203 (August 2024) with the parameters of ML-KEM-768 (``k = 3``, ``eta1 = eta2 = 2``,
``du = 10``, ``dv = 4``): :func:`keygen_internal` (``ML-KEM.KeyGen_internal(d, z)``, Algorithm 16),
:func:`encaps_internal` (``ML-KEM.Encaps_internal(ek, m)``, Algorithm 17), :func:`decaps_internal`
(``ML-KEM.Decaps_internal(dk, c)``, Algorithm 18, with the implicit rejection), and the input checks of
Sec. 7.2 / 7.3 (:func:`check_encapsulation_key`: the modulus check of ``ek``). The randomness is an argument
(``d``, ``z``, ``m``, 32 bytes each): the callers derive it from their own seeds, so that this module and the
native implementation (the ``ml-kem`` crate of RustCrypto, through the extension) give the same bytes.

Also :func:`uniform_encapsulation_key`: an encapsulation key ``ByteEncode_12(t) || rho`` whose ``t`` is uniform in
the NTT domain, hashed from a seed -- one for which no decapsulation key is known (for a uniform ``t`` a short
secret ``s`` with ``t = A s + e`` exists only with negligible probability), and against which an encapsulation
hides its message under the Module-LWE assumption of ML-KEM itself (the step of the IND-CPA proof of K-PKE that
replaces ``t`` by a uniform vector). ``bcfe/gc_mlkem`` uses it for the positions a key does not select (h').

Pure Python on Python integers, a reference and a test oracle (a few milliseconds per operation), **not constant
time** (the secret ``s``, the message and the rejection branch go through data-dependent Python operations).
"""

from __future__ import annotations

import hashlib
import hmac

#: The ring and the parameters of ML-KEM-768.
N = 256
Q = 3329
K = 3
ETA1 = 2
ETA2 = 2
DU = 10
DV = 4
#: Sizes in bytes.
EK_BYTES = 384 * K + 32           # 1184
DK_BYTES = 768 * K + 96           # 2400
CT_BYTES = 32 * (DU * K + DV)     # 1088
SEED_BYTES = 64                   # d || z
SS_BYTES = 32

_ZETA = 17


def _bitrev7(i: int) -> int:
    return int("{:07b}".format(i)[::-1], 2)


_ZETAS = [pow(_ZETA, _bitrev7(i), Q) for i in range(128)]
_GAMMAS = [pow(_ZETA, 2 * _bitrev7(i) + 1, Q) for i in range(128)]
_N_INV = 3303  # 128^-1 mod q


# ------------------------------------------------------------------ hashes (FIPS 203 Sec. 4.1)

def _h(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def _j(data: bytes) -> bytes:
    return hashlib.shake_256(data).digest(32)


def _g(data: bytes) -> tuple:
    out = hashlib.sha3_512(data).digest()
    return out[:32], out[32:]


def _prf(eta: int, s: bytes, b: int) -> bytes:
    return hashlib.shake_256(s + bytes([b])).digest(64 * eta)


# ------------------------------------------------------------------ encodings (Sec. 4.2.1)

def byte_encode(f: list, d: int) -> bytes:
    """``ByteEncode_d`` (Algorithm 5): 256 integers of ``d`` bits, least significant bit first."""
    acc, nbits, out = 0, 0, bytearray()
    for a in f:
        acc |= a << nbits
        nbits += d
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    return bytes(out)


def byte_decode(data: bytes, d: int) -> list:
    """``ByteDecode_d`` (Algorithm 6); for ``d = 12`` the integers are reduced mod ``q``."""
    value = int.from_bytes(data, "little")
    mask = (1 << d) - 1
    out = [(value >> (d * i)) & mask for i in range(N)]
    return [a % Q for a in out] if d == 12 else out


def _compress(x: int, d: int) -> int:
    return ((x << d) + Q // 2) // Q % (1 << d)


def _decompress(y: int, d: int) -> int:
    return (y * Q + (1 << (d - 1))) >> d


# ------------------------------------------------------------------ sampling (Sec. 4.2.2)

def sample_ntt(seed: bytes) -> list:
    """``SampleNTT`` (Algorithm 7) of a 34-byte input: rejection sampling of 12-bit values below ``q`` from
    SHAKE128."""
    stream = hashlib.shake_128(seed).digest(840)
    out, pos = [], 0
    while len(out) < N:
        if pos + 3 > len(stream):  # extend (probability below 2^-200 for 840 bytes, kept for exactness)
            stream = hashlib.shake_128(seed).digest(len(stream) * 2)
        c0, c1, c2 = stream[pos], stream[pos + 1], stream[pos + 2]
        pos += 3
        d1 = c0 + 256 * (c1 % 16)
        d2 = c1 // 16 + 16 * c2
        if d1 < Q:
            out.append(d1)
        if d2 < Q and len(out) < N:
            out.append(d2)
    return out


def _cbd(data: bytes, eta: int) -> list:
    """``SamplePolyCBD_eta`` (Algorithm 8)."""
    bits = int.from_bytes(data, "little")
    out = []
    for i in range(N):
        x = sum((bits >> (2 * i * eta + j)) & 1 for j in range(eta))
        y = sum((bits >> (2 * i * eta + eta + j)) & 1 for j in range(eta))
        out.append((x - y) % Q)
    return out


# ------------------------------------------------------------------ NTT (Sec. 4.3)

def ntt(f: list) -> list:
    """Algorithm 9."""
    f = list(f)
    i = 1
    length = 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = _ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = zeta * f[j + length] % Q
                f[j + length] = (f[j] - t) % Q
                f[j] = (f[j] + t) % Q
        length //= 2
    return f


def ntt_inv(f: list) -> list:
    """Algorithm 10."""
    f = list(f)
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = _ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = zeta * (f[j + length] - t) % Q
        length *= 2
    return [a * _N_INV % Q for a in f]


def _mul_ntt(f: list, g: list) -> list:
    """Algorithms 11 and 12."""
    out = [0] * N
    for i in range(128):
        a0, a1, b0, b1 = f[2 * i], f[2 * i + 1], g[2 * i], g[2 * i + 1]
        out[2 * i] = (a0 * b0 + a1 * b1 % Q * _GAMMAS[i]) % Q
        out[2 * i + 1] = (a0 * b1 + a1 * b0) % Q
    return out


def _add(f: list, g: list) -> list:
    return [(a + b) % Q for a, b in zip(f, g)]


def _sub(f: list, g: list) -> list:
    return [(a - b) % Q for a, b in zip(f, g)]


def _matrix(rho: bytes) -> list:
    """``A[i][j] = SampleNTT(rho || j || i)``."""
    return [[sample_ntt(rho + bytes([j, i])) for j in range(K)] for i in range(K)]


# ------------------------------------------------------------------ K-PKE (Sec. 5)

def _pke_keygen(d: bytes) -> tuple:
    rho, sigma = _g(d + bytes([K]))
    a = _matrix(rho)
    s = [ntt(_cbd(_prf(ETA1, sigma, i), ETA1)) for i in range(K)]
    e = [ntt(_cbd(_prf(ETA1, sigma, K + i), ETA1)) for i in range(K)]
    t = []
    for i in range(K):
        acc = e[i]
        for j in range(K):
            acc = _add(acc, _mul_ntt(a[i][j], s[j]))
        t.append(acc)
    ek = b"".join(byte_encode(p, 12) for p in t) + rho
    dk = b"".join(byte_encode(p, 12) for p in s)
    return ek, dk


def _pke_encrypt(ek: bytes, m: bytes, r: bytes) -> bytes:
    t = [byte_decode(ek[384 * i:384 * (i + 1)], 12) for i in range(K)]
    rho = ek[384 * K:]
    a = _matrix(rho)
    y = [ntt(_cbd(_prf(ETA1, r, i), ETA1)) for i in range(K)]
    e1 = [_cbd(_prf(ETA2, r, K + i), ETA2) for i in range(K)]
    e2 = _cbd(_prf(ETA2, r, 2 * K), ETA2)
    u = []
    for i in range(K):
        acc = [0] * N
        for j in range(K):
            acc = _add(acc, _mul_ntt(a[j][i], y[j]))  # A^T y
        u.append(_add(ntt_inv(acc), e1[i]))
    mu = [_decompress(bit, 1) for bit in byte_decode(m, 1)]
    acc = [0] * N
    for j in range(K):
        acc = _add(acc, _mul_ntt(t[j], y[j]))
    v = _add(_add(ntt_inv(acc), e2), mu)
    c1 = b"".join(byte_encode([_compress(x, DU) for x in p], DU) for p in u)
    c2 = byte_encode([_compress(x, DV) for x in v], DV)
    return c1 + c2


def _pke_decrypt(dk: bytes, c: bytes) -> bytes:
    c1, c2 = c[:32 * DU * K], c[32 * DU * K:]
    u = [[_decompress(y, DU) for y in byte_decode(c1[32 * DU * i:32 * DU * (i + 1)], DU)] for i in range(K)]
    v = [_decompress(y, DV) for y in byte_decode(c2, DV)]
    s = [byte_decode(dk[384 * i:384 * (i + 1)], 12) for i in range(K)]
    acc = [0] * N
    for i in range(K):
        acc = _add(acc, _mul_ntt(s[i], ntt(u[i])))
    w = _sub(v, ntt_inv(acc))
    return byte_encode([_compress(x, 1) for x in w], 1)


# ------------------------------------------------------------------ ML-KEM (Sec. 6, 7)

def _bytes(data, length: int, what: str) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("{} must be bytes, not {}".format(what, type(data).__name__))
    data = bytes(data)
    if len(data) != length:
        raise ValueError("{} must be {} bytes, got {}".format(what, length, len(data)))
    return data


def check_encapsulation_key(ek) -> bytes:
    """The input check of FIPS 203 Sec. 7.2: *ek* has 1184 bytes and ``ByteEncode_12(ByteDecode_12(ek))`` equals
    its first 1152 bytes (every coefficient below ``q``). Returns *ek*.

    Raises:
        TypeError: For an *ek* that is not bytes.
        ValueError: Otherwise.
    """
    ek = _bytes(ek, EK_BYTES, "the encapsulation key")
    for i in range(K):
        part = ek[384 * i:384 * (i + 1)]
        if byte_encode(byte_decode(part, 12), 12) != part:
            raise ValueError("the encapsulation key fails the modulus check")
    return ek


def keygen_internal(seed) -> tuple:
    """``ML-KEM.KeyGen_internal(d, z)`` of the 64-byte ``seed = d || z``: ``(ek, dk)`` (1184 and 2400 bytes).

    Raises:
        TypeError, ValueError: For a seed that is not 64 bytes.
    """
    seed = _bytes(seed, SEED_BYTES, "the seed")
    d, z = seed[:32], seed[32:]
    ek, dk_pke = _pke_keygen(d)
    return ek, dk_pke + ek + _h(ek) + z


def encaps_internal(ek, m) -> tuple:
    """``ML-KEM.Encaps_internal(ek, m)``: ``(shared key K (32 bytes), ciphertext c (1088 bytes))`` for the
    32-byte randomness *m*; *ek* must pass :func:`check_encapsulation_key`.

    Raises:
        TypeError, ValueError: For inputs of another type or length, or an *ek* that fails the modulus check.
    """
    ek = check_encapsulation_key(ek)
    m = _bytes(m, 32, "m")
    shared, r = _g(m + _h(ek))
    return shared, _pke_encrypt(ek, m, r)


def decaps_internal(dk, c) -> bytes:
    """``ML-KEM.Decaps_internal(dk, c)``: the 32-byte shared key, or the implicit-rejection key ``J(z || c)`` for a
    ciphertext that does not re-encrypt to itself.

    Raises:
        TypeError, ValueError: For inputs of another type or length, or a *dk* whose ``H(ek)`` is not the hash of
            its ``ek`` (the hash check of FIPS 203 Sec. 7.3).
    """
    dk = _bytes(dk, DK_BYTES, "the decapsulation key")
    c = _bytes(c, CT_BYTES, "the ciphertext")
    dk_pke, ek = dk[:384 * K], dk[384 * K:768 * K + 32]
    h, z = dk[768 * K + 32:768 * K + 64], dk[768 * K + 64:]
    if not hmac.compare_digest(_h(ek), h):  # the hash check of FIPS 203 Sec. 7.3
        raise ValueError("the decapsulation key fails the hash check")
    m = _pke_decrypt(dk_pke, c)
    shared, r = _g(m + h)
    rejected = _j(z + c)
    ok = hmac.compare_digest(_pke_encrypt(ek, m, r), c)
    return shared if ok else rejected


def uniform_encapsulation_key(xof_seed: bytes) -> bytes:
    """An encapsulation key with a uniform ``t`` (see the module documentation): the first 32 bytes of
    ``SHAKE-256(xof_seed)`` are ``rho``, then 12-bit little-endian chunks below ``q`` fill ``t`` (rejection
    sampling, as SampleNTT), polynomial 0 first. Deterministic in *xof_seed*; passes the modulus check.
    """
    if not isinstance(xof_seed, (bytes, bytearray, memoryview)):
        raise TypeError("xof_seed must be bytes")
    length = 32 + 3 * K * N  # rho, then 1.5 bytes per draw: ample (acceptance 3329 / 4096)
    while True:
        stream = hashlib.shake_256(bytes(xof_seed)).digest(length)
        rho, pos, coeffs = stream[:32], 32, []
        while len(coeffs) < K * N and pos + 3 <= len(stream):
            c0, c1, c2 = stream[pos], stream[pos + 1], stream[pos + 2]
            pos += 3
            for d in (c0 + 256 * (c1 % 16), c1 // 16 + 16 * c2):
                if d < Q and len(coeffs) < K * N:
                    coeffs.append(d)
        if len(coeffs) == K * N:
            break
        length *= 2
    return b"".join(byte_encode(coeffs[N * i:N * (i + 1)], 12) for i in range(K)) + rho
