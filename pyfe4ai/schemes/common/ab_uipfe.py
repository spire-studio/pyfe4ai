"""The building blocks of DMPT25's multi-client attribute-based unbounded IPFE, computed on exponents.

| "Multi-Client Attribute-Based Unbounded Inner Product Functional Encryption, and More"
| By Subhranil Dutta, Aikaterini Mitrokotsa, Tapas Pal and Jenit Tomy (ePrint 2025/423, version 2025-03-05)
| with the slotted IPFE of
| "Compact Adaptively Secure ABE from k-Lin: Beyond NC1 and towards NL"
| By Huijia Lin and Ji Luo, EUROCRYPT 2020 (ePrint 2020/318) -- App. A, Construction 52

Three layers, each a map from vectors of ``Z_q`` to vectors of ``Z_q``. The holder of a master key knows every
exponent, so a key or a ciphertext of the scheme is ``g2`` or ``g1`` raised to the vectors this module computes:

* :class:`SlotIPFE` -- LL20 Construction 52 with ``k = 1``: an outer ALS16/Wee17 IPFE of dimension
  ``N = n_pub + 2 + 2 n_priv`` on ``(G1, G2)`` and an inner one of dimension ``2 n_priv`` on the opposite groups. A
  key for ``v = (v_pub, v_priv)`` is ``(-W v', v')`` with ``v' = (v_pub, Enc_in(v_priv | 0))``; a ciphertext of
  ``u = (u_pub, u_priv)`` is ``(s A, s A W + u')`` with ``u' = (u_pub, KeyGen_in(u_priv | 0))``. Both have
  ``2 + N`` entries and their inner product is ``<u, v>``. The key shows ``v_pub`` in the clear (the public slot);
  everything else is masked (LL20 Thm. 53: function hiding under MDDH_1 in both groups, that is SXDH).
* :func:`es_key_vectors`, :func:`es_ct_vectors` -- the extended slotted unbounded IPFE of DMPT25 Sec. 4.1 with
  ``n1 = 1``: one sIPFE vector per index, ``(pi_i (i, 1), y_i, s_i, r_i | y_i,priv, 0, 0, 0^n2)`` for a key and
  ``(sigma_i (1, -i), x_i, z, alpha | x_priv, 0, 0, 0^n2)`` for a ciphertext, with ``sum_i r_i = 0``,
  ``sum_i s_i = r`` and ``sum_i y_i,priv = y_priv``. The index ``i`` meets ``j`` only for ``i = j``
  (``pi sigma (i - j)``), and the ``r_i`` cancel only over the whole index set of the key.
* :func:`ab_key_vectors`, :func:`ab_ct_vectors` -- the attribute-based slotted UIPFE of Sec. 5.1: one vector of the
  attribute sIPFE per row of the span program, ``(pi j, pi, a_row z | 0^4)``, and one per attribute of a ciphertext,
  ``(sigma, -j sigma, psi | 0^4)``, beside the esUIPFE vectors of ``(y, a0 z, y_priv | 0^3, 0^n2)`` and
  ``(x, psi, x_priv | 0^3, 0^n2)``.

The private slot of the AB-sUIPFE is ``Z_q^(mbar + 1)`` with ``mbar = 1`` (Sec. 6.1, MDDH_1): the multi-client layer
puts ``(alpha, 0)`` in a key and ``(s_k, 0)`` in a ciphertext. The sizes that follow (:data:`ATT_LEN`,
:data:`FE_LEN`): the attribute sIPFE has ``(n_pub, n_priv) = (3, 4)`` and 15 entries, the esUIPFE's sIPFE
``(5, 16)`` and 41 entries.

Every function takes its randomness from ``draw(count)``, a callable returning that many ints of ``[0, q)``, so that
the order of the draws is fixed (the known-answer tests replay it).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

#: The ``k`` of MDDH_k (LL20 and DMPT25): 1, that is SXDH.
K = 1
#: The dimension ``mbar`` of the multi-client mask ``alpha`` and of ``s_k`` (DMPT25 Sec. 6.1; MDDH_mbar).
MBAR = 1
#: The private slot of the AB-sUIPFE -- ``mbar + 1``.
AB_PRIV = MBAR + 1
#: The attribute sIPFE of Sec. 5.1 -- ``S'_pub = Z^3``, ``S'_priv = Z^4``.
ATT_PUB, ATT_PRIV = 3, 4
#: The esUIPFE inside the AB-sUIPFE -- ``n1 = 1`` and ``n2 = 2 (mbar + 1) + 3``.
ES_N1, ES_N2 = 1, 2 * AB_PRIV + 3
#: Its sIPFE (Sec. 4.1) -- ``S'_pub = Z^(n1 + 4)``, ``S'_priv = Z^n2 x Z^2 x Z^n2``.
FE_PUB, FE_PRIV = ES_N1 + 4, 2 * ES_N2 + 2

Draw = Callable[[int], Sequence[int]]


def sipfe_length(n_pub: int, n_priv: int) -> int:
    """Entries of a key or a ciphertext of :class:`SlotIPFE`: ``2 (k + 1) + n_pub + 2 n_priv``."""
    return 2 * (K + 1) + n_pub + 2 * n_priv


#: Group elements per attribute of a ciphertext and per row of a key.
ATT_LEN = sipfe_length(ATT_PUB, ATT_PRIV)
#: Group elements per coordinate of a ciphertext and per index of a key.
FE_LEN = sipfe_length(FE_PUB, FE_PRIV)


def _dot(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(x * y for x, y in zip(a, b))


class SlotIPFE:
    """One instance of LL20 Construction 52 with ``k = 1``, by its master key ``(A, W, A_in, W_in)`` in ``Z_q``.

    ``A``, ``A_in`` are ``1 x 2``; ``W`` is ``2 x N``, ``W_in`` is ``2 x 2 n_priv``. LL20 keeps ``A``, ``A_in`` in the
    groups (the public keys of the two IPFEs) and ``W``, ``W_in`` as the secret ones; whoever holds ``W`` and ``W_in``
    already opens every key and ciphertext of the instance, and the exponents let it compute a key or a ciphertext as
    one power of a generator per entry.
    """

    __slots__ = ("n_pub", "n_priv", "order", "a", "w", "a_in", "w_in")

    def __init__(self, n_pub: int, n_priv: int, order: int, a, w, a_in, w_in) -> None:
        self.n_pub, self.n_priv, self.order = n_pub, n_priv, int(order)
        self.a, self.w, self.a_in, self.w_in = list(a), [list(row) for row in w], list(a_in), [list(r) for r in w_in]

    @property
    def outer(self) -> int:
        """``N``, the dimension of the outer IPFE."""
        return self.n_pub + 2 + 2 * self.n_priv

    @property
    def length(self) -> int:
        """Entries of a key or a ciphertext."""
        return 2 + self.outer

    @classmethod
    def generate(cls, n_pub: int, n_priv: int, order: int, draw: Draw) -> "SlotIPFE":
        """A fresh instance; draws ``2 + 2 N + 2 + 4 n_priv`` values in the order ``A``, ``W`` (row by row), ``A_in``,
        ``W_in``."""
        outer = n_pub + 2 + 2 * n_priv
        a = list(draw(2))
        w = [list(draw(outer)), list(draw(outer))]
        a_in = list(draw(2))
        w_in = [list(draw(2 * n_priv)), list(draw(2 * n_priv))]
        return cls(n_pub, n_priv, order, a, w, a_in, w_in)

    def key(self, v_pub: Sequence[int], v_priv: Sequence[int], s_in: int) -> list[int]:
        """The exponents of the key of ``(v_pub, v_priv)`` with the randomness ``s_in`` of the inner encryption."""
        q = self.order
        x = list(v_priv) + [0] * self.n_priv
        a_in, w_in = self.a_in, self.w_in
        ct_in = [s_in * a_in[0] % q, s_in * a_in[1] % q]
        ct_in += [(s_in * (a_in[0] * w_in[0][t] + a_in[1] * w_in[1][t]) + x[t]) % q for t in range(2 * self.n_priv)]
        vp = [value % q for value in v_pub] + ct_in
        return [-_dot(self.w[0], vp) % q, -_dot(self.w[1], vp) % q] + vp

    def ciphertext(self, u_pub: Sequence[int], u_priv: Sequence[int], s: int) -> list[int]:
        """The exponents of the ciphertext of ``(u_pub, u_priv)`` with the randomness ``s`` of the outer encryption."""
        q = self.order
        x = list(u_priv) + [0] * self.n_priv
        up = [value % q for value in u_pub]
        up += [-_dot(self.w_in[0], x) % q, -_dot(self.w_in[1], x) % q] + [value % q for value in x]
        a, w = self.a, self.w
        out = [s * a[0] % q, s * a[1] % q]
        out += [(s * (a[0] * w[0][t] + a[1] * w[1][t]) + up[t]) % q for t in range(self.outer)]
        return out


def _split(total: int, count: int, order: int, draw: Draw) -> list[int]:
    """*count* values summing to *total* mod *order*: ``count - 1`` drawn, the last fixed."""
    parts = [value % order for value in draw(count - 1)] if count > 1 else []
    parts.append((total - sum(parts)) % order)
    return parts


def _split_vectors(total: Sequence[int], count: int, order: int, draw: Draw) -> list[list[int]]:
    """*count* vectors summing to *total*, coordinate by coordinate (each coordinate split by :func:`_split`)."""
    columns = [_split(value, count, order, draw) for value in total]
    return [[column[i] for column in columns] for i in range(count)]


def es_key_vectors(y: Mapping[int, int], r: Sequence[int], y_priv: Sequence[int], order: int,
                   draw: Draw) -> dict[int, tuple[list[int], list[int]]]:
    """The sIPFE vectors ``(pub, priv)`` of an esUIPFE key (Sec. 4.1, ``n1 = len(r)``, ``n2 = len(y_priv)``) for the
    weights *y* (index ``i >= 1`` to weight), by index. Draws ``r_i``, then the ``s_i``, the ``y_i,priv`` and the
    ``pi_i`` in the order of the sorted indices."""
    indices = sorted(y)
    q, n2 = int(order), len(y_priv)
    r_i = _split(0, len(indices), q, draw)
    s_i = _split_vectors(r, len(indices), q, draw)
    yp_i = _split_vectors(y_priv, len(indices), q, draw)
    pis = list(draw(len(indices)))
    out = {}
    for t, i in enumerate(indices):
        pi = pis[t] % q
        pub = [pi * i % q, pi, y[i] % q, *s_i[t], r_i[t]]
        priv = [*yp_i[t], 0, 0] + [0] * n2
        out[i] = (pub, priv)
    return out


def es_ct_vectors(x: Sequence[int], z: Sequence[int], x_priv: Sequence[int], order: int,
                  draw: Draw) -> list[tuple[list[int], list[int]]]:
    """The sIPFE vectors of an esUIPFE ciphertext of ``x`` (indices ``1..len(x)``), in index order. Draws ``alpha``,
    then the ``sigma_i``."""
    q, n2 = int(order), len(x_priv)
    alpha = draw(1)[0] % q
    sigmas = list(draw(len(x)))
    out = []
    for i, value in enumerate(x, start=1):
        sigma = sigmas[i - 1] % q
        pub = [sigma, -i * sigma % q, value % q, *(v % q for v in z), alpha]
        priv = [*(v % q for v in x_priv), 0, 0] + [0] * n2
        out.append((pub, priv))
    return out


def ab_key_vectors(y: Mapping[int, int], y_priv: Sequence[int], msp, attributes: Sequence[int], order: int,
                   draw: Draw) -> tuple[list[tuple[list[int], list[int]]], dict[int, tuple[list[int], list[int]]]]:
    """The vectors of an AB-sUIPFE key (Sec. 5.1): one attribute-sIPFE vector per row of the span program *msp*
    (*attributes*: the ``j in Z_q`` of the label of each row) and the esUIPFE vectors of ``(y, a0 z, y_priv | 0^3,
    0^n2)``. Draws ``a0``, the ``num_cols - 1`` sharing values, ``z``, the ``pi`` of the rows, then the esUIPFE key."""
    q = int(order)
    a0 = draw(1)[0] % q
    shares = msp.shares(a0, [value % q for value in draw(msp.num_cols - 1)])
    z = draw(1)[0] % q
    pis = list(draw(len(attributes)))
    rows = []
    for j, share, pi in zip(attributes, shares, pis):
        pi %= q
        rows.append(([pi * j % q, pi, share * z % q], [0] * ATT_PRIV))
    n2 = len(y_priv)
    fe = es_key_vectors(y, [a0 * z % q], [*y_priv, 0, 0, 0] + [0] * n2, q, draw)
    return rows, fe


def ab_ct_vectors(x: Sequence[int], x_priv: Sequence[int], attributes: Sequence[int], order: int,
                  draw: Draw) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    """The vectors of an AB-sUIPFE ciphertext (Sec. 5.1): one attribute-sIPFE vector per attribute ``j`` of
    *attributes* and the esUIPFE vectors of ``(x, psi, x_priv | 0^3, 0^n2)``. Draws ``psi``, the ``sigma`` of the
    attributes, then the esUIPFE ciphertext."""
    q = int(order)
    psi = draw(1)[0] % q
    sigmas = list(draw(len(attributes)))
    rows = []
    for j, sigma in zip(attributes, sigmas):
        sigma %= q
        rows.append(([sigma, -j * sigma % q, psi], [0] * ATT_PRIV))
    n2 = len(x_priv)
    fe = es_ct_vectors(x, [psi], [*x_priv, 0, 0, 0] + [0] * n2, q, draw)
    return rows, fe
