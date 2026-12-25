"""
Threshold key issuance for ``sife/kp_ab_pairing_adaptive`` (experimental).

``s`` key servers hold Shamir shares (degree ``tau``) of the secret vectors of the master key of
:mod:`pyfe4ai.schemes.sife.kp_ab_pairing_adaptive`; any ``2 tau + 1`` of them issue a functional key together,
without messages between servers, and no party holds the master key after setup. The public parameters,
ciphertexts, functional keys and decryption are those of the scheme, unchanged: the combined key is a
:class:`~pyfe4ai.core.formats.pairing.KPABAdaptiveFunctionalKey` that
:meth:`~pyfe4ai.schemes.sife.kp_ab_pairing_adaptive.SIFEKPABPairingAdaptive.decrypt` takes.

Why not ``t`` of ``s`` as for ``sife/cp_ab_pairing``: a key row of NPP22 is
``pi_j (j f1* + f2*) + a_j z f3*``, the product of a random ``pi_j`` and secret basis vectors. Whoever holds the
exponents of ``f1*, f2*, f3*`` can move any key row to another attribute, and whoever knows the ratio of the
``pi`` of two rows of one key can forge rows; so neither may be known to any server. The servers therefore hold
both in shares -- the basis vectors as Shamir shares, the randomness of each key as pseudorandom secret sharing
(PRSS, Cramer-Damgard-Ishai) of the request digest -- and multiply them locally: a product of two shares of degree
``tau`` has degree ``2 tau``, which ``2 tau + 1`` servers interpolate.

Roles:

* :class:`SIFEKPABPairingAdaptiveDealer` runs the scheme's setup, shares ``f1*``, ``f2*``, ``z f3*``,
  ``W_k = s_k h1* + u_k h2*`` and ``z h3*`` among the servers, draws the PRSS keys (one per ``tau``-set of servers,
  held by the servers outside the set) and the pairwise mask keys, and hands each server its share once
  (:meth:`~SIFEKPABPairingAdaptiveDealer.server_share`); after the last one it holds none of them.
* :class:`SIFEKPABPairingAdaptiveKeyServer` answers a request (:meth:`~SIFEKPABPairingAdaptiveKeyServer.issue`)
  with a masked partial key, after its checks and the approval rule of its operator.
* :class:`SIFEKPABPairingAdaptiveKeyCombiner` -- the requester itself -- builds requests and multiplies the
  ``2 tau + 1`` partial keys, checking the result against the public parameters before it returns a key.

Protocol. For a request with digest ``d`` (it covers the sorted quorum ``Q``) and the span program ``M`` of its
policy, server ``i`` takes its PRSS shares of ``pi_r`` (one per row ``r``), ``a0`` and ``v`` named by ``d``, the
row and the kind, computes ``a = M (a0, v)`` and, per row and coordinate,
``lambda_i (pi_r (x_r B1 + B2) + a_r Z3) + mask`` and ``lambda_i (sum_k y_k W_k + a0 ZH3) + mask`` on its shares
``B1, B2, Z3, W_k, ZH3``, with ``x_r`` the attribute of the row's copy and ``lambda_i`` the Lagrange coefficient
at 0 over ``Q``; the masks of a pair cancel in the product. The product of the ``2 tau + 1`` answers is the
scheme's key with uniform randomness (the PRSS secrets).

Security (the argument is in the project's design notes; it was reviewed and checked again by reviewers inside the
project, and is neither published nor externally reviewed): with at most ``tau`` servers corrupted statically,
which may deviate arbitrarily, and any number of users, also corrupted statically (chosen before setup), the view of
the adversary is simulated from the scheme's
key oracle alone, one query per request that every honest server of its quorum accepted; so the adaptive IND
security of the scheme (NPP22 Thm. 7, SXDH) is inherited, not improved. A key is issued only if at least
``tau + 1`` honest servers approved it. This holds under these conditions, which the library does not provide:

* **Mutually authenticated, confidential channels** (mTLS or equivalent) between the requester and each server. A
  partial key depends on the request only, so whoever can replay a user's request, or read the ``2 tau + 1``
  partial keys of one, gets that user's key. :meth:`~SIFEKPABPairingAdaptiveKeyServer.issue` takes the identity
  the transport authenticated (``authenticated_requester``) and refuses a request whose ``sid`` is another one.
* **Partial keys are secret.** The ``2 tau + 1`` partial keys of one request are that user's key: send them over
  the confidential channel to the authenticated requester only, and do not log or store them.
* **The approval rule sees the whole request** (the policy, the weights ``y`` and the quorum). A rule that looks
  at the policy only lets an approved user take ``eta`` keys of unit vectors and recover every plaintext the policy
  opens.
* **A trusted dealer** that deletes everything it holds after the delivery (Python cannot wipe memory; run the
  dealer in a process that ends).
* At most ``tau`` corrupted servers, chosen before setup; ``tau + 1`` of them hold enough to issue, and relabel,
  every key. No share refresh (a new sharing needs new PRSS and mask keys, which
  :meth:`SIFEKPABPairingAdaptiveDealer.setup` draws).
* **Availability is not tolerated as secrecy is:** every one of the ``2 tau + 1`` servers of a request must answer
  correctly, and a failed check does not tell which one did not. To issue keys while ``tau`` servers are down or
  cheating, run ``s >= 3 tau + 1`` servers and retry with another quorum (a new request).
* **One object per server and per dealer, for their lifetime**, in the process that made it, as in
  :mod:`pyfe4ai.schemes.sife.cp_ab_pairing_keyissue`: a key server keeps its records (digest -> content,
  ``(sid, id)``, the approval history) in memory only; a restarted server starts with none, and a stateful rule
  sees an empty history. A server refuses to issue in a forked child, and servers and dealers refuse
  ``copy.copy``, ``copy.deepcopy`` and pickle.
* **Exceptions reach the secrets.** Every exception of a key server's or the dealer's methods references through
  its traceback the object, with its shares (the dealer: every undelivered share) and its PRSS and mask keys; one in
  the middle of :meth:`SIFEKPABPairingAdaptiveDealer.setup` has the master key in local variables. Do not keep
  these exceptions, and do not run error reporters that capture local variables in the processes of the dealer and
  the key servers. An exception of :meth:`SIFEKPABPairingAdaptiveKeyCombiner.combine` references the partial keys.

A corrupted server can make an issuance fail, or shift the randomness of the user's key by randomness of keys the
adversary holds; it cannot hand the user a key that decrypts an honest ciphertext wrongly:
:meth:`~SIFEKPABPairingAdaptiveKeyCombiner.combine` checks the product with pairings, and any key that passes
decrypts every ciphertext whose attributes satisfy its policy correctly.

Records: :mod:`pyfe4ai.core.formats.keyissue`. Request digests are SHAKE-256 to 64 bytes, never truncated; the
PRFs are SHAKE-256 keyed with 32 bytes, read to 64 bytes and reduced mod ``p``. Each server holds
``C(s - 1, tau)`` PRSS keys and evaluates each for every coin of a request, so ``s`` is limited to
:data:`MAX_KEY_SERVERS`.
"""

from __future__ import annotations

import copy
import hmac
import itertools
import os
import secrets
import threading

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core import forksafe
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.keyissue import KPABKeyRequest
from pyfe4ai.core.formats.keyissue import KPABKeyServerShare
from pyfe4ai.core.formats.keyissue import KPABKeyServers
from pyfe4ai.core.formats.keyissue import KPABPartialKey
from pyfe4ai.core.formats.pairing import KPABAdaptiveFunctionalKey
from pyfe4ai.core.versions import KP_AB_KEYISSUE_PROTOCOL
from pyfe4ai.core.versions import KP_AB_KEYREQUEST_VERSION
from pyfe4ai.core.versions import KP_AB_KEYSERVER_SHARE_VERSION
from pyfe4ai.core.versions import KP_AB_KEYSERVERS_VERSION
from pyfe4ai.core.versions import KP_AB_PARTIAL_KEY_VERSION
from pyfe4ai.policy import POLICY_COMPILER, canonical_encoding, from_canonical, policy_digest, read_once_rows
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, multi_pair, multiexp, pow_many
from pyfe4ai.primitives.pairing.pairing_utils import serialize_matrix_g
from pyfe4ai.schemes.common.ac_codec import check_length, decimal, read_elements, read_record, require_fields
from pyfe4ai.schemes.common.ac_codec import copy_parameters, scalar, serialize_vec
from pyfe4ai.schemes.common.kp_ab import check_policy_labels, check_policy_length, compile_policy, read_policy
# the stateless helpers of the issuance of sife/cp_ab_pairing: one definition of the hashing, the canonical
# encoding, the read-only views given to approval rules and the checks of identities
from pyfe4ai.schemes.sife.cp_ab_pairing_keyissue import _canonical, _check_server_ids, _check_sid, _freeze
from pyfe4ai.schemes.sife.cp_ab_pairing_keyissue import _hash, _hex, _prf
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import SIFEKPABPairingAdaptive
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import SIFEKPABPairingAdaptiveKeyGenerator
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import copy_to_zq
from pyfe4ai.schemes.threshold.sharing import lagrange_coefficient_at_zero
from pyfe4ai.schemes.threshold.sharing import share_points
from pyfe4ai.schemes.threshold.sharing import share_secret

#: Domain separation tags (length-prefixed in every hash input).
DST_REQUEST = b"PYFE4AI-V07-KPAB-KEYREQ"
DST_KEYSERVERS = b"PYFE4AI-V07-KPAB-KEYSERVERS"
DST_COIN = b"PYFE4AI-V07-KPAB-KEYISSUE-COIN"
DST_MASK = b"PYFE4AI-V07-KPAB-KEYISSUE-MASK"
#: Bytes of a request digest (SHAKE-256), of a PRF output and of a PRF key.
DIGEST_BYTES = 64
PRF_BYTES = 64
KEY_BYTES = 32
#: The most key servers of one sharing; each server holds ``C(s - 1, tau)`` PRSS keys and evaluates every one of
#: them for every coin of a request (at ``s = 10``, ``tau = 4``: 126 keys).
MAX_KEY_SERVERS = 10
#: The name of the sharing in the key-server record.
SHARING = "shamir+prss"
_ID_BYTES = 16
#: Coin kinds in the PRSS name ``(kind, index)``: a coin of a row is named by the row, never by its label (two
#: copies of one label sharing ``pi`` would let the requester forge rows).
_PI, _A0, _V = 1, 2, 3
#: Component kinds in the mask index ``(kind, row, coordinate)``.
_ROW, _IPFE = 1, 2


def _coin_index(kind: int, index: int) -> bytes:
    """The fixed-length PRSS name of a coin of a request: injective over its coins."""
    return bytes([kind]) + index.to_bytes(4, "big")


def _mask_index(kind: int, row: int, coordinate: int) -> bytes:
    """The fixed-length mask index of a component: injective over the components of a request (by row, not label)."""
    return bytes([kind]) + row.to_bytes(4, "big") + coordinate.to_bytes(4, "big")


def _set_name(points) -> str:
    """The name of a ``tau``-set of share points in a share record: the sorted points, comma-separated."""
    return ",".join(str(x) for x in sorted(points))


def _prss_sets(points: list, tau: int) -> list:
    """Every ``tau``-set of the share points *points*, sorted."""
    return [tuple(c) for c in itertools.combinations(sorted(points), tau)]


def _prss_coefficient(a_set, x: int, order: int) -> int:
    """``f_A(x) = prod_{a in A} (a - x) / a`` mod *order*: degree ``|A|``, 1 at 0, 0 on *A*."""
    num = den = 1
    for a in a_set:
        num = num * (a - x) % order
        den = den * a % order
    return num * pow(den, -1, order) % order


def keyservers_digest(record: dict) -> str:
    """Hex SHAKE-256 (64 bytes) of a :class:`~pyfe4ai.core.formats.keyissue.KPABKeyServers` record."""
    return _hash(DST_KEYSERVERS, _canonical(record), DIGEST_BYTES).hex()


def _request_payload(r) -> list:
    return [r.version, r.id, r.sid, r.y, r.policy, r.policy_digest, r.servers, r.pp_binding, r.keyservers]


def request_digest(request: dict) -> str:
    """Hex SHAKE-256 (64 bytes) of a request: every field but ``digest``, canonically encoded (the quorum
    included)."""
    return _hash(DST_REQUEST, _canonical(_request_payload(KPABKeyRequest(request))), DIGEST_BYTES).hex()


def _left_kernel(rows: list, order: int) -> list:
    """A basis of ``{w : sum_r w_r rows[r] = 0}`` mod *order* (*rows*: the rows of a matrix, possibly of length 0)."""
    n = len(rows)
    width = len(rows[0]) if rows else 0
    # A^T w = 0 with A the matrix of *rows*: reduce A^T (width x n) and read off its null space
    a = [[rows[r][c] % order for r in range(n)] for c in range(width)]
    pivots, top = [], 0
    for col in range(n):
        piv = next((i for i in range(top, width) if a[i][col]), None)
        if piv is None:
            continue
        a[top], a[piv] = a[piv], a[top]
        inv = pow(a[top][col], -1, order)
        a[top] = [v * inv % order for v in a[top]]
        for i in range(width):
            if i != top and a[i][col]:
                g = a[i][col]
                a[i] = [(v - g * w) % order for v, w in zip(a[i], a[top])]
        pivots.append(col)
        top += 1
    basis = []
    for free in (c for c in range(n) if c not in pivots):
        w = [0] * n
        w[free] = 1
        for i, col in enumerate(pivots):
            w[col] = (-a[i][free]) % order
        basis.append(w)
    return basis


class _Policy:
    """A request's policy as the servers and the combiner use it: compiled by each from the canonical text."""

    __slots__ = ("formula", "msp", "rows", "attributes", "_order", "_kernel")

    def __init__(self, formula, msp, rows: tuple, order: int) -> None:
        self.formula, self.msp, self.rows, self._order = formula, msp, rows, order
        self.attributes = [copy_to_zq(label, copy_, order) for label, copy_ in rows]
        self._kernel = None

    @property
    def kernel(self) -> list:
        """(V_KP) condition 2: a basis of the left kernel of the columns 2..n of ``M``, each ``w`` paired with
        ``w . M_col1`` (computed when the combiner first needs it; the servers do not)."""
        if self._kernel is None:
            order, matrix = self._order, self.msp.matrix
            self._kernel = [(w, sum(wr * row[0] for wr, row in zip(w, matrix)) % order)
                            for w in _left_kernel([row[1:] for row in matrix], order)]
        return self._kernel


class _Parameters:
    """What the roles read from the public parameters and the key-server record, checked."""

    def __init__(self, pp: dict, key_servers: dict) -> None:
        self.crypto = SIFEKPABPairingAdaptive({"keys": {"pp": pp}})  # the scheme's checks of pp
        c = self.crypto
        self.pp = c.pp
        self.group, self.order = c.group, int(c.order)
        self.eta, self.bound_y, self.max_rows, self.max_copies = c.eta, c.bound_y, c.max_rows, c.max_copies
        self.max_policy_length, self.f_dim, self.h_dim = c.max_policy_length, c.f_dim, c.h_dim
        ks = read_record(KPABKeyServers, key_servers, "key-server record")
        require_fields(ks, "key-server record")
        if ks.version != KP_AB_KEYSERVERS_VERSION or ks.protocol != KP_AB_KEYISSUE_PROTOCOL:
            raise FEValidationError("unknown key-server record version or protocol")
        if ks.pp_binding != self.pp["pp_binding"]:
            raise FEValidationError("the key-server record is for other public parameters")
        self.servers = _check_server_ids(ks.servers, "servers")
        if type(ks.points) is not list or not all(type(x) is int for x in ks.points) or \
                ks.points != [share_points(self.servers)[s] for s in self.servers]:
            raise FEValidationError("the share points are not 1..s in the order of the servers")
        if type(ks.tau) is not int or ks.tau < 1:
            raise FEValidationError("tau must be an int of at least 1")
        if type(ks.quorum) is not int or ks.quorum != 2 * ks.tau + 1:
            raise FEValidationError("the quorum must be 2 tau + 1")
        if not ks.quorum <= len(self.servers) <= MAX_KEY_SERVERS:
            raise FEValidationError("the number of servers must be from 2 tau + 1 to {}".format(MAX_KEY_SERVERS))
        if ks.sharing != SHARING:
            raise FEValidationError("unknown sharing {!r}".format(ks.sharing))
        _hex(ks.sharing_id, 16, "sharing_id")
        self.key_servers = copy.deepcopy(key_servers)
        self.tau, self.quorum = ks.tau, ks.quorum
        self.points = dict(zip(self.servers, ks.points))
        self.digest = keyservers_digest(self.key_servers)
        self.sharing_id = ks.sharing_id
        group = self.group
        self.g2 = read_elements(group, [self.pp["g2"]], G2, "g2")[0]
        self._g1 = {}

    def elements(self, field: str, row: int | None = None) -> list:
        """The G1 vector *field* (or its row *row*) of the public parameters, decoded once."""
        if (field, row) not in self._g1:
            values = self.pp[field] if row is None else self.pp[field][row]
            self._g1[(field, row)] = read_elements(self.group, values, G1, field)
        return self._g1[(field, row)]

    def checked_request(self, request) -> tuple:
        """``(record, y, policy, digest bytes)`` of a request in its one canonical form, or ``FEValidationError``."""
        if type(request) is not dict or set(request) != set(KPABKeyRequest.FIELDS):
            # a field the digest does not bind must not reach the rule
            raise FEValidationError("a key request is a dict with exactly the fields {}".format(
                ", ".join(KPABKeyRequest.FIELDS)))
        r = KPABKeyRequest(request)
        if r.version != KP_AB_KEYREQUEST_VERSION:
            raise FEValidationError("unknown key request version")
        _hex(r.id, _ID_BYTES, "request id")
        _check_sid(r.sid)
        check_length(r.y, self.eta, "y")
        y = [decimal(v, "y") for v in r.y]
        if any(abs(v) > self.bound_y for v in y):
            raise FEValidationError("y has an entry above the limit bound_y = {}".format(self.bound_y))
        if type(r.policy) is not str:
            raise FEValidationError("the policy of a request must be its canonical text")
        check_policy_length(r.policy, self.max_policy_length)
        formula = from_canonical(r.policy)
        if type(r.policy_digest) is not str or policy_digest(formula) != r.policy_digest:
            raise FEValidationError("the policy_digest of the request is not the digest of its policy")
        msp = compile_policy(formula, self.order, self.max_rows)
        check_policy_labels(msp.row_labels)
        rows = read_once_rows(msp, self.max_copies)  # one copy per row, as the key generator does
        servers = _check_server_ids(r.servers, "the servers of the request")
        if servers != sorted(servers) or len(servers) != self.quorum or not set(servers) <= set(self.servers):
            raise FEValidationError(
                "the servers of a request are 2 tau + 1 = {} distinct ids of the key-server record, sorted".format(
                    self.quorum))
        if r.pp_binding != self.pp["pp_binding"] or r.keyservers != self.digest:
            raise FEValidationError("the request is for other public parameters or another sharing")
        digest = _hex(r.digest, DIGEST_BYTES, "request digest")
        if not hmac.compare_digest(request_digest(request), r.digest):
            raise FEValidationError("the request does not match its digest")
        return r, y, _Policy(formula, msp, rows, self.order), digest


class SIFEKPABPairingAdaptiveDealer:
    """The trusted dealer: setup of ``sife/kp_ab_pairing_adaptive`` and the sharing of its master key.

    Args:
        config: The configuration of
            :class:`~pyfe4ai.schemes.sife.kp_ab_pairing_adaptive.SIFEKPABPairingAdaptiveKeyGenerator`.
        key_servers: The server ids (distinct non-empty ``str``); server ``i`` of the list gets the share point
            ``i + 1``. From ``2 tau + 1`` to :data:`MAX_KEY_SERVERS` of them.
        tau: The corrupted servers tolerated (``tau >= 1``); every request goes to ``2 tau + 1`` servers.

    A dealer refuses ``copy.copy``, ``copy.deepcopy`` and pickle (``TypeError``); keep one dealer object, in one
    process (a forked child's copy holds the same undelivered shares, so delivering from parent and child would hand a
    share out twice). Its exceptions reference it and its undelivered shares, and one in the middle of :meth:`setup`
    has the master key in local variables: see "Exceptions reach the secrets" in the module docstring.
    """

    def __init__(self, config: dict, key_servers: list, tau: int) -> None:
        self.servers = list(_check_server_ids(key_servers, "key_servers"))
        if type(tau) is not int or tau < 1:
            raise FEConfigError("tau must be an int of at least 1 (threshold issuance needs a quorum of 2 tau + 1)")
        if not 2 * tau + 1 <= len(self.servers) <= MAX_KEY_SERVERS:
            raise FEConfigError("tau = {} needs from {} to {} key servers, got {}".format(
                tau, 2 * tau + 1, MAX_KEY_SERVERS, len(self.servers)))
        self.tau = tau
        self._kg = SIFEKPABPairingAdaptiveKeyGenerator(config)
        self._record = None
        self._pending = {}

    def setup(self) -> None:
        """Run the scheme's setup, share the secret vectors, draw fresh PRSS and mask keys; the master key is
        dropped."""
        kg = self._kg
        kg.setup()
        order = gp.mpz(int(kg.order))
        points = share_points(self.servers)
        msk = kg.msk
        kg.msk = None  # the key generator refuses keys from now on
        z = int(msk["z"])
        f_star = [[int(v) for v in row] for row in msk["f_star"]]
        h_star = [[int(v) for v in row] for row in msk["h_star"]]
        p = int(order)
        secrets_ = {
            "b1": f_star[0],
            "b2": f_star[1],
            "z3": [z * v % p for v in f_star[2]],
            "w": [[(int(s_k) * a + int(u_k) * b) % p for a, b in zip(h_star[0], h_star[1])]
                  for s_k, u_k in zip(msk["s"], msk["u"])],
            "zh3": [z * v % p for v in h_star[2]],
        }
        del msk, z, f_star, h_star
        xs = list(points.values())

        def share(vector):
            values = [share_secret(gp.mpz(v), self.tau + 1, xs, order) for v in vector]
            return {s: [gp.digits(item[points[s]]) for item in values] for s in self.servers}

        shared = {name: share(vec) for name, vec in secrets_.items() if name != "w"}
        shared_w = [share(vec) for vec in secrets_["w"]]
        del secrets_
        self._record = KPABKeyServers.new(
            version=KP_AB_KEYSERVERS_VERSION,
            protocol=KP_AB_KEYISSUE_PROTOCOL,
            pp_binding=kg.pp["pp_binding"],
            servers=list(self.servers),
            points=[points[s] for s in self.servers],
            tau=self.tau,
            quorum=2 * self.tau + 1,
            sharing=SHARING,
            sharing_id=secrets.token_hex(16),
        ).to_dict()
        digest = keyservers_digest(self._record)
        prss = {a_set: secrets.token_hex(KEY_BYTES) for a_set in _prss_sets(xs, self.tau)}
        pair_keys = {}
        for i, a in enumerate(self.servers):
            for b in self.servers[i + 1:]:
                pair_keys[(a, b)] = pair_keys[(b, a)] = secrets.token_hex(KEY_BYTES)
        self._pending = {
            s: KPABKeyServerShare.new(
                version=KP_AB_KEYSERVER_SHARE_VERSION,
                server=s,
                keyservers=digest,
                sharing_id=self._record["sharing_id"],
                b1=shared["b1"][s],
                b2=shared["b2"][s],
                z3=shared["z3"][s],
                w=[sw[s] for sw in shared_w],
                zh3=shared["zh3"][s],
                prss_keys={_set_name(a_set): key for a_set, key in prss.items() if points[s] not in a_set},
                mask_keys={o: pair_keys[(s, o)] for o in self.servers if o != s},
            ).to_dict()
            for s in self.servers
        }
        del shared, shared_w, prss, pair_keys

    def get_public_parameters(self) -> dict:
        """The public parameters of the scheme (unchanged by the sharing)."""
        if self._record is None:
            raise FEKeyError("run setup() first")
        return self._kg.get_public_parameters()

    def key_servers(self) -> dict:
        """The public :class:`~pyfe4ai.core.formats.keyissue.KPABKeyServers` record."""
        if self._record is None:
            raise FEKeyError("run setup() first")
        return copy.deepcopy(self._record)

    def server_share(self, server: str) -> dict:
        """Server *server*'s secret share, once; the dealer drops it.

        Deliver it to that server only, over a confidential channel: ``tau + 1`` shares issue every key.

        Raises:
            FEKeyError: Before setup, or if that share was delivered already.
        """
        if self._record is None:
            raise FEKeyError("run setup() first")
        share = self._pending.pop(server, None)
        if share is None:
            raise FEKeyError("no share for server {!r}: unknown, or delivered already".format(server))
        return share

    def get_decryption_keys(self, *args, **kwargs):
        """Refused: the master key is shared among the key servers."""
        raise FEKeyError("the master key is shared among key servers: request keys from them")

    def __copy__(self):
        raise TypeError("a dealer cannot be copied: keep one dealer object")

    def __deepcopy__(self, memo):
        raise TypeError("a dealer cannot be copied: keep one dealer object")

    def __reduce__(self):
        raise TypeError("a dealer cannot be pickled: keep one dealer object")


class SIFEKPABPairingAdaptiveKeyServer:
    """A key server.

    Args:
        pp: The public parameters.
        key_servers: The public key-server record.
        share: This server's secret share (:meth:`SIFEKPABPairingAdaptiveDealer.server_share`).
        approve: The operator's rule, ``approve(request, requester, history) -> bool``, as for
            :class:`~pyfe4ai.schemes.sife.cp_ab_pairing_keyissue.SIFECPABPairingKeyServer`: *request* is the whole
            request (``sid``, ``y``, ``policy``, ``servers``, ...) as a read-only view, *requester* the identity the
            channel authenticated, *history* the tuple of ``(requester, request)`` this server accepted before,
            oldest first. Only the return value ``True`` approves; any other value, or an exception of the rule,
            refuses (``FEKeyError``) and leaves no record. It must decide on ``y`` and on the policy. It runs under
            the server's lock. A repeat of an accepted request (same digest, same content) is answered again without
            a new approval.

    Raises:
        FEValidationError: For a share or a record that does not fit the public parameters or each other.
        FEConfigError: Without an approval rule.
    """

    def __init__(self, pp: dict, key_servers: dict, share: dict, approve) -> None:
        if not callable(approve):
            raise FEConfigError("a key server needs an approval rule approve(request, requester, history)")
        self._p = p = _Parameters(pp, key_servers)
        order = p.order
        sh = read_record(KPABKeyServerShare, share, "key-server share")
        require_fields(sh, "key-server share")
        if sh.version != KP_AB_KEYSERVER_SHARE_VERSION:
            raise FEValidationError("unknown key-server share version")
        if sh.server not in p.servers:
            raise FEValidationError("the share is for a server outside the key-server record")
        if sh.keyservers != p.digest or sh.sharing_id != p.sharing_id:
            raise FEValidationError("the share belongs to another sharing")

        def vector(values, length: int, name: str) -> list:
            check_length(values, length, name)
            return [gp.mpz(scalar(v, name, order)) for v in values]

        self._b1 = vector(sh.b1, p.f_dim, "b1")
        self._b2 = vector(sh.b2, p.f_dim, "b2")
        self._z3 = vector(sh.z3, p.f_dim, "z3")
        check_length(sh.w, p.eta, "w")
        self._w = [vector(row, p.h_dim, "w") for row in sh.w]
        self._zh3 = vector(sh.zh3, p.h_dim, "zh3")
        mine = p.points[sh.server]
        expected = {_set_name(a_set): a_set for a_set in _prss_sets(list(p.points.values()), p.tau)
                    if mine not in a_set}
        if type(sh.prss_keys) is not dict or sorted(sh.prss_keys) != sorted(expected):
            raise FEValidationError("prss_keys must hold one key for every tau-set of servers without this one")
        # (key, f_A(x_i)) per PRSS key: a coin share is sum F(k_A, name) f_A(x_i)
        self._prss = [(_hex(sh.prss_keys[name], KEY_BYTES, "prss_keys"), _prss_coefficient(a_set, mine, order))
                      for name, a_set in sorted(expected.items())]
        others = [s for s in p.servers if s != sh.server]
        if type(sh.mask_keys) is not dict or sorted(sh.mask_keys) != sorted(others):
            raise FEValidationError("mask_keys must hold one key for every other server")
        self._mask_keys = {s: _hex(k, KEY_BYTES, "mask_keys") for s, k in sh.mask_keys.items()}
        self.server = sh.server
        self._approve = approve
        self._lock = threading.Lock()
        self._pid = os.getpid()  # issue() refuses other processes (a forked child's copy)
        forksafe.track(self)  # a forked child: a new lock, and the copy marked foreign (_after_fork_in_child)
        self._contents = {}   # digest -> canonical content, of accepted requests
        self._ids = {}        # (sid, request id) -> digest: one sid reusing its id for other content is refused
        self._history = []    # (requester, frozen request) accepted, oldest first

    def _after_fork_in_child(self) -> None:
        """In a forked child: a new lock, and the copy marked foreign (``_pid = None``): it refuses to issue (its
        records would diverge from the parent's)."""
        self._lock = threading.Lock()
        self._pid = None

    def __copy__(self):
        raise TypeError("a key server cannot be copied: the copy would keep its records apart")

    def __deepcopy__(self, memo):
        raise TypeError("a key server cannot be copied: the copy would keep its records apart")

    def __reduce__(self):
        raise TypeError("a key server cannot be pickled: the copy would keep its records apart")

    def issue(self, request: dict, authenticated_requester: str) -> dict:
        """This server's masked partial key for *request* (:class:`~pyfe4ai.core.formats.keyissue.KPABPartialKey`).

        Args:
            request: The request (:meth:`SIFEKPABPairingAdaptiveKeyCombiner.new_request`).
            authenticated_requester: The identity that the transport authenticated for this request (e.g. the peer
                of a mutually authenticated TLS channel), never a value taken from the request; it must be the
                request's ``sid``.

        The returned partial key is secret (see the module docstring).

        Raises:
            FEValidationError: For a malformed request, one for other parameters or another sharing, a policy
                outside the limits of the key generator, or a request whose servers are not ``2 tau + 1``
                distinct ids of the record including this one.
            FEKeyError: If *authenticated_requester* is not the request's ``sid``, the approval rule refuses (or
                raises), the digest was used for other content, or this ``sid`` used the request's id for other
                content.
            FESchemeError: In another process than the one that made the server (a forked child's copy).
        """
        if self._pid is None or os.getpid() != self._pid:
            raise FESchemeError(
                "a key server issues in the process that made it only: a copy in a forked child would keep "
                "its own records of digests, ids and history, apart from the parent's"
            )
        p = self._p
        snapshot = copy_parameters(request, "key request")  # what is checked, approved, recorded and answered
        r, y, policy, digest = p.checked_request(snapshot)
        requester = authenticated_requester
        try:
            same = type(requester) is str and hmac.compare_digest(requester.encode("utf-8"), r.sid.encode("utf-8"))
        except UnicodeEncodeError:
            same = False
        if not same:
            raise FEKeyError("the request's sid is not the authenticated requester")
        if self.server not in r.servers:
            raise FEValidationError("this server is not among the servers of the request")
        content = _canonical(_request_payload(r))
        with self._lock:
            seen = self._contents.get(r.digest)
            if seen is not None and seen != content:
                raise FEKeyError("the digest of this request was used for other content")
            if seen is None:  # a repeat of an accepted request is answered again, without a new approval
                # ids are kept per sid: only the requester itself can block its own id
                if self._ids.get((r.sid, r.id), r.digest) != r.digest:
                    raise FEKeyError("this sid used the id of this request for other content")
                frozen = _freeze(snapshot)  # built once: the rule's view now, the history entry once accepted
                try:
                    verdict = self._approve(frozen, requester, tuple(self._history))
                except Exception as exc:  # fail closed: a rule that raises refuses, and nothing is recorded
                    raise FEKeyError("the approval rule of server {!r} raised {}: the request is refused".format(
                        self.server, type(exc).__name__)) from exc
                if verdict is not True:  # fail closed: a reason string, None or any other value refuses
                    raise FEKeyError("the approval rule of server {!r} refuses this request".format(self.server))
                self._contents[r.digest] = content
                self._ids[(r.sid, r.id)] = r.digest
                self._history.append((requester, frozen))
        return self._partial(r, y, policy, digest)

    def _coin(self, digest: bytes, kind: int, index: int) -> int:
        """This server's PRSS share of a coin of the request: ``sum_A F(k_A, d, name) f_A(x_i)``."""
        name, order = _coin_index(kind, index), self._p.order
        return sum(_prf(key, DST_COIN, digest, name, order) * coef for key, coef in self._prss) % order

    def _partial(self, r, y: list, policy: _Policy, digest: bytes) -> dict:
        p, order, group = self._p, self._p.order, self._p.group
        mine = p.points[self.server]
        xs = [p.points[s] for s in r.servers]
        lam = int(lagrange_coefficient_at_zero(mine, xs, order))
        signed = [(1 if mine < p.points[s] else -1, self._mask_keys[s]) for s in r.servers if s != self.server]

        def mask(kind: int, row: int, coordinate: int) -> int:
            index = _mask_index(kind, row, coordinate)
            return sum(sign * _prf(key, DST_MASK, digest, index, order) for sign, key in signed) % order

        msp = policy.msp
        pis = [self._coin(digest, _PI, row) for row in range(msp.num_rows)]
        a0 = self._coin(digest, _A0, 0)
        v = [self._coin(digest, _V, col) for col in range(1, msp.num_cols)]
        shares = msp.shares(a0, v)
        k_rows = []
        for row, (pi, x, a) in enumerate(zip(pis, policy.attributes, shares)):
            exps = [(lam * (pi * (x * b1 + b2) + a * z3) + mask(_ROW, row, m)) % order
                    for m, (b1, b2, z3) in enumerate(zip(self._b1, self._b2, self._z3))]
            k_rows.append(pow_many(p.g2, exps, group))
        weights = [value % order for value in y]
        exps = []
        for m in range(p.h_dim):
            value = sum(wk * row[m] for wk, row in zip(weights, self._w)) + a0 * self._zh3[m]
            exps.append((lam * value + mask(_IPFE, 0, m)) % order)
        k_ipfe = pow_many(p.g2, exps, group)
        return KPABPartialKey.new(
            version=KP_AB_PARTIAL_KEY_VERSION,
            server=self.server,
            request=r.digest,
            k_rows=serialize_matrix_g(group, k_rows),
            k_ipfe=serialize_vec(group, k_ipfe),
        ).to_dict()


class SIFEKPABPairingAdaptiveKeyCombiner:
    """The requester: builds requests and combines partial keys.

    Args:
        pp: The public parameters.
        key_servers: The public key-server record.
    """

    def __init__(self, pp: dict, key_servers: dict) -> None:
        self._p = _Parameters(pp, key_servers)

    def new_request(self, sid: str, fusion_weight: list, policy, servers: list) -> dict:
        """A request (:class:`~pyfe4ai.core.formats.keyissue.KPABKeyRequest`) with a fresh random id.

        Args:
            sid: The requester's identity, the one its channels to the servers authenticate.
            fusion_weight: ``y``, ``eta`` ints with ``|y_i| <= bound_y``.
            policy: The key's policy: a :class:`~pyfe4ai.policy.formula.Formula` or its text.
            servers: ``2 tau + 1`` distinct server ids of the key-server record.
        """
        p = self._p
        _check_sid(sid)
        y = int_vector(fusion_weight, "fusion weight", length=p.eta, bound=p.bound_y)
        formula = read_policy(policy)
        msp = compile_policy(formula, p.order, p.max_rows)  # counts the leaves before the formula is encoded
        check_policy_labels(msp.row_labels)
        read_once_rows(msp, p.max_copies)
        encoding = canonical_encoding(formula)
        check_policy_length(encoding, p.max_policy_length)
        request = KPABKeyRequest.new(
            version=KP_AB_KEYREQUEST_VERSION,
            id=secrets.token_hex(_ID_BYTES),
            sid=sid,
            y=[str(v) for v in y],
            policy=encoding,
            policy_digest=policy_digest(formula),
            servers=sorted(_check_server_ids(list(servers), "servers")),
            pp_binding=p.pp["pp_binding"],
            keyservers=p.digest,
            digest="0" * (2 * DIGEST_BYTES),
        ).to_dict()
        request["digest"] = request_digest(request)
        p.checked_request(request)
        return request

    def combine(self, request: dict, partials: list) -> dict:
        """The functional key: the product of the partial keys, checked.

        Raises:
            FEKeyError: Without exactly one partial key from every server of the request, all for this request, or
                if the product fails the check against the public parameters (some server cheated or erred: retry
                with another request, to other servers).
            FEValidationError: For a malformed request or partial key.
        """
        p, group = self._p, self._p.group
        r, y, policy, _ = p.checked_request(request)
        if type(partials) not in (list, tuple):
            raise FEValidationError("partials must be a list of partial keys")
        rows = policy.msp.num_rows
        by_server = {}
        for item in partials:
            pk = read_record(KPABPartialKey, item, "partial key")
            require_fields(pk, "partial key")
            if pk.version != KP_AB_PARTIAL_KEY_VERSION:
                raise FEValidationError("unknown partial key version")
            if pk.request != r.digest:
                raise FEKeyError("a partial key answers another request")
            if pk.server not in r.servers or pk.server in by_server:
                raise FEKeyError("partial keys must come from the servers of the request, one each")
            check_length(pk.k_rows, rows, "k_rows")
            for row in pk.k_rows:
                check_length(row, p.f_dim, "k_rows")
            check_length(pk.k_ipfe, p.h_dim, "k_ipfe")
            by_server[pk.server] = pk
        if sorted(by_server) != r.servers:
            raise FEKeyError("need one partial key from each of the {} servers of the request".format(len(r.servers)))

        def product(items: list, name: str) -> list:
            decoded = [read_elements(group, values, G2, name) for values in items]
            return [multiexp([column[m] for column in decoded], [1] * len(decoded), group)
                    for m in range(len(decoded[0]))]

        k_rows = [product([pk.k_rows[row] for pk in by_server.values()], "k_rows") for row in range(rows)]
        k_ipfe = product([pk.k_ipfe for pk in by_server.values()], "k_ipfe")
        self._verify(y, policy, k_rows, k_ipfe)
        return KPABAdaptiveFunctionalKey.new(
            policy=r.policy,
            policy_digest=r.policy_digest,
            policy_compiler=POLICY_COMPILER,
            y=[str(v) for v in y],
            k_rows=serialize_matrix_g(group, k_rows),
            k_ipfe=serialize_vec(group, k_ipfe),
            pp_binding=p.pp["pp_binding"],
        ).to_dict()

    def _verify(self, y: list, policy: _Policy, k_rows: list, k_ipfe: list) -> None:
        """The check (V_KP), each equation exactly (no batching):

        1. ``e(f1, k_r) = e(f2, k_r)^(x_r)`` for every row ``r`` (the row is on its attribute);
        2. ``prod_r e(f3, k_r)^(w_r) = e(h3, k_ipfe)^(w . M_col1)`` for every ``w`` of a basis of the left kernel of
           the columns 2..n of ``M`` (the shares of the rows are those of ``a0 z``);
        3. ``e(h1 + mu h2, k_ipfe) = e(prod_k T_k^(y_k), g2)``.
        """
        p, group, order = self._p, self._p.group, self._p.order
        f1, f2, f3 = (p.elements("f", i) for i in range(3))
        e_f3 = []
        for row, (x, k) in enumerate(zip(policy.attributes, k_rows)):
            if multi_pair(f1, k) != multi_pair(f2, k) ** x:
                raise FEKeyError("the combined key fails its check (row {}): a server cheated or erred".format(row))
            e_f3.append(multi_pair(f3, k))
        gamma = multi_pair(p.elements("h3"), k_ipfe)
        for w, w_col1 in policy.kernel:
            lhs = gamma ** 0
            for wr, value in zip(w, e_f3):
                if wr:
                    lhs = lhs * value ** wr
            if lhs != gamma ** w_col1:
                raise FEKeyError("the combined key fails its check (shares): a server cheated or erred")
        folded = multiexp(p.elements("t"), [value % order for value in y], group)
        if multi_pair(p.elements("h_mask"), k_ipfe) != multi_pair([folded], [p.g2]):
            raise FEKeyError("the combined key fails its check (k_ipfe): a server cheated or erred")
