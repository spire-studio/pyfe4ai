"""Encrypted inference with the ML adapter (``eta=feature_dim``, vector mode):
:func:`encrypt_features` and :func:`compute_linear` for one feature vector,
:func:`encrypt_features_batch` and :func:`compute_linear_batch` for the rows of
a matrix: one ciphertext per row, the key of the weights derived once for the
batch. The adapter puts one feature vector in each ciphertext, also for
``sife/ring_lwe``, whose ciphertexts could hold up to ``ring_n`` (the scheme
class packs them, and its parameters cover that since 1.0): each container
stands alone (docs/api/ml.rst).

Policy-gated inference, for four schemes: with the ciphertext-policy
``sife/cp_ab_pairing`` and ``sife/cp_ab_pairing_adaptive`` (``pyfe4ai.ml.inference.POLICY_SIFE``)
the features are encrypted under a policy over attribute labels
(``encrypt_features(..., policy=)``) and the key of the weights holds a set of
attributes (``compute_linear(..., attributes=)``); with the key-policy
``sife/kp_ab_pairing`` and ``sife/kp_ab_pairing_adaptive``
(``pyfe4ai.ml.inference.ATTRIBUTE_SIFE``) the features carry the attributes
(``encrypt_features(..., attributes=)``) and the key of the weights the policy
(``compute_linear(..., policy=)``). The score is computed only when the
attributes satisfy the policy, else :class:`~pyfe4ai.core.exceptions.FEKeyError`.
The ciphertexts grow with the policy or the attributes (for the adaptive
schemes also with ``eta`` per row or label): for feature vectors of tens of
entries. No other scheme takes these arguments.

Identity-gated inference, for the two experimental identity-based schemes
``sife/ib_pairing`` and ``sife/ib_pairing_rom``: the features are encrypted for
an identity (``encrypt_features(..., identity=)``, the client's), and the key
of the weights is issued for an identity (``compute_linear(..., identity=)``).
The score is computed only for a key of the ciphertext's identity, else
:class:`~pyfe4ai.core.exceptions.FEKeyError`. Both calls need the argument for
these schemes, and every other scheme refuses it. A ciphertext holds ``2 + 3
(eta + 1)`` elements of G1 (``sife/ib_pairing``) or ``eta + 1`` elements of GT
(``sife/ib_pairing_rom``).

The wrapper is the key authority (it holds the master key): the attributes,
the policy or the identity given to :func:`compute_linear` are what it issues
the key for. The gate controls what a key it issues can open; it is no access
control against whoever holds the wrapper, who must pass the attributes, the
policy or the identity that it verified for the requester.

Multi-authority inference, for the experimental ``sife/ma_ab_pairing``
(``pyfe4ai.ml.inference.MULTI_AUTHORITY_SIFE``), does not run in the wrapper:
the scheme has no master key, and each attribute has an authority of its own
that issues the keys of that attribute. The four functions above, and the
quadratic functions below, raise ``NotImplementedError`` for a wrapper of it. :class:`MultiAuthorityInference`
holds public material only (the global parameters, the authorities' public
keys, the quantization); each party makes its own, and each authority keeps
its secret in its own
:class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority`.

Quadratic inference, for the single-input quadratic schemes ``quadratic/sgp``
and ``quadratic/quad`` (``pyfe4ai.ml.inference.SINGLE_INPUT_QUADRATIC``):
:func:`encrypt_features` and :func:`encrypt_features_batch` encrypt the feature
vector ``x`` as both inputs of the schemes' ``x^T F y``, and
:func:`compute_quadratic` and :func:`compute_quadratic_batch` derive the key of
a matrix ``F`` and decrypt ``x^T F x``. ``x`` and ``F`` are quantized with the
wrapper's scale ``s``, so the decrypted integer is ``s^3`` times the value.
Every quantized entry of ``x`` and ``F`` must be at most the scheme's ``bound``
``B`` in absolute value, the length of ``x`` its ``n`` (``m = n`` for
``quadratic/quad``), and the decryption bound ``n^2 B^3`` at most ``2^48``;
inputs beyond these are refused (:class:`~pyfe4ai.core.exceptions.FEValidationError`)
before any group operation. Above ``n^2 B^3 = 2^36`` (``QUADRATIC_WARN_BOUND``)
the quadratic functions warn (:class:`~pyfe4ai.core.exceptions.FEWarning`): a
decryption then takes up to about 0.3 s, and more as the bound grows (up to about
4 s at ``2^40``). :func:`compute_linear` and
:func:`compute_linear_batch` refuse the quadratic schemes, and the quadratic
functions every other scheme (``NotImplementedError``).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from pyfe4ai.core.exceptions import FESchemeError, FEValidationError, FEWarning, warn_at_caller
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.bls12_381 import MAX_DLOG_BOUND
from pyfe4ai.ml.quantization import QuantizationConfig
from pyfe4ai.ml.serialization import EncryptedFeatures
from pyfe4ai.ml.wrapper import FESchemeWrapper, _require_single_decryptor, _to_numpy

#: SIFE schemes whose ``encrypt`` takes an ``eta x k`` matrix (``k`` vectors
#: in the ring's coefficients): a feature vector is one column of it.
_MATRIX_PLAINTEXT_SIFE = {("sife", "ring_lwe")}
#: SIFE schemes with a ciphertext policy whose inference the adapter serves: the features under ``policy=``, the key
#: for ``attributes=``.
POLICY_SIFE = frozenset({("sife", "cp_ab_pairing"), ("sife", "cp_ab_pairing_adaptive")})
#: SIFE schemes with a key policy whose inference the adapter serves: the features for ``attributes=``, the key for
#: ``policy=``.
ATTRIBUTE_SIFE = frozenset({("sife", "kp_ab_pairing"), ("sife", "kp_ab_pairing_adaptive")})
#: What each call takes, by the kind of scheme: (the argument of ``encrypt_features``, that of ``compute_linear``).
_ARGUMENTS = {POLICY_SIFE: ("policy", "attributes"), ATTRIBUTE_SIFE: ("attributes", "policy")}
#: Identity-based SIFE schemes whose inference the adapter serves: the features for ``identity=``, the key for
#: ``identity=``.
IDENTITY_SIFE = frozenset({("sife", "ib_pairing"), ("sife", "ib_pairing_rom")})
#: Single-input quadratic schemes whose inference the adapter serves: ``encrypt_features`` encrypts ``x`` as both
#: inputs of their ``x^T F y``, ``compute_quadratic`` decrypts ``x^T F x`` for a matrix ``F``. Not in
#: ``pyfe4ai.ml.__all__``, so outside the compatibility promise: later releases may serve more schemes.
SINGLE_INPUT_QUADRATIC = frozenset({("quadratic", "sgp"), ("quadratic", "quad")})
#: Decryption bound ``n^2 B^3`` of a quadratic scheme above which ``compute_quadratic`` warns (``FEWarning``): there a
#: decryption's discrete logarithm takes up to about 0.3 s, and more above (up to about 4 s at ``2^40``; Apple M2
#: Max). Outside the compatibility promise: the threshold may change with the cost of the discrete logarithm.
QUADRATIC_WARN_BOUND = 2 ** 36
#: Multi-authority SIFE schemes whose inference the adapter serves, through :class:`MultiAuthorityInference` and not
#: the wrapper (no master key: each attribute has an authority of its own).
MULTI_AUTHORITY_SIFE = frozenset({("sife", "ma_ab_pairing")})
_WHAT = {("encrypt", "policy"): "the policy the features are encrypted under",
         ("encrypt", "attributes"): "the attributes the features are encrypted for",
         ("compute", "attributes"): "the attributes of the key",
         ("compute", "policy"): "the policy of the key"}


def _refuse_multi_authority(wrapper: FESchemeWrapper, api: str) -> None:
    """Refuse a wrapper of a scheme of :data:`MULTI_AUTHORITY_SIFE` in the function named *api*, before any other
    check: it has no master key, so the wrapper has no key to issue, and :class:`MultiAuthorityInference` serves it.

    Raises:
        NotImplementedError: For such a wrapper; the message names *api* and the scheme only.
    """
    key = (getattr(wrapper, "scheme_type", None), getattr(wrapper, "variant", None))
    if key in MULTI_AUTHORITY_SIFE:
        raise NotImplementedError(
            "{}() does not serve '{}/{}' through a FESchemeWrapper: the scheme has no master key (each attribute's "
            "authority issues the key parts of its attribute); use pyfe4ai.ml.MultiAuthorityInference".format(
                api, *key))


def _access_arguments(wrapper: FESchemeWrapper, stage: str, policy, attributes, api: str | None = None) -> None:
    """Check *policy* and *attributes* for ``encrypt_features`` (*stage* ``"encrypt"``) or ``compute_linear``
    (``"compute"``), or for the function named *api* of that stage: the one argument the scheme takes at that stage
    is required, every other refused.

    Raises:
        ValueError: If the required argument is missing, or an argument is given that the scheme or the stage does
            not take.
    """
    key = (wrapper.scheme_type, wrapper.variant)
    scheme = "{}/{}".format(*key)
    wanted = None
    for kinds, (at_encrypt, at_compute) in _ARGUMENTS.items():
        if key in kinds:
            wanted = at_encrypt if stage == "encrypt" else at_compute
    given = {"policy": policy, "attributes": attributes}
    for name, value in given.items():
        if value is not None and name != wanted:
            served = ", ".join(sorted("/".join(k) for kinds in _ARGUMENTS for k in kinds))
            raise ValueError("{}= is not taken by {}() for '{}' (policy-gated inference: {})".format(
                name, api or ("encrypt_features" if stage == "encrypt" else "compute_linear"), clip(scheme), served))
    if wanted is not None and given[wanted] is None:
        raise ValueError("'{}' needs {}: pass {}=".format(scheme, _WHAT[(stage, wanted)], wanted))


def _identity_argument(wrapper: FESchemeWrapper, stage: str, identity, api: str | None = None) -> None:
    """Check *identity* for ``encrypt_features`` (*stage* ``"encrypt"``) or ``compute_linear`` (``"compute"``), or
    for the function named *api* of that stage: required for the schemes of ``IDENTITY_SIFE``, refused for every
    other.

    Raises:
        ValueError: If it is missing for an identity-based scheme, or given for another.
    """
    key = (wrapper.scheme_type, wrapper.variant)
    scheme = "{}/{}".format(*key)
    if key in IDENTITY_SIFE:
        if identity is None:
            raise ValueError("'{}' needs {}: pass identity=".format(
                scheme, "the identity the features are encrypted for" if stage == "encrypt"
                else "the identity of the key"))
    elif identity is not None:
        raise ValueError("identity= is not taken by {}() for '{}' (identity-gated inference: {})".format(
            api or ("encrypt_features" if stage == "encrypt" else "compute_linear"), clip(scheme),
            ", ".join(sorted("/".join(k) for k in IDENTITY_SIFE))))


def encrypt_features(
    features: np.ndarray | Any,
    wrapper: FESchemeWrapper,
    *,
    nid: str = "nid_default",
    policy: Any = None,
    attributes: Any = None,
    identity: str | None = None,
) -> EncryptedFeatures:
    """Encrypt a feature vector for privacy-preserving inference.

        For the single-input quadratic schemes (``pyfe4ai.ml.inference.SINGLE_INPUT_QUADRATIC``) the vector is
        encrypted as both inputs of the scheme's ``x^T F y``, for :func:`compute_quadratic`.

        Args:
            features: Feature vector (numpy array or ``torch.Tensor``),
                flattened and quantized with the wrapper's precision.
            wrapper: FE scheme wrapper instance.
            nid: Node identifier.
            policy: For the ciphertext-policy schemes (``pyfe4ai.ml.inference.POLICY_SIFE``)
                only, and required there: the policy (a
                :class:`~pyfe4ai.policy.formula.Formula` or its text) that the
                attributes of a key must satisfy.
            attributes: For the key-policy schemes (``pyfe4ai.ml.inference.ATTRIBUTE_SIFE``)
                only, and required there: the attribute labels of the
                features.
            identity: For the identity-based schemes (``pyfe4ai.ml.inference.IDENTITY_SIFE``)
                only, and required there: the identity the features are
                encrypted for (a str).

        Raises:
            ValueError: For an argument missing where it is required, or given
                where it is not taken, or a feature that is not finite or not
                a real number within the range of a float (complex, a string
                that is no number, an object:
                :class:`~pyfe4ai.core.exceptions.FEValidationError`, whose
                message holds no value).
            FEValidationError: For a quadratic scheme, a vector whose length is
                not the scheme's ``n``, a quantized entry beyond its ``bound``,
                or parameters whose decryption bound exceeds ``2^48`` (before
                any group operation).
            NotImplementedError: For a wrapper of ``sife/ma_ab_pairing``,
                whatever the other arguments (use
                :class:`MultiAuthorityInference`).
    """
    _refuse_multi_authority(wrapper, "encrypt_features")
    _access_arguments(wrapper, "encrypt", policy, attributes)
    _identity_argument(wrapper, "encrypt", identity)
    arr = _finite(_real_floats(features, _NOT_REAL.format("encrypt_features", "the features")).ravel(), "features")
    if (wrapper.scheme_type, wrapper.variant) in SINGLE_INPUT_QUADRATIC:
        return _encrypt_quadratic(wrapper, arr.reshape(1, -1), nid, "encrypt_features")[0]
    qcfg = wrapper.qconfig
    quantized = qcfg.quantize_array(arr).tolist()

    encryptor = wrapper._get_encryptor(nid)
    if (wrapper.scheme_type, wrapper.variant) in _MATRIX_PLAINTEXT_SIFE:
        ct = encryptor.encrypt([[v] for v in quantized])  # one column: the feature vector
    else:
        ct = _encrypt_vector(encryptor, quantized, policy, attributes, identity)

    return EncryptedFeatures(
        ciphertext=ct,
        dim=len(quantized),
        precision=qcfg.precision,
        mode=qcfg.mode,
    )


#: The message of :func:`_real_floats` for the features and the weights: the function, then what is refused.
_NOT_REAL = "{}(): {} must be real numbers within the range of a float"


def _finite(arr: np.ndarray, what: str) -> np.ndarray:
    """*arr*, refused with :class:`~pyfe4ai.core.exceptions.FEValidationError` (a ``ValueError``) if an entry is
    NaN or infinite: quantization would turn it into an arbitrary integer."""
    if not np.all(np.isfinite(arr)):
        raise FEValidationError("the {} must be finite numbers".format(what))
    return arr


def _real_floats(values: Any, message: str) -> np.ndarray:
    """*values* (numpy array, ``torch.Tensor``, nested lists) as a float64 array of their shape, converted as numpy
    converts them (``astype(np.float64)``: numeric strings, bools, ``Decimal`` and ``Fraction`` entries are read as
    before), or :class:`~pyfe4ai.core.exceptions.FEValidationError` with *message*, which names no value, raised
    ``from None`` (numpy's message, and so its traceback, may quote an entry, which may be a secret input).

    Refused: complex values (an array of a complex dtype, or an entry of an object array that is complex: a Python or
    numpy complex scalar, a 0-d complex array; ``float()`` of the numpy ones drops the imaginary part with no more
    than a ``ComplexWarning``; checked with ``np.iscomplexobj`` on the array and on each entry of an object array, not
    by turning the warning into an error, which would change the process's warning filters under other threads),
    entries that are no real number
    (strings that are no number, dicts, sets, other objects: numpy's ``ValueError`` or ``TypeError``), integers beyond
    the range of a float (``OverflowError``), and nested lists that are no array (``ValueError``). Whether the values
    are finite is checked by the caller (:func:`_finite`).
    """
    try:
        arr = np.asarray(_to_numpy(values))
        if np.iscomplexobj(arr) or (arr.dtype == object and any(np.iscomplexobj(v) for v in arr.flat)):
            raise TypeError("complex")
        return arr.astype(np.float64)
    except (TypeError, ValueError, OverflowError):
        raise FEValidationError(message) from None


def _encrypt_vector(encryptor, quantized: list, policy, attributes, identity) -> dict:
    """The ciphertext of one quantized vector, under the policy, for the attributes or for the identity where the
    scheme takes them."""
    if policy is not None:
        return encryptor.encrypt(quantized, policy=policy)
    if attributes is not None:
        return encryptor.encrypt(quantized, attributes=attributes)
    if identity is not None:
        return encryptor.encrypt(quantized, identity=identity)
    return encryptor.encrypt(quantized)


def _require_single_input(wrapper: FESchemeWrapper, api: str, quadratic: bool = False) -> None:
    """Refuse every family but SIFE: linear inference scores one party's features; with *quadratic* (encryption,
    which serves both) also the schemes of ``SINGLE_INPUT_QUADRATIC``.

    Raises:
        NotImplementedError: For a MIFE, MCFE or quadratic scheme (with *quadratic*: one not in
            ``SINGLE_INPUT_QUADRATIC``).
    """
    key = (wrapper.scheme_type, wrapper.variant)
    if wrapper.scheme_type == "sife" or (quadratic and key in SINGLE_INPUT_QUADRATIC):
        return
    if quadratic:
        raise NotImplementedError("{}() does not support '{}/{}': inference is for single-input schemes (sife/*, "
                                  "and {} for quadratic inference)".format(api, *key, _quadratic_names()))
    if key in SINGLE_INPUT_QUADRATIC:  # single-input, but quadratic
        raise NotImplementedError("{}() does not support '{}/{}': linear inference is for sife/*; {}() computes "
                                  "x^T F x".format(api, *key, api.replace("linear", "quadratic")))
    raise NotImplementedError("{}() does not support '{}/{}': linear inference is for single-input schemes (sife/*)"
                              .format(api, *key))


def _quadratic_names() -> str:
    return ", ".join(sorted("/".join(key) for key in SINGLE_INPUT_QUADRATIC))


def encrypt_features_batch(
    features: np.ndarray | Any,
    wrapper: FESchemeWrapper,
    *,
    nid: str = "nid_default",
    policy: Any = None,
    attributes: Any = None,
    identity: str | None = None,
) -> list[EncryptedFeatures]:
    """Encrypt the rows of a matrix (one feature vector per row) for inference.

    Each row is encrypted on its own, as :func:`encrypt_features` does, under
    the same policy, for the same attributes or for the same identity; the
    containers come back in the order of the rows, and
    :func:`compute_linear_batch` (:func:`compute_quadratic_batch` for a
    quadratic scheme) takes the list.

    Args:
        features: Matrix of shape ``(rows, eta)`` (numpy array or
            ``torch.Tensor``), quantized with the wrapper's precision.
        wrapper: FE scheme wrapper instance of a SIFE scheme, or of a scheme
            of ``pyfe4ai.ml.inference.SINGLE_INPUT_QUADRATIC``.
        nid: Node identifier.
        policy: As for :func:`encrypt_features`.
        attributes: As for :func:`encrypt_features`.
        identity: As for :func:`encrypt_features`.

    Raises:
        ValueError: For an argument missing where it is required, or given
            where it is not taken, *features* that is not a matrix of at least
            one row and one column, or an entry that is not finite or not a
            real number within the range of a float (``FEValidationError``, as
            for :func:`encrypt_features`).
        FEValidationError: For a quadratic scheme, as :func:`encrypt_features`
            (every row is checked before the first is encrypted).
        NotImplementedError: For a scheme that is not single-input, or a
            wrapper of ``sife/ma_ab_pairing`` whatever the other arguments
            (use :class:`MultiAuthorityInference`).
    """
    _refuse_multi_authority(wrapper, "encrypt_features_batch")
    _require_single_input(wrapper, "encrypt_features_batch", quadratic=True)
    _access_arguments(wrapper, "encrypt", policy, attributes, api="encrypt_features_batch")
    _identity_argument(wrapper, "encrypt", identity, api="encrypt_features_batch")
    arr = _real_floats(features, _NOT_REAL.format("encrypt_features_batch", "the features"))
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("features must be a matrix of at least one row and one column, got shape {}".format(
            arr.shape))
    _finite(arr, "features")
    if (wrapper.scheme_type, wrapper.variant) in SINGLE_INPUT_QUADRATIC:
        return _encrypt_quadratic(wrapper, arr, nid, "encrypt_features_batch")
    qcfg = wrapper.qconfig
    quantized = qcfg.quantize_array(arr)
    encryptor = wrapper._get_encryptor(nid)
    matrix = (wrapper.scheme_type, wrapper.variant) in _MATRIX_PLAINTEXT_SIFE
    out = []
    for row in quantized.tolist():
        ct = (encryptor.encrypt([[v] for v in row]) if matrix
              else _encrypt_vector(encryptor, row, policy, attributes, identity))
        out.append(EncryptedFeatures(ciphertext=ct, dim=arr.shape[1], precision=qcfg.precision, mode=qcfg.mode))
    return out


def compute_linear(
    encrypted: EncryptedFeatures,
    wrapper: FESchemeWrapper,
    weights: np.ndarray | Any,
    *,
    sid: str = "sid_infer",
    attributes: Any = None,
    policy: Any = None,
    identity: str | None = None,
) -> float:
    """Compute ⟨features, weights⟩ on encrypted features.

        Args:
            encrypted: Encrypted data container.
            wrapper: FE scheme wrapper instance.
            weights: Weight vector or dict.
            sid: Session / decryption-key identifier.
            attributes: For the ciphertext-policy schemes (``pyfe4ai.ml.inference.POLICY_SIFE``)
                only, and required there: the attribute labels of the key.
            policy: For the key-policy schemes (``pyfe4ai.ml.inference.ATTRIBUTE_SIFE``) only,
                and required there: the policy of the key.
            identity: For the identity-based schemes (``pyfe4ai.ml.inference.IDENTITY_SIFE``)
                only, and required there: the identity the key is issued for.

        Raises:
            ValueError: For an argument missing where it is required, or given
                where it is not taken, a weight that is not finite or not a
                real number within the range of a float (complex, a string
                that is no number, an object:
                :class:`~pyfe4ai.core.exceptions.FEValidationError`, whose
                message holds no value), or a ciphertext that holds several
                feature vectors (made with the scheme class: the adapter puts
                one in each).
            FEKeyError: If the attributes do not satisfy the policy, or the
                key's identity is not the ciphertext's.
            NotImplementedError: For a wrapper of ``sife/ma_ab_pairing``,
                whatever the other arguments (use
                :class:`MultiAuthorityInference`), or of a quadratic scheme
                (for ``quadratic/sgp`` and ``quadratic/quad``,
                :func:`compute_quadratic` computes ``x^T F x``).
    """
    _refuse_multi_authority(wrapper, "compute_linear")
    if wrapper.scheme_type == "quadratic":
        _require_single_input(wrapper, "compute_linear")
    _require_single_decryptor(wrapper, "compute_linear")
    _access_arguments(wrapper, "compute", policy, attributes)
    _identity_argument(wrapper, "compute", identity)

    w_arr = _finite(_real_floats(weights, _NOT_REAL.format("compute_linear", "the weights")).ravel(), "weights")
    qcfg = wrapper.qconfig
    q_weights = qcfg.quantize_array(w_arr).tolist()

    credentials = {"fusion_weight": q_weights}
    if attributes is not None:
        credentials["attributes"] = attributes
    if policy is not None:
        credentials["policy"] = policy
    if identity is not None:
        credentials["identity"] = identity
    dk = wrapper.get_decryption_keys(sid, **credentials)

    decryptor = wrapper._get_decryptor(sid)
    raw_result = decryptor.decrypt(encrypted.ciphertext, dk, q_weights)
    if isinstance(raw_result, list):  # a matrix ciphertext of one column: its one inner product
        if len(raw_result) > 1:
            raise ValueError("the ciphertext holds {} feature vectors; the adapter puts one in each ciphertext "
                             "(decrypt this one with the scheme class)".format(len(raw_result)))
        raw_result = raw_result[0] if len(raw_result) == 1 else None
    if raw_result is None:
        raise FESchemeError(
            "the inner product does not decrypt (result outside the decryption bound, "
            "or key and ciphertext do not match)"
        )

    # Both x and w were quantized → result scaled by scale_factor^2
    return qcfg.dequantize(raw_result, order=2)


def compute_linear_batch(
    encrypted: EncryptedFeatures | list[EncryptedFeatures],
    wrapper: FESchemeWrapper,
    weights: np.ndarray | Any,
    *,
    sid: str = "sid_infer",
    attributes: Any = None,
    policy: Any = None,
    identity: str | None = None,
) -> np.ndarray:
    """Compute ⟨features, weights⟩ for every container of a batch.

    The functional key of *weights* is derived once and opens every
    container (from :func:`encrypt_features_batch`, or a list of
    :func:`encrypt_features` results); entry ``i`` of the result is the inner
    product of container ``i``.

    Args:
        encrypted: The containers (or one), one feature vector each.
        wrapper: FE scheme wrapper instance of a SIFE scheme.
        weights: Weight vector.
        sid: Session / decryption-key identifier.
        attributes: As for :func:`compute_linear`.
        policy: As for :func:`compute_linear`.
        identity: As for :func:`compute_linear`.

    Returns:
        The inner products, as a float array of one entry per container.

    Raises:
        ValueError: For an argument missing where it is required, or given
            where it is not taken, an empty batch, a weight that is not
            finite or not a real number within the range of a float
            (``FEValidationError``, as for :func:`compute_linear`), or a
            container that holds several feature vectors.
        NotImplementedError: For a scheme that is not single-input, or a
            wrapper of ``sife/ma_ab_pairing`` whatever the other arguments
            (use :class:`MultiAuthorityInference`).
        FEKeyError: If the attributes do not satisfy the policy, or the key's
            identity is not that of a container.
        FESchemeError: If an inner product lies outside the decryption bound.
            A lattice scheme may not tell a container of another setup: it
            can decrypt to a wrong value inside the bound (``sife/ring_lwe``,
            ``sife/fullysec_ring_lwe`` and ``sife/fullysec_lwe`` always do).
            The pairing schemes raise their own errors for a container they
            refuse.
    """
    _refuse_multi_authority(wrapper, "compute_linear_batch")
    _require_single_input(wrapper, "compute_linear_batch")
    _require_single_decryptor(wrapper, "compute_linear_batch")
    _access_arguments(wrapper, "compute", policy, attributes, api="compute_linear_batch")
    _identity_argument(wrapper, "compute", identity, api="compute_linear_batch")
    batch = [encrypted] if isinstance(encrypted, EncryptedFeatures) else list(encrypted)
    if not batch:
        raise ValueError("the batch is empty")

    w_arr = _finite(_real_floats(weights, _NOT_REAL.format("compute_linear_batch", "the weights")).ravel(),
                    "weights")
    qcfg = wrapper.qconfig
    q_weights = qcfg.quantize_array(w_arr).tolist()
    credentials = {"fusion_weight": q_weights}
    if attributes is not None:
        credentials["attributes"] = attributes
    if policy is not None:
        credentials["policy"] = policy
    if identity is not None:
        credentials["identity"] = identity
    dk = wrapper.get_decryption_keys(sid, **credentials)
    decryptor = wrapper._get_decryptor(sid)

    values = []
    for i, enc in enumerate(batch):
        raw = decryptor.decrypt(enc.ciphertext, dk, q_weights)
        if isinstance(raw, list):  # a matrix ciphertext: one column, one inner product
            if len(raw) != 1:
                raise ValueError("container {} holds {} feature vectors; the adapter puts one in each "
                                 "ciphertext".format(i, len(raw)))
            raw = raw[0]
        if raw is None:
            raise FESchemeError(
                "the inner product of container {} does not decrypt (result outside the decryption bound, "
                "or key and ciphertext do not match)".format(i)
            )
        values.append(qcfg.dequantize(int(raw), order=2))
    return np.array(values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Quadratic inference: quadratic/sgp and quadratic/quad
# ---------------------------------------------------------------------------


def _quadratic_limits(wrapper: FESchemeWrapper, api: str) -> tuple[int, int]:
    """``(n, B)`` of a wrapper of ``SINGLE_INPUT_QUADRATIC``: the length of ``x`` and the bound on every entry of ``x``
    and ``F``, from its public parameters.

    Raises:
        FEValidationError: If ``y`` has another length than ``x`` (``quadratic/quad`` with ``m != n``: the adapter
            encrypts ``x`` as both), or the decryption bound ``n^2 B^3`` (``n m B^3``) exceeds ``2^48``, the largest
            discrete logarithm of the schemes: no ciphertext of these parameters would decrypt.
    """
    pp = wrapper.pp
    n, bound = int(pp["n"]), int(pp["bound"])
    m = int(pp.get("m", n))
    scheme = "{}/{}".format(wrapper.scheme_type, wrapper.variant)
    if m != n:
        raise FEValidationError("{}(): '{}' is set up for x of length {} and y of length {}; the adapter encrypts the "
                                "feature vector as both, so it needs m = n".format(api, scheme, n, m))
    if n * m * bound ** 3 > MAX_DLOG_BOUND:
        raise FEValidationError("{}(): the decryption bound of '{}', n^2 B^3 = {} (n = {}, bound B = {}), exceeds "
                                "2^48, the largest discrete logarithm the schemes solve; lower the bound or the "
                                "dimension"
                                .format(api, scheme, n * m * bound ** 3, n, bound))
    return n, bound


def _quantized_within(arr: np.ndarray, wrapper: FESchemeWrapper, bound: int, what: str, api: str) -> np.ndarray:
    """*arr* (finite) quantized with the wrapper's scale, refused unless every quantized entry is at most *bound* in
    absolute value (checked on the floats first, so that no value overflows the integer cast). The message holds the
    bound and the scale, no value.

    Raises:
        FEValidationError: For an entry beyond *bound* after quantization.
    """
    qcfg = wrapper.qconfig
    scale = qcfg.scale_factor
    message = ("{}(): the {} quantized with the scale {}^{} (precision {}, {}) must be at most the scheme's bound {} "
               "in absolute value".format(api, what, 10 if qcfg.mode == "decimal" else 2, qcfg.precision,
                                          qcfg.precision, qcfg.mode, bound))
    if np.any(np.abs(arr) > (bound + 1) / scale):
        raise FEValidationError(message)
    try:
        quantized = qcfg.quantize_array(arr)
    except OverflowError:  # a scale beyond the range of a float (precision of hundreds of digits)
        raise FEValidationError(message) from None
    if np.any(np.abs(quantized) > bound):
        raise FEValidationError(message)
    return quantized


def _encrypt_quadratic(wrapper: FESchemeWrapper, rows: np.ndarray, nid: str, api: str) -> list[EncryptedFeatures]:
    """One container per row of *rows* (finite), each row encrypted as both inputs ``x`` and ``y`` of the scheme;
    every row is checked before the first group operation.

    Raises:
        FEValidationError: As :func:`_quadratic_limits` and :func:`_quantized_within`, or for rows whose length is not
            the scheme's ``n``.
    """
    n, bound = _quadratic_limits(wrapper, api)
    if rows.shape[1] != n:
        raise FEValidationError("{}(): '{}/{}' takes feature vectors of length {} (its n), got {}".format(
            api, wrapper.scheme_type, wrapper.variant, n, rows.shape[1]))
    quantized = _quantized_within(rows, wrapper, bound, "features", api)
    qcfg = wrapper.qconfig
    encryptor = wrapper._get_encryptor(nid)
    out = []
    for row in quantized.tolist():
        ct = encryptor.encrypt({"x": row, "y": row})
        out.append(EncryptedFeatures(ciphertext=ct, dim=n, precision=qcfg.precision, mode=qcfg.mode))
    return out


def _warn_quadratic_cost(wrapper: FESchemeWrapper, n: int, bound: int, api: str) -> None:
    """Warn (:class:`~pyfe4ai.core.exceptions.FEWarning`) when the decryption bound ``n^2 B^3`` exceeds
    :data:`QUADRATIC_WARN_BOUND`: above about ``2^33`` the table of the discrete logarithm is at its largest and each
    decryption searches about ``2 n^2 B^3 / 1.8e6`` steps in GT. It does not refuse the call."""
    dlog_bound = n * n * bound ** 3
    if dlog_bound > QUADRATIC_WARN_BOUND:
        warn_at_caller(
            "{}(): the decryption bound n^2 B^3 of '{}/{}' is {} (n = {}, bound B = {}), above 2^36: a decryption "
            "takes up to about 0.3 s there and more above (its discrete logarithm searches up to about 2 n^2 B^3 / "
            "1.8e6 steps, about 4 s at 2^40); lower the bound, the precision or the dimension".format(
                api, wrapper.scheme_type, wrapper.variant, dlog_bound, n, bound),
            FEWarning)


def _require_quadratic(wrapper: FESchemeWrapper, api: str) -> None:
    """Refuse every scheme but those of ``SINGLE_INPUT_QUADRATIC``.

    Raises:
        NotImplementedError: For any other scheme (``quadratic/miqfe`` among them: multi-input, no labels).
    """
    key = (wrapper.scheme_type, wrapper.variant)
    if key not in SINGLE_INPUT_QUADRATIC:
        raise NotImplementedError("{}() does not support '{}/{}': quadratic inference is for {}; {}() computes "
                                  "inner products for sife/*".format(api, *key, _quadratic_names(),
                                                                     api.replace("quadratic", "linear")))


def _quadratic_values(batch: list, wrapper: FESchemeWrapper, matrix: Any, sid: str, api: str) -> list[float]:
    """``x^T F x`` of each container of *batch*, the key of *matrix* derived once; everything is checked before the
    key is derived.

    Raises:
        NotImplementedError: For a scheme not in ``SINGLE_INPUT_QUADRATIC`` (:func:`_require_quadratic`).
        ValueError: If *matrix* is missing or an entry of *batch* is no :class:`EncryptedFeatures`.
        FEValidationError: For a matrix that is not ``n x n`` or not finite or beyond the bound after quantization, a
            container of another length or quantization, or parameters beyond the decryption bound.
        FESchemeError: For a container that does not decrypt.
    """
    _refuse_multi_authority(wrapper, api)
    _require_quadratic(wrapper, api)
    if matrix is None:
        raise ValueError("{}() needs the matrix F of the quadratic form".format(api))
    n, bound = _quadratic_limits(wrapper, api)
    qcfg = wrapper.qconfig
    single = len(batch) == 1 and api == "compute_quadratic"
    for i, enc in enumerate(batch):
        where = "the container" if single else "container {}".format(i)
        if not isinstance(enc, EncryptedFeatures):
            raise ValueError("{}(): {} is no EncryptedFeatures (EncryptedFeatures.from_dict reads the wire form)"
                             .format(api, where))
        if enc.dim != n:
            raise FEValidationError("{}(): {} holds a vector of length {}, the scheme's n is {}".format(
                api, where, enc.dim, n))
        if (enc.precision, enc.mode) != (qcfg.precision, qcfg.mode):
            raise FEValidationError("{}(): {} was quantized with precision {} ({}), the wrapper's is {} ({}): its "
                                    "value would be scaled wrongly".format(api, where, enc.precision, enc.mode,
                                                                     qcfg.precision, qcfg.mode))
    f_arr = _real_floats(matrix, "{}(): F must be a {} x {} matrix of real numbers within the range of a float"
                         .format(api, n, n))
    if f_arr.shape != (n, n):
        raise FEValidationError("{}(): F must be a {} x {} matrix (the scheme's n), got shape {}".format(
            api, n, n, f_arr.shape))
    _finite(f_arr, "entries of F")
    f_quantized = _quantized_within(f_arr, wrapper, bound, "entries of F", api)
    _warn_quadratic_cost(wrapper, n, bound, api)

    dk = wrapper.get_decryption_keys(sid, function_matrix=f_quantized.tolist())
    decryptor = wrapper._get_decryptor(sid)
    values = []
    for i, enc in enumerate(batch):
        raw = decryptor.decrypt(enc.ciphertext, dk)
        if raw is None:
            raise FESchemeError("{}(): {} does not decrypt (x^T F x outside the decryption bound, or key and "
                                "ciphertext of different setups)".format(
                                    api, "the container" if single else "container {}".format(i)))
        # x enters twice and F once, each quantized with the scale s: the value times s^3
        values.append(qcfg.dequantize(int(raw), order=3))
    return values


def compute_quadratic(
    encrypted: EncryptedFeatures,
    wrapper: FESchemeWrapper,
    matrix: np.ndarray | Any,
    *,
    sid: str = "sid_infer",
) -> float:
    """Compute ``x^T F x`` on encrypted features (``quadratic/sgp``, ``quadratic/quad``).

    The container comes from :func:`encrypt_features` (or
    :func:`encrypt_features_batch`) with a wrapper of a scheme of
    ``pyfe4ai.ml.inference.SINGLE_INPUT_QUADRATIC``; the wrapper, the key
    authority, derives the functional key of *matrix* (``F_ij`` multiplies
    ``x_i x_j``), and the value is decrypted. ``x`` and ``F`` are quantized
    with the wrapper's scale ``s``, so the decrypted integer, ``s^3`` times the
    value, is divided by ``s^3``.

    The key reveals ``x^T F x`` and the decryptor knows ``F`` (the key holds
    it): keys for ``d (d + 1) / 2`` linearly independent symmetric matrices
    reveal ``x x^T``, i.e. ``x`` up to its sign (:ref:`quadratic-inference`).

    Args:
        encrypted: Encrypted feature vector of length ``n`` (the scheme's).
        wrapper: FE scheme wrapper instance of ``quadratic/sgp`` or
            ``quadratic/quad`` (``m = n``).
        matrix: ``n x n`` matrix ``F`` (numpy array, nested list or
            ``torch.Tensor``), quantized with the wrapper's precision.
        sid: Session / decryption-key identifier.

    Returns:
        ``x^T F x`` of the quantized ``x`` and ``F``, as a float.

    Raises:
        ValueError: If *matrix* is missing or *encrypted* is no
            :class:`EncryptedFeatures`.
        FEValidationError: For a matrix that is not ``n x n``, an entry that
            is not finite or beyond the scheme's ``bound`` once quantized, a
            container of another length or quantization than the wrapper's,
            or parameters whose decryption bound ``n^2 bound^3`` exceeds
            ``2^48`` (all before the key is derived).
        NotImplementedError: For a scheme that is not single-input quadratic
            (:func:`compute_linear` computes inner products for ``sife/*``).
        FESchemeError: If the value does not decrypt (a ciphertext of another
            setup).

    Warns:
        FEWarning: If the decryption bound ``n^2 bound^3`` exceeds ``2^36``
            (``pyfe4ai.ml.inference.QUADRATIC_WARN_BOUND``): a decryption then
            takes up to about 0.3 s, and more as the bound grows.
    """
    return _quadratic_values([encrypted], wrapper, matrix, sid, "compute_quadratic")[0]


def compute_quadratic_batch(
    encrypted: EncryptedFeatures | list[EncryptedFeatures],
    wrapper: FESchemeWrapper,
    matrix: np.ndarray | Any,
    *,
    sid: str = "sid_infer",
) -> np.ndarray:
    """Compute ``x^T F x`` for every container of a batch.

    The functional key of *matrix* is derived once and opens every container
    (from :func:`encrypt_features_batch`, or a list of
    :func:`encrypt_features` results); entry ``i`` of the result is the value
    of container ``i``. Every container and the matrix are checked before the
    key is derived.

    Args:
        encrypted: The containers (or one), one feature vector each.
        wrapper: FE scheme wrapper instance of ``quadratic/sgp`` or
            ``quadratic/quad``.
        matrix: ``n x n`` matrix ``F``.
        sid: Session / decryption-key identifier.

    Returns:
        The values, as a float array of one entry per container.

    Raises:
        ValueError: For an empty batch, a missing *matrix*, or an entry that
            is no :class:`EncryptedFeatures`.
        FEValidationError: As :func:`compute_quadratic`.
        NotImplementedError: For a scheme that is not single-input quadratic
            (:func:`compute_linear_batch` for ``sife/*``).
        FESchemeError: If the value of a container does not decrypt.

    Warns:
        FEWarning: As :func:`compute_quadratic`, once per call.
    """
    api = "compute_quadratic_batch"
    _refuse_multi_authority(wrapper, api)
    _require_quadratic(wrapper, api)
    if encrypted is None:
        raise ValueError("{}() needs the containers".format(api))
    if isinstance(encrypted, EncryptedFeatures):
        batch = [encrypted]
    else:
        try:
            batch = list(encrypted)
        except TypeError as exc:
            raise ValueError("{}() takes an EncryptedFeatures or a list of them".format(api)) from exc
    if not batch:
        raise ValueError("{}(): the batch is empty".format(api))
    return np.array(_quadratic_values(batch, wrapper, matrix, sid, api), dtype=np.float64)


class MultiAuthorityInference:
    """Policy-gated linear inference with the multi-authority ``sife/ma_ab_pairing`` (*experimental*): an
    authority per attribute, no master key, and the parties apart.

    The object holds public material only: the global parameters, the public
    keys of the authorities and the quantization, so each party makes its own,
    with the same ``pp``, ``precision`` and ``qmode``:

    * an **authority** keeps the secret of its one attribute in its own
      :class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority`
      (which refuses copy and pickle) and answers a model owner's request with
      :meth:`issue_key_part`;
    * the **data owner** encrypts its features under a policy over the
      authorities' attributes, with their public keys
      (:meth:`encrypt_features`);
    * the **model owner** combines the key parts it holds, all issued for its
      ``gid`` and its weights, and gets ``<features, weights>`` only if their
      attributes satisfy the policy (:meth:`compute_linear`).

    What each party learns, the trust in each authority and the limits of the
    scheme's proof (static security only, from a preprint) are in
    :ref:`ml-multi-authority` and :ref:`ma-ab-security`. In short: the model
    owner learns the inner product of its quantized weights with each
    ciphertext whose policy its attributes satisfy; each authority sees the
    ``gid`` and the weights of every request as they are sent (more precise
    than their quantized form unless the model owner rounds them first; a key
    part carries ``gid`` and the quantized weights in the clear) and can give
    a key part of its attribute to anyone, itself included, so an authority
    whose attribute alone satisfies a policy reads the features under it; the
    data owner learns nothing about the weights; the policy is public, and
    ciphertexts are malleable.

    Key parts are secret: they are the model owner's bearer credentials, and
    any set of key parts of one gid and weights whose attributes satisfy a
    policy opens every ciphertext under it, in any object (this class is not
    bound to a gid). A key part is deterministic, so a replayed request gets
    it again. Send key parts over a confidential, authenticated channel to
    the authenticated requester only; do not log them, nor store them
    anywhere but with the model owner.

    Args:
        pp: The global parameters (``get_public_parameters()`` of the
            scheme's key generator, after ``setup()``): they hold no secret, and
            one configuration always gives the same.
        authority_keys: To encrypt: the public keys
            (:meth:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority.public_key`)
            of the authorities whose attributes a policy may name, each obtained
            authentically (a substituted key makes its authority corrupted).
            The object keeps the fields of the public-key record of each and
            drops any other.
        precision: Quantization precision of the features and the weights.
        qmode: Quantization mode, ``"decimal"`` or ``"binary"``.

    Raises:
        FEKeyError: If *pp* is not global parameters (not a dict).
        FEValidationError: For global parameters that do not check, or a
            public key that is not JSON data, malformed, of other global
            parameters, or the second of one attribute.
        ValueError: For a negative *precision* or an unknown *qmode*.
    """

    def __init__(self, pp: dict, *, authority_keys=(), precision: int = 0, qmode: str = "decimal") -> None:
        from pyfe4ai.core import registry

        from pyfe4ai.core.formats.pairing import MAABAuthorityKey

        qconfig = QuantizationConfig(precision=precision, mode=qmode)
        if not isinstance(authority_keys, (dict, str, bytes)):     # those the scheme refuses, as other non-lists
            try:
                authority_keys = list(authority_keys)              # an iterator is read once, here
            except TypeError:
                pass
        if isinstance(authority_keys, list):
            try:        # what the scheme checks is what the object keeps, whatever the caller's dicts do later
                authority_keys = copy.deepcopy(authority_keys)
            except Exception as exc:        # deepcopy raises what the __reduce_ex__ of any object raises
                raise FEValidationError("the authority public keys must be JSON data: {}".format(
                    clip(str(exc)))) from exc
        crypto = registry.get_scheme("sife/ma_ab_pairing").crypto({"keys": {"pp": pp, "authorities": authority_keys}})
        self._qconfig, self._crypto = qconfig, crypto
        # the scheme read every key as a dict with every field of the record: keep those fields only, so the object
        # holds public material by construction (for a copy or a pickle of it)
        self._authority_keys = [{name: key[name] for name in MAABAuthorityKey.FIELDS} for key in authority_keys]

    def __getstate__(self) -> dict:
        """Pickling and copying: the public material (the scheme's crypto object, which holds group objects, is
        made again from it)."""
        return {"pp": self._crypto.pp, "authority_keys": self._authority_keys,
                "precision": self._qconfig.precision, "qmode": self._qconfig.mode}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["pp"], authority_keys=state["authority_keys"], precision=state["precision"],
                      qmode=state["qmode"])

    def __repr__(self) -> str:
        return "MultiAuthorityInference(eta={}, authorities={}, precision={}, qmode={!r})".format(
            self._crypto.eta, len(self._authority_keys), self._qconfig.precision, self._qconfig.mode)

    def _quantized(self, values, what: str, method: str) -> list:
        """*values* flattened, refused unless real numbers (:func:`_real_floats`, the one conversion of the inference
        functions) and finite, and quantized; *method* names the method in the refusal."""
        arr = _real_floats(values, _NOT_REAL.format("MultiAuthorityInference." + method, "the " + what))
        return self._qconfig.quantize_array(_finite(arr.ravel(), what)).tolist()

    def encrypt_features(self, features: np.ndarray | Any, *, policy: Any = None) -> EncryptedFeatures:
        """The data owner: encrypt a feature vector under *policy*, with public material only.

        Args:
            features: The ``eta`` features (numpy array, ``torch.Tensor`` or
                list), quantized with the object's precision.
            policy: The policy (a :class:`~pyfe4ai.policy.formula.Formula` or
                its text) over the attributes of the authorities in
                ``authority_keys``, each attribute at most once; it travels in
                the clear in the ciphertext.

        Returns:
            The container of :func:`encrypt_features`, with its wire form.

        Raises:
            ValueError: Without *policy*.
            FEValidationError: For a feature that is not finite or not a real
                number within the range of a float (complex, a string that is
                no number, an object; the message names no value) or,
                quantized, beyond ``bound_x``, another number of features than
                ``eta``, a
                policy outside the limits of the parameters or naming an
                attribute twice, or an attribute of the policy without an
                authority public key.
        """
        if policy is None:
            raise ValueError("MultiAuthorityInference.encrypt_features() needs the policy the features are encrypted "
                             "under: pass policy=")
        quantized = self._quantized(features, "features", "encrypt_features")
        ct = self._crypto.encrypt(quantized, policy=policy)
        return EncryptedFeatures(ciphertext=ct, dim=len(quantized), precision=self._qconfig.precision,
                                 mode=self._qconfig.mode)

    def issue_key_part(self, authority, weights: np.ndarray | Any, *, gid: str | None = None) -> dict:
        """An authority: the key part of its attribute for the model owner *gid* and its *weights*.

        Call it in the authority's process, for a requester authenticated as
        the owner of *gid* and entitled to the attribute; the library can check
        neither, and a key part for someone else's gid makes its holder part
        of a collusion. The authority sees *weights* as the model owner sent
        them (floats more precise than their quantized form, unless the model
        owner rounds them to the quantization first), and the key part
        carries the quantized weights in the clear. The authority is the party
        that can refuse weights that would read features out (a unit vector
        reads one): it vets the quantized weights ``part["y"]`` of the key part
        before releasing it, not the floats it was sent, since rounding can
        make other weights of them (at ``precision=0``, ``[0.4, 0.45, 0.6]``
        becomes ``[0, 0, 1]``). The same gid and weights always give the same
        key part: it is the model owner's secret (see the class docstring).

        Args:
            authority: The authority
                (:class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority`),
                made with the object's global parameters.
            weights: The model owner's ``eta`` weights, quantized with the
                object's precision.
            gid: The model owner's global identifier, a str
                (:func:`~pyfe4ai.schemes.sife.ma_ab_pairing.check_gid`).

        Returns:
            The key part: the scheme's key record, a dict of strings (JSON
            data) naming the gid, the attribute and the quantized weights.

        Raises:
            ValueError: Without *gid*, or if *authority* is not an authority of
                ``sife/ma_ab_pairing``.
            FEValidationError: For an authority of other global parameters, a
                weight that is not finite or not a real number (as for
                :meth:`encrypt_features`) or, quantized, beyond ``bound_y``,
                weights that quantize to zero or are not ``eta``, or a gid the
                scheme refuses.
        """
        from pyfe4ai.schemes.sife.ma_ab_pairing import SIFEMAABPairingAuthority

        if gid is None:
            raise ValueError("MultiAuthorityInference.issue_key_part() needs the gid of the model owner the key part "
                             "is issued to: pass gid=")
        if not isinstance(authority, SIFEMAABPairingAuthority):
            raise ValueError("MultiAuthorityInference.issue_key_part() takes an authority of sife/ma_ab_pairing "
                             "(SIFEMAABPairingAuthority), got {}".format(clip(type(authority).__name__)))
        if authority.public_key()["pp_binding"] != self._crypto.pp["pp_binding"]:
            raise FEValidationError("the authority was made with other global parameters than this object")
        return authority.issue(gid, self._quantized(weights, "weights", "issue_key_part"))

    def compute_linear(self, encrypted: EncryptedFeatures, weights: np.ndarray | Any, *,
                       key_parts: Any = None) -> float:
        """The model owner: ``<features, weights>`` from the key parts it holds.

        Args:
            encrypted: The data owner's container (:meth:`encrypt_features`, or
                its wire form read back with
                :meth:`EncryptedFeatures.from_dict <pyfe4ai.ml.EncryptedFeatures.from_dict>`),
                quantized as this object quantizes.
            weights: The weights the key parts were issued for.
            key_parts: The model owner's key parts (:meth:`issue_key_part`), a
                list or a tuple, all of one gid and these weights, at most one
                per attribute (parts of attributes that the policy does not
                name are not used); or the key that the scheme's
                :func:`~pyfe4ai.schemes.sife.ma_ab_pairing.collect_keys` makes
                of them (a dict).

        Returns:
            The inner product, scaled back from the quantization.

        Raises:
            ValueError: Without *key_parts*, for *key_parts* that are not a
                list, a tuple or a dict, if *encrypted* is not an
                :class:`~pyfe4ai.ml.EncryptedFeatures`, or if the discrete log
                is not found (a ciphertext or key part changed, whatever its
                fields say).
            FEValidationError: For features quantized otherwise than this
                object quantizes or whose number is not ``eta``, a weight that
                is not finite or not a real number (as for
                :meth:`encrypt_features`), key parts issued for other weights or under
                other global parameters, or a malformed ciphertext or key
                part.
            FEKeyError: If the attributes of the key parts do not satisfy the
                policy (the part of an authority is missing), or the parts are
                of different gids or weights, or two of one attribute.
        """
        if key_parts is None:
            raise ValueError("MultiAuthorityInference.compute_linear() needs the key parts the model owner holds: pass "
                             "key_parts=")
        if not isinstance(key_parts, (list, tuple, dict)):
            raise ValueError("MultiAuthorityInference.compute_linear() takes the key parts as a list or a tuple, or "
                             "their collect_keys key (a dict), got {}".format(clip(type(key_parts).__name__)))
        if not isinstance(encrypted, EncryptedFeatures):
            raise ValueError("MultiAuthorityInference.compute_linear() takes an EncryptedFeatures, got {}".format(
                clip(type(encrypted).__name__)))
        if (encrypted.precision, encrypted.mode) != (self._qconfig.precision, self._qconfig.mode):
            raise FEValidationError("the features were quantized with precision {} ({}), this object quantizes with "
                                    "{} ({}): the parties must agree on precision and qmode".format(
                                        clip(repr(encrypted.precision)), clip(repr(encrypted.mode)),
                                        self._qconfig.precision, repr(self._qconfig.mode)))
        if encrypted.dim != self._crypto.eta:
            raise FEValidationError("the container holds {} features, the global parameters eta = {}".format(
                clip(repr(encrypted.dim)), self._crypto.eta))
        u = self._quantized(weights, "weights", "compute_linear")
        raw = self._crypto.decrypt(encrypted.ciphertext, key_parts, fusion_weight=u)
        return self._qconfig.dequantize(raw, order=2)
