"""ML framework adapter layer for PyFE4AI.

Provides high-level APIs that hide FE complexity from ML engineers: federated
aggregation, encrypted linear inference (also vertical and multi-authority),
encrypted quadratic inference, and encrypted inference of small models with
circuit FE.

**FL aggregation** (``eta=1``, ndarray helpers):
    Encrypt per-element gradients from *n* clients, aggregate with weights.

    >>> import numpy as np
    >>> from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient
    >>> grad0, grad1 = np.array([0.25, -1.5, 3.0]), np.array([1.0, 0.5, -2.25])
    >>> keygen_cfg = {"eta": 1, "n": 2, "lst_nid": ["c0", "c1"], "bound_x": 1000, "bound_y": 10}
    >>> wrapper = FESchemeWrapper("mcfe", "lwe", keygen_cfg, precision=2)
    >>> enc0 = encrypt_gradient(grad0, wrapper, nid="c0", label="round-1")
    >>> enc1 = encrypt_gradient(grad1, wrapper, nid="c1", label="round-1")
    >>> result = aggregate_gradients(
    ...     {"c0": enc0, "c1": enc1}, wrapper, {"c0": 1, "c1": 2}, label="round-1")
    >>> bool(np.allclose(result, grad0 + 2 * grad1))
    True

    Extra entries of the crypto objects' config go to ``crypto_options``,
    e.g. ``FESchemeWrapper("mcfe", "ring_lwe", keygen_cfg,
    crypto_options={"ct_format": "binary"})``.

**Encrypted inference** (``eta=feature_dim``, vector mode):
    Encrypt a feature vector, compute ``⟨x, w⟩`` without revealing *x*.

    >>> import numpy as np
    >>> from pyfe4ai.ml import FESchemeWrapper, compute_linear, encrypt_features
    >>> feature_vec, model_weights = np.array([3, -1, 2]), np.array([1, 4, -2])
    >>> wrapper = FESchemeWrapper("sife", "lwe", {"eta": 3, "bound_x": 10, "bound_y": 10})
    >>> enc = encrypt_features(feature_vec, wrapper)
    >>> score = compute_linear(enc, wrapper, model_weights)
    >>> float(score)
    -5.0

    The policy-gated (``policy=``, ``attributes=``) and identity-gated
    (``identity=``) forms of these two calls, for experimental schemes, are
    described with :func:`encrypt_features` and :func:`compute_linear`.
    The multi-authority ``sife/ma_ab_pairing`` (experimental), which has no
    master key, runs through :class:`MultiAuthorityInference` instead (these
    calls raise ``NotImplementedError`` for a wrapper of it): each party
    makes its own from public material, and each attribute's authority
    issues its key part.

**Vertical inference** (MCFE, ``eta`` = the features of a party):
    Several parties hold disjoint slices of the features of the same
    samples; each encrypts its slice of every sample under that sample's
    label, and the decryptor gets the score ``sum_i <x_i, w_i>`` of each
    sample (see :ref:`vertical-inference`).

    >>> import numpy as np
    >>> from pyfe4ai.ml import FESchemeWrapper, compute_linear_vertical, encrypt_features_vertical
    >>> bank, clinic = np.array([[1.5, -2.0], [0.5, 1.0]]), np.array([[3.0], [-1.0]])
    >>> keygen_cfg = {"eta": 2, "n": 2, "lst_nid": ["bank", "clinic"], "bound_x": 100, "bound_y": 100}
    >>> wrapper = FESchemeWrapper("mcfe", "lwe", keygen_cfg, precision=1)
    >>> samples = ["s-1", "s-2"]
    >>> enc = {"bank": encrypt_features_vertical(bank, wrapper, nid="bank", labels=samples),
    ...        "clinic": encrypt_features_vertical(clinic, wrapper, nid="clinic", labels=samples)}
    >>> weights = {"bank": np.array([0.5, 1.0]), "clinic": np.array([2.0])}
    >>> scores = compute_linear_vertical(enc, wrapper, weights)
    >>> bool(np.allclose(scores, bank @ weights["bank"] + clinic @ weights["clinic"]))
    True

**Quadratic inference** (``quadratic/sgp``, ``quadratic/quad``):
    Encrypt a feature vector, compute ``x^T F x`` for a matrix ``F``.

    >>> import numpy as np
    >>> from pyfe4ai.ml import FESchemeWrapper, compute_quadratic, encrypt_features
    >>> feature_vec, second_order = np.array([1.5, -2.0]), np.array([[1.0, 0.5], [0.0, 2.0]])
    >>> wrapper = FESchemeWrapper("quadratic", "quad", {"n": 2, "bound": 100}, precision=1)
    >>> enc = encrypt_features(feature_vec, wrapper)
    >>> float(compute_quadratic(enc, wrapper, second_order))
    8.75

    ``x`` and ``F`` are quantized with the wrapper's scale and must stay
    within the scheme's ``bound`` (see :func:`compute_quadratic`).

PyTorch is optional — functions accept both :class:`numpy.ndarray` and
``torch.Tensor`` inputs.

**Threshold MCFE** (``mcfe/ring_lwe_threshold``): the wrapper also runs the
``s`` decryption servers. :func:`prepare_aggregation` (or
:func:`aggregate_gradients` without ``prepared``) gives each enrolled server
its label key share of the round and, once per weights, its weight key share
(the scheme's split key shares, its default); :func:`aggregate_gradients`
then has the servers decrypt partially and combines their answers. The two
steps are also separate functions -- :func:`partial_decrypt_gradients` per
server, :func:`combine_partial_decryptions` at the combiner -- whose
:class:`ThresholdPartial` serialises like :class:`EncryptedGradient`
(binary ciphertexts and partial decryptions, the scheme's default format, as
base64).

**Other multi-party MCFE in one process** (capability ``ml_servers``): the
wrapper runs the servers of ``mcfe/ddh_threshold``, ``mcfe/lwe_threshold``
and ``mcfe/fh_multi_ipe_pairing_threshold`` inside
:func:`aggregate_gradients` (``servers=`` as above; their partial
decryptions stay in the process), and derives the functional key of
``mcfe/ddh_decentralized``, ``mcfe/lwe_decentralized``,
``mcfe/ring_lwe_decentralized``, ``mcfe/paillier_decentralized`` and
``mcfe/fh_multi_ipe_pairing_decentralized`` as their clients (every enrolled
client's key share, combined by the decryptor), in :func:`aggregate_gradients`
and :func:`prepare_aggregation`. One process then holds every party's secrets
(the master key, every client's keys and masks, every server's key share), so
this shows the protocol's results and costs, not its threshold or
decentralization guarantee: for experiments. The capability is experimental
(also for the reviewed schemes among them; :mod:`pyfe4ai.core.stability`).

**Policy-gated aggregation** (``mcfe/kp_ab_pairing``):
    The clients encrypt for a set of attributes, the key is for a policy, and
    the sum is released only if the set satisfies the policy. The scheme is
    *known-insecure* (see :doc:`/security`), so this is for experiments, and it
    warns. It is
    for small vectors and statistics (up to about 10^3 elements), not for the
    gradients of a large model: every element is a ciphertext of its own that
    costs the aggregator several pairings per client (see :doc:`/choosing`).

    >>> import numpy as np
    >>> from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient
    >>> grad0, grad1 = np.array([0.5, -1.2]), np.array([1.0, 0.3])
    >>> keygen_cfg = {"n": 2, "lst_nid": ["c0", "c1"], "bound_x": 1000, "bound_y": 10}
    >>> wrapper = FESchemeWrapper("mcfe", "kp_ab_pairing", keygen_cfg, precision=1)
    >>> attributes = {"purpose:research", "region:EU"}
    >>> enc0 = encrypt_gradient(grad0, wrapper, nid="c0", label="round-1", attributes=attributes)
    >>> enc1 = encrypt_gradient(grad1, wrapper, nid="c1", label="round-1", attributes=attributes)
    >>> result = aggregate_gradients(
    ...     {"c0": enc0, "c1": enc1}, wrapper, {"c0": 1, "c1": 2}, label="round-1",
    ...     policy="and(purpose:research, region:EU)")
    >>> bool(np.allclose(result, grad0 + 2 * grad1))
    True

    ``aggregate_gradients`` refuses, before a key is issued and before any
    pairing, ciphertexts that the scheme's own checks refuse (``ValueError``,
    naming the layer and the element, the client and the layer for the shape
    of an array, or the clients and the counts for other numbers of layers:
    malformed records, records of other parameters or that claim another
    label, arrays of different shapes or with other numbers of layers, clients
    that did not all encrypt for one set of attributes), a set of attributes
    that does not satisfy the policy
    (:class:`~pyfe4ai.core.exceptions.FEKeyError`), a missing client and
    ``allow_partial=True`` (``ValueError``: the shares of the clients' keys add
    up to 1, so every enrolled client must take part).
    The ``label`` and the attributes of a ciphertext are claims of its client
    that these checks cannot verify: ciphertexts that disagree on them are
    refused, but whoever holds the ciphertexts of a whole round (an
    aggregator, a store, a relay) can write another label into all of them,
    with no key and no client taking part, and they are aggregated, silently,
    under that label: what decrypts is the value of the round in which the
    ciphertexts were made. This is a matter of integrity, not of
    confidentiality. The encryption key of a client can check the claims of
    its own ciphertext, and the master key those of all of them (the check
    also recovers the plaintext); an aggregator that holds neither cannot, so
    a deployment that needs this checked has each client sign or MAC the label
    and the record
    (:meth:`~pyfe4ai.schemes.mcfe.kp_ab_pairing.MCFEKPABPairing.check_ndarray_ct`
    says exactly what is checked). It warns
    (:class:`~pyfe4ai.core.exceptions.FEWarning`) of a job of more than 1000
    elements, with the time it takes, and of a discrete-logarithm bound
    ``n * bound_x * bound_y`` above ``2**26``. ``prepare_aggregation`` sees no
    ciphertexts: it takes the policy, refuses ``allow_partial=True`` and
    weights that leave a client out, and the attributes are judged against
    the policy when the round is aggregated. Other schemes take neither
    ``attributes`` nor ``policy``.

**Single trust domain.** A :class:`FESchemeWrapper` runs the key generator
itself, so it holds the master secret key and plays every party (clients,
key authority, decryptor). It is meant for experiments and for code that
already trusts one process with everything; a deployment keeps the master
key away from the aggregator. The wrapper applies a default policy that a
key holder would otherwise have to enforce: :func:`aggregate_gradients`
needs a ciphertext and a non-zero weight for every enrolled client (pass
``allow_partial=True`` to relax this), each client encrypts at most once per
label, and each label is aggregated with one weight vector only. These
checks stop some ways of isolating one client, not all of them: a
single aggregate with very unequal weights (e.g. ``(W, 1)`` with ``W`` above
twice the largest gradient entry) separates two clients' gradients, as with
any inner-product FE; choosing the weights is the key holder's
responsibility, and :meth:`FESchemeWrapper.get_decryption_keys` issues keys
for any weights.

"One weight vector per label" constrains the adapter's own calls, not the
keys that were issued. For ``mcfe/kp_ab_pairing``, as for every MCFE scheme
whose functional keys are not bound to a label, a key issued or prepared for
any round opens every other round (its key generation takes no tag). Two
rounds with two weight vectors that differ in one client's weight therefore
isolate that client's gradient: the adapter refuses to aggregate the first
round with the second round's weights, but the key of a
:class:`PreparedAggregation` for the second round, handed to the decryptor,
opens the first round too, and the two values differ by that client's
gradient times the change in its weight. For ``mcfe/fh_multi_ipe_pairing``
and ``mcfe/fh_multi_ipe_pairing_decentralized`` the decryption does not
depend on the label, so the ciphertexts of one round would aggregate under a
fresh label with other weights: the wrapper keeps, by a digest of each
client's encrypted gradient, the label of the first call that issued a key
for it, and :func:`aggregate_gradients` refuses another (``ValueError``); a
call refused before its key is issued records nothing. The record grows by
one entry per client and aggregated round. That is a guard against accidents
within one wrapper and its copies, not a trust boundary: the wrapper holds
every secret, and a gradient changed in any byte, cut or rearranged, or
aggregated through another wrapper, is a new one to it.


**Encrypted inference of small models with circuit FE**
(``bcfe/gc_ristretto255``, experimental): the key is the model. A
:class:`CircuitModel` (a logistic regression, a linear classifier, or a
network with one hidden ReLU layer and a decision or an argmax) is a public
circuit; the model owner gets the key of its weights from an authority
(:func:`issue_model_key`, :func:`request_model_key`), the data owner encrypts
its features to the signed slot list with the authority's key pinned
(:func:`encrypt_model_input`), and the model owner decrypts the predicted
class and nothing else about the features (:func:`predict`). The parties are
separate, not the single trust domain below; the limits (sizes of about a
megabyte per slot for a logistic regression, keys before data, honest
encryptor, no function privacy) and why this is not for federated
aggregation are in :mod:`pyfe4ai.ml.circuit_inference`.

The functions and classes are defined in the submodules ``wrapper``,
``serialization``, ``gradients``, ``threshold``, ``inference``, ``vertical``
and ``circuit_inference``, and imported from here; :mod:`pyfe4ai.ml.quantization` holds the float /
integer conversion.
"""

from pyfe4ai.ml.circuit_inference import (
    CircuitModel,
    EncryptedModelInput,
    ModelInputEncryptor,
    encrypt_model_input,
    issue_model_key,
    predict,
    request_model_key,
)
from pyfe4ai.ml.gradients import aggregate_gradients, encrypt_gradient, precompute_gradient, prepare_aggregation
from pyfe4ai.ml.inference import (
    MultiAuthorityInference,
    compute_linear,
    compute_linear_batch,
    compute_quadratic,
    compute_quadratic_batch,
    encrypt_features,
    encrypt_features_batch,
)
from pyfe4ai.ml.serialization import EncryptedFeatureSlice, EncryptedFeatures, EncryptedGradient
from pyfe4ai.ml.threshold import ThresholdPartial, combine_partial_decryptions, partial_decrypt_gradients
from pyfe4ai.ml.vertical import compute_linear_vertical, encrypt_features_vertical
from pyfe4ai.ml.wrapper import FESchemeWrapper, PreparedAggregation, ndarray_to_tensor, tensor_to_ndarray

__all__ = [
    "FESchemeWrapper",
    "PreparedAggregation",
    "EncryptedGradient",
    "EncryptedFeatures",
    "ThresholdPartial",
    "precompute_gradient",
    "encrypt_gradient",
    "prepare_aggregation",
    "aggregate_gradients",
    "partial_decrypt_gradients",
    "combine_partial_decryptions",
    "encrypt_features",
    "compute_linear",
    "encrypt_features_batch",
    "compute_linear_batch",
    "compute_quadratic",
    "compute_quadratic_batch",
    "MultiAuthorityInference",
    "EncryptedFeatureSlice",
    "encrypt_features_vertical",
    "compute_linear_vertical",
    "tensor_to_ndarray",
    "ndarray_to_tensor",
    "CircuitModel",
    "EncryptedModelInput",
    "ModelInputEncryptor",
    "issue_model_key",
    "request_model_key",
    "encrypt_model_input",
    "predict",
]
