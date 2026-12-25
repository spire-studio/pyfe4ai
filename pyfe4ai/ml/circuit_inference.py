"""Encrypted inference of small models with bounded-key circuit FE (``bcfe/gc_ristretto255``, *experimental*):
the functional key is the model.

A :class:`~pyfe4ai.ml.CircuitModel` is a small model architecture -- a logistic regression, a linear classifier over ``k``
classes, or a network with one hidden ReLU layer and a decision or an argmax over ``k`` classes -- as a public
circuit ``C(w, x)`` of :mod:`pyfe4ai.circuits`, with the fixed-point scales that turn float weights ``w`` and
float features ``x`` into the circuit's integer fields. The parties are separate (unlike the single trust domain
of :class:`~pyfe4ai.ml.FESchemeWrapper`):

* the **authority** sets up ``bcfe/gc_ristretto255`` -- or ``bcfe/gc_mlkem``, whose labels are also encrypted
  with ML-KEM-768 (a hybrid, not proved post-quantum; about four times the size) -- for ``model.circuit`` and
  issues keys: one slot per issued model, at most ``max_keys`` in all;
* the **model owner** (the key holder) gets the key of its weights: :func:`~pyfe4ai.ml.issue_model_key` (the authority makes
  the key, h1) or :func:`~pyfe4ai.ml.request_model_key` (the model owner makes its key pairs, h2, and the authority alone
  cannot decrypt its slot);
* the **data owner** encrypts its features to the slots of the signed slot list, pinning the authority's key:
  :func:`~pyfe4ai.ml.encrypt_model_input`;
* the model owner decrypts the prediction, and nothing else about the features: :func:`~pyfe4ai.ml.predict`.

.. code-block:: python

   import pyfe4ai
   from pyfe4ai.ml import CircuitModel, encrypt_model_input, issue_model_key, predict

   model = CircuitModel.logistic_regression(n_features=4)            # public: the architecture and the scales
   kg, _ = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model.circuit, max_keys=4)   # the authority
   kg.setup()
   key = issue_model_key(kg, model, {"weights": w, "bias": b}, requester="svc-scoring-01")  # the model owner's
   pp, vk = kg.get_public_parameters(), kg.verification_key        # vk: once, over a channel the data owner trusts
   enc = encrypt_model_input(x, model, pp, authority_vk=vk)          # the data owner
   label = predict(enc, model, key, pp)                               # the model owner: 0 or 1

**What each party learns.** A key holder learns ``C(w, x)`` for the ``w`` of each key it holds and each
ciphertext encrypted to that key's slot, and nothing more about ``x`` than those values determine (IND security
of the scheme, classical, in the random-oracle model; see :ref:`bcfe-security`). That is "only the prediction"
only if ``w`` is a genuine model: the circuit fixes the architecture, not the weights, and the data owner cannot
see ``w``. Crafted weights read features out -- one key of a linear classifier over 256 classes can return a
feature exactly, a threshold key one bit of a feature -- and one requester may hold several slots (one per
distinct ``w``, up to ``max_keys``), each giving its own value on every ciphertext encrypted to it. Only the
authority sees the weights it issues: it must vet them (the issuance policy sees attributes, not ``w``), and the
data owner should encrypt to the slots it accepts only (``slots=``, by slot id, with the ``pp_digest`` pinned).
The data owner learns nothing about ``w`` (the slot list does not show it). The authority learns ``w`` (both
issuance modes send it the quantized weights) and can always obtain the predictions: with h1 it made the key
(``keep_issued_keys=False`` only promises not to keep it), and with h2 it can issue itself a slot of the same
``w``, which receives a prediction from every ciphertext encrypted to it (by default, every slot). A data owner
that does not trust the authority with its predictions can only select slots, which helps under h2 (encrypt to
the model owner's slot id alone) and not under h1 (the authority made that slot's key).

**Limits** (read :ref:`bcfe-security` before use):

* **Size.** A ciphertext holds one component per slot it is encrypted to. A logistic regression over 100
  features is about 1.1 MB per slot with 16-bit weights and features (1.6 MB with ``data_wires="labels"``) and
  about 0.29 MB with 8-bit ones; a network 4-8-3 about 0.22 MB, 64-16-1 about 3.1 MB; a network 784-128-10
  (MNIST size) about 295 MB per slot even with 8-bit words (16.8 million table entries), plus 52 MB of slot
  public keys in the public parameters: not usable (with 16-bit words its circuit, about 1.5 * 10^8 wires, is
  beyond the 2^26-wire bound of the circuit encoding and cannot be built). Small models only: tens to a few hundred features, a
  hidden layer of a few to a few dozen units (:meth:`~pyfe4ai.ml.CircuitModel.sizes` gives a model's numbers).
* **The key holder knows w.** No function privacy: the key carries the quantized weights.
* **Keys before data.** A key opens only ciphertexts made after its slot existed: issue the model's key first,
  then hand the public parameters to the data owners; a new model needs new ciphertexts.
* **Predictions are not authenticated: honest encryptor.** The data owner is assumed to garble correctly. A
  dishonest one makes :func:`~pyfe4ai.ml.predict` return any class it wants, without knowing ``w`` and without
  an error (it sets the output gates' tables and decoding bits): an applicant can force "approve". Do not use a
  prediction to decide anything against the data owner's interest unless the data owner is trusted to encrypt
  honestly (there is no proof of honest garbling in this scheme). A dishonest data owner can also make a
  prediction any function of ``w`` (harmful once the prediction goes back to it), or learn a bit of ``w`` from
  whether decryption works: do not send predictions or failures back to it unless that is the purpose.
* **Every slot of the ciphertext gets a prediction.** The data owner's ciphertext is opened by every slot it is
  encrypted to, each with its own model: select the slots you accept (``slots=``, by slot id with the
  ``pp_digest`` pinned) -- the default is every slot of the list. ``max_keys`` bounds the models in all.
* **Fixed point.** Weights and features are rounded to ``2^-frac_bits`` and must fit the circuit's widths
  (:class:`~pyfe4ai.core.exceptions.FEValidationError` otherwise, or ``clip=True`` to saturate); the hidden
  activations of a network saturate at ``2^hidden_bits - 1``. :meth:`~pyfe4ai.ml.CircuitModel.predict_plain` computes the
  same fixed-point model in the clear, so you can measure the agreement with the float model before issuing.

**Not for federated aggregation.** bcfe computes a function of one data owner's ``x`` per ciphertext: there is
no aggregation across clients' ciphertexts (each is garbled for itself), a key must exist before the data it
opens (a key per round of aggregation weights would be a new slot per round, and ``max_keys`` bounds them), and
a ciphertext of a whole gradient would be a circuit of megabytes per slot. Aggregation of many clients' vectors
under one key is what the MCFE and MIFE schemes of :class:`~pyfe4ai.ml.FESchemeWrapper` do
(:func:`~pyfe4ai.ml.aggregate_gradients`); the wrapper refuses ``bcfe`` and points here.
"""

from __future__ import annotations

import copy
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyfe4ai import circuits
from pyfe4ai.core import forksafe, registry
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.ml.wrapper import _to_numpy

#: The scheme of the adapter.
SCHEME_ID = "bcfe/gc_ristretto255"
#: The schemes the adapter runs on: the classical one and the one with labels also under ML-KEM-768
#: (``bcfe/gc_mlkem``, hybrid with hashed ElGamal; not proved post-quantum); the authority's setup decides, the
#: public parameters say which.
SCHEME_IDS = ("bcfe/gc_ristretto255", "bcfe/gc_mlkem")
#: The model architectures (:attr:`CircuitModel.kind`).
MODEL_KINDS = ("logistic_regression", "linear_classifier", "mlp", "mlp_classifier")
#: The largest fixed-point fraction the adapter takes (the scales are ``2^frac_bits``).
MAX_FRAC_BITS = 48


def _bits(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= circuits.library.MAX_WIDTH:
        raise FEValidationError("{} must be an int in [1, {}], got {!r}".format(what, circuits.library.MAX_WIDTH, value))
    return value


def _frac(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_FRAC_BITS:
        raise FEValidationError("{} must be an int in [0, {}], got {!r}".format(what, MAX_FRAC_BITS, value))
    return value


def _count(value, what: str, least: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise FEValidationError("{} must be an int >= {}, got {!r}".format(what, least, value))
    return value


class CircuitModel:
    """A small model as a public circuit of :mod:`pyfe4ai.circuits`, with its fixed-point scales.

    Build one with :meth:`logistic_regression`, :meth:`linear_classifier` or :meth:`mlp`. The model is public:
    its architecture, widths and scales (the weights are the key, the features the data). Immutable; it pickles.

    Scales: a weight ``v`` becomes ``round(v * 2^weight_frac_bits)``, a feature ``round(x * 2^feature_frac_bits)``,
    a first-layer bias ``round(b * 2^(weight_frac_bits + feature_frac_bits))`` (the scale of the products); in a
    network the hidden activations keep ``hidden_frac_bits`` (the sums are shifted right by
    ``weight_frac_bits + feature_frac_bits - hidden_frac_bits``) and the output bias is scaled by
    ``2^(weight_frac_bits + hidden_frac_bits)``.
    """

    __slots__ = ("_kind", "_circuit", "_n_features", "_n_classes", "_hidden", "_wf", "_xf", "_hf")

    def __init__(self, kind: str, circuit: circuits.ParamCircuit, n_features: int, n_classes: int, hidden: int,
                 weight_frac_bits: int, feature_frac_bits: int, hidden_frac_bits: int) -> None:
        if kind not in MODEL_KINDS:
            raise FEValidationError("kind must be one of {}".format(", ".join(MODEL_KINDS)))
        circuit = _bound(circuit, kind, weight_frac_bits, feature_frac_bits, hidden_frac_bits)
        for attr, value in (("_kind", kind), ("_circuit", circuit), ("_n_features", n_features),
                            ("_n_classes", n_classes), ("_hidden", hidden), ("_wf", weight_frac_bits),
                            ("_xf", feature_frac_bits), ("_hf", hidden_frac_bits)):
            object.__setattr__(self, attr, value)

    def __setattr__(self, name, value):
        raise AttributeError("a CircuitModel is immutable")

    def __reduce__(self):
        return (CircuitModel, (self._kind, self._circuit, self._n_features, self._n_classes, self._hidden, self._wf,
                               self._xf, self._hf))

    def __repr__(self) -> str:
        return "CircuitModel({}, n_features={}, n_classes={}{}, frac_bits=(w {}, x {}{}))".format(
            self._kind, self._n_features, self._n_classes, ", hidden={}".format(self._hidden) if self._hidden else "",
            self._wf, self._xf, ", h {}".format(self._hf) if self._hidden else "")

    # -- the architectures

    @classmethod
    def logistic_regression(cls, n_features: int, *, weight_bits: int = 8, feature_bits: int = 8,
                            weight_frac_bits: int = 4, feature_frac_bits: int = 4,
                            mul: str = "booth") -> "CircuitModel":
        """The decision of a logistic regression (or a linear SVM): class 1 iff ``w . x + b >= 0`` (probability
        at least 1/2). Circuit :func:`~pyfe4ai.circuits.library.linear_threshold`; parameters ``{"weights": (n,),
        "bias": scalar}``; prediction 0 or 1.

        Raises:
            FEValidationError: For a count, width or fraction out of range.
        """
        n = _count(n_features, "n_features")
        bw, bx = _bits(weight_bits, "weight_bits"), _bits(feature_bits, "feature_bits")
        wf, xf = _frac(weight_frac_bits, "weight_frac_bits"), _frac(feature_frac_bits, "feature_frac_bits")
        return cls("logistic_regression", circuits.linear_threshold(n=n, bw=bw, bx=bx, mul=mul), n, 2, 0, wf, xf, 0)

    @classmethod
    def linear_classifier(cls, n_features: int, n_classes: int, *, weight_bits: int = 8, feature_bits: int = 8,
                          weight_frac_bits: int = 4, feature_frac_bits: int = 4,
                          mul: str = "booth") -> "CircuitModel":
        """The argmax of ``k`` linear scores ``W x + b`` (a multinomial logistic regression, a one-vs-rest linear
        SVM). Circuit :func:`~pyfe4ai.circuits.library.argmax_scores`; parameters ``{"weights": (k, n), "bias":
        (k,)}`` (the layout of ``torch.nn.Linear(n, k)``); prediction the class index in ``[0, k)``, the lowest
        of equal maxima.

        Raises:
            FEValidationError: For a count, width or fraction out of range.
        """
        n, k = _count(n_features, "n_features"), _count(n_classes, "n_classes", 2)
        bw, bx = _bits(weight_bits, "weight_bits"), _bits(feature_bits, "feature_bits")
        wf, xf = _frac(weight_frac_bits, "weight_frac_bits"), _frac(feature_frac_bits, "feature_frac_bits")
        return cls("linear_classifier", circuits.argmax_scores(k=k, n=n, bw=bw, bx=bx, mul=mul), n, k, 0, wf, xf, 0)

    @classmethod
    def mlp(cls, n_features: int, hidden: int, *, n_classes: int | None = None, weight_bits: int = 8,
            feature_bits: int = 8, hidden_bits: int = 8, weight_frac_bits: int = 4, feature_frac_bits: int = 4,
            hidden_frac_bits: int | None = None, mul: str = "booth") -> "CircuitModel":
        """A network with one hidden ReLU layer: ``h = ReLU(W1 x + b1)``, then the decision ``[w2 . h + b2 >= 0]``
        (``n_classes=None``, circuit :func:`~pyfe4ai.circuits.library.mlp`, parameters ``{"w1": (hidden, n),
        "b1": (hidden,), "w2": (hidden,), "b2": scalar}``) or the argmax of ``W2 h + b2`` over ``k`` classes
        (``n_classes=k``, circuit :func:`~pyfe4ai.circuits.library.mlp_argmax`, ``"w2": (k, hidden)``, ``"b2":
        (k,)``). The activations are unsigned ``hidden_bits``-bit numbers with ``hidden_frac_bits`` (default:
        ``feature_frac_bits``) fractional bits that **saturate** at ``2^hidden_bits - 1``.

        Raises:
            FEValidationError: For a count, width or fraction out of range, or ``hidden_frac_bits`` above
                ``weight_frac_bits + feature_frac_bits`` (the shift would be negative) or too small for the sums.
        """
        n, hid = _count(n_features, "n_features"), _count(hidden, "hidden")
        k = None if n_classes is None else _count(n_classes, "n_classes", 2)
        bw, bx = _bits(weight_bits, "weight_bits"), _bits(feature_bits, "feature_bits")
        bh = _bits(hidden_bits, "hidden_bits")
        wf, xf = _frac(weight_frac_bits, "weight_frac_bits"), _frac(feature_frac_bits, "feature_frac_bits")
        hf = xf if hidden_frac_bits is None else _frac(hidden_frac_bits, "hidden_frac_bits")
        shift = wf + xf - hf
        acc1 = circuits.linear_acc_bits(n, bw, bx)
        if not 0 <= shift <= acc1 - 2:
            raise FEValidationError("hidden_frac_bits must be in [{}, {}] for these widths and fractions".format(
                max(0, wf + xf - (acc1 - 2)), wf + xf))
        if k is None:
            circuit = circuits.mlp(n=n, hidden=hid, bw=bw, bx=bx, bh=bh, shift=shift, mul=mul)
            return cls("mlp", circuit, n, 2, hid, wf, xf, hf)
        circuit = circuits.mlp_argmax(n=n, hidden=hid, k=k, bw=bw, bx=bx, bh=bh, shift=shift, mul=mul)
        return cls("mlp_classifier", circuit, n, k, hid, wf, xf, hf)

    # -- read-only properties

    @property
    def kind(self) -> str:
        """The architecture, ``"logistic_regression"``, ``"linear_classifier"``, ``"mlp"`` or ``"mlp_classifier"``."""
        return self._kind

    @property
    def circuit(self) -> circuits.ParamCircuit:
        """The public circuit ``C(w, x)`` (give it to ``pyfe4ai.create("bcfe/gc_ristretto255", circuit=...)``)."""
        return self._circuit

    @property
    def n_features(self) -> int:
        return self._n_features

    @property
    def n_classes(self) -> int:
        """2 for a decision, ``k`` for an argmax."""
        return self._n_classes

    @property
    def frac_bits(self) -> dict:
        """The fixed-point fractions as ``{"weights": ..., "features": ..., "hidden": ...}`` (``hidden`` 0
        without a hidden layer)."""
        return {"weights": self._wf, "features": self._xf, "hidden": self._hf}

    # -- quantization

    def _shapes(self) -> dict:
        n, k, h = self._n_features, self._n_classes, self._hidden
        if self._kind == "logistic_regression":
            return {"weights": (n,), "bias": ()}
        if self._kind == "linear_classifier":
            return {"weights": (k, n), "bias": (k,)}
        if self._kind == "mlp":
            return {"w1": (h, n), "b1": (h,), "w2": (h,), "b2": ()}
        return {"w1": (h, n), "b1": (h,), "w2": (k, h), "b2": (k,)}

    def _scales(self) -> dict:
        wf, xf, hf = self._wf, self._xf, self._hf
        if self._kind in ("logistic_regression", "linear_classifier"):
            return {"weights": wf, "bias": wf + xf}
        return {"w1": wf, "b1": wf + xf, "w2": wf, "b2": wf + hf}

    def _quantize(self, name: str, value, shape: tuple, frac: int, field, clip: bool) -> list:
        """*value* (an array-like of *shape*) rounded to ``2^-frac`` and checked against the layout *field*."""
        try:
            raw = _to_numpy(value)
        except (TypeError, ValueError):
            raise FEValidationError("{} must be numbers".format(name)) from None
        if raw.dtype.kind not in "iuf":  # no strings, bools, complex or objects
            raise FEValidationError("{} must be real numbers (int or float arrays)".format(name))
        arr = raw.astype(np.float64)
        if arr.shape != shape and not (shape == () and arr.shape == (1,)):
            raise FEValidationError("{} must have the shape {}, got {}".format(name, shape, arr.shape))
        if not np.all(np.isfinite(arr)):
            raise FEValidationError("{} must be finite".format(name))
        lo, hi = field.min_value, field.max_value
        # round half to even, then compare as Python ints (a float64 cannot hold every bound of a field wider
        # than 53 bits: 2^59 - 1 rounds to 2^59)
        with np.errstate(over="ignore"):
            rounded = np.rint(arr.reshape(-1) * math.ldexp(1.0, frac))
        # a finite value may overflow to +-inf when scaled: out of range (before int(), which refuses inf)
        scaled = [int(v) if np.isfinite(v) else (hi + 1 if v > 0 else lo - 1) for v in rounded]
        if clip:
            return [min(max(v, lo), hi) for v in scaled]
        for index, v in enumerate(scaled):
            if not lo <= v <= hi:  # the element, never the value (weights and features are secret)
                raise FEValidationError(
                    "{}[{}] does not fit the circuit: {} signed bits with {} fractional bits hold [{}, {}] / 2^{}; "
                    "lower the fractional bits, widen the circuit, or pass clip=True".format(
                        name, index, field.bits, frac, lo, hi, frac))
        return scaled

    def key_values(self, params: Mapping, *, clip: bool = False) -> dict:
        """The circuit's key values (ints, by field) of the float model parameters *params* (a mapping of the names
        of the architecture's docstring to numpy arrays, ``torch.Tensor`` or nested lists of real numbers), each
        scaled by its ``2^frac_bits`` and rounded half to even.

        Raises:
            FEValidationError: For missing or extra parameters, another shape, a value that is not finite, or (with
                ``clip=False``) one that does not fit its field; the message names the parameter and the element,
                never the value.
        """
        if not isinstance(params, Mapping):
            raise FEValidationError("params must be a mapping of the model's parameters")
        shapes, scales = self._shapes(), self._scales()
        if set(params) != set(shapes):
            raise FEValidationError("params of a {} are exactly {}".format(self._kind, ", ".join(shapes)))
        layout = self._circuit.key_layout
        fields = {f.name: f for f in layout.fields}
        out = {}
        for name, shape in shapes.items():
            values = self._quantize(name, params[name], shape, scales[name], fields[name], clip)
            out[name] = values[0] if fields[name].count == 1 else values
        return out

    def data_values(self, features, *, clip: bool = False) -> dict:
        """The circuit's data values (``{"x": ints}``) of the float feature vector *features*.

        Raises:
            FEValidationError: As :meth:`key_values` (the parameter is ``x``).
        """
        field = self._circuit.data_layout.fields[0]
        return {"x": self._quantize("x", features, (self._n_features,), self._xf, field, clip)}

    def label_of(self, output: Mapping) -> int:
        """The predicted class of the circuit's decoded output (``decision`` or ``index``)."""
        if self._kind in ("logistic_regression", "mlp"):
            return int(output["decision"])
        return int(output["index"])

    def predict_plain(self, params: Mapping, features, *, clip: bool = False) -> int:
        """The prediction of the same fixed-point model in the clear (the circuit evaluated on the quantized
        values): what :func:`~pyfe4ai.ml.predict` decrypts, to check the agreement with the float model before issuing."""
        out = self._circuit.evaluate(self.key_values(params, clip=clip), self.data_values(features, clip=clip))
        return self.label_of(out)

    def sizes(self, data_wires: str = "hardwired") -> dict:
        """The raw bytes of one slot of this model: ``{"key_bits": m, "table_entries": ..., "slot_public_keys":
        32 (2m + 1), "ciphertext_component": ..., "key": 32 (m + 1)}`` (the JSON records carry them in base64, a
        third more). ``data_wires`` is the setup's mode."""
        if data_wires not in circuits.MODES:
            raise FEValidationError("data_wires must be one of {}".format(", ".join(circuits.MODES)))
        guarded = self._circuit.circuit.guard()
        stats = guarded.stats(data_wires)
        m = self._circuit.circuit.m
        n = self._circuit.circuit.n
        entries = stats["table_entries"]
        component = 32 + 16 * (2 * m + 1) + 16 * entries + (self._circuit.circuit.n_out + 7) // 8
        if data_wires == "labels":
            component += 16 * n
        return {"key_bits": m, "table_entries": entries, "slot_public_keys": 32 * (2 * m + 1),
                "ciphertext_component": component, "key": 32 * (m + 1)}


def _bound(circuit: circuits.ParamCircuit, kind: str, wf: int, xf: int, hf: int) -> circuits.ParamCircuit:
    """*circuit* with the model's kind and fixed-point scales in its params (``"ml_model"``): they are then part of
    the circuit description, which the public parameters carry and their pp digest covers, so a data owner whose
    model has other scales is refused by the public-parameter check instead of encrypting features the model owner
    reads at the wrong scale. Idempotent."""
    ml = {"kind": kind, "weight_frac_bits": wf, "feature_frac_bits": xf, "hidden_frac_bits": hf}
    params = circuit.params
    if params.get("ml_model") == ml:
        return circuit
    params["ml_model"] = ml
    return circuits.ParamCircuit(circuit.name, params, circuit.circuit, circuit.key_layout, circuit.data_layout,
                                 circuit.output_layout)


def _crypto_class(pp):
    """The crypto class of the scheme of *pp* (checked by :func:`_check_model_pp` first)."""
    return registry.get_scheme(pp["scheme"]).crypto


def _check_model_pp(model: CircuitModel, pp) -> None:
    """*pp* are public parameters of ``bcfe/gc_ristretto255`` for *model*'s circuit.

    Raises:
        FEValidationError: Otherwise.
    """
    if not isinstance(model, CircuitModel):
        raise FEValidationError("model must be a pyfe4ai.ml.CircuitModel")
    if not isinstance(pp, Mapping) or pp.get("scheme") not in SCHEME_IDS:
        raise FEValidationError("pp must be public parameters of {}".format(" or ".join(SCHEME_IDS)))
    if pp.get("circuit") != model.circuit.describe():
        raise FEValidationError("these public parameters are for another circuit than the model's")


@dataclass(frozen=True)
class EncryptedModelInput:
    """A data owner's encrypted feature vector for a :class:`~pyfe4ai.ml.CircuitModel` (from :func:`~pyfe4ai.ml.encrypt_model_input`): the
    ``bcfe/gc_ristretto255`` ciphertext, one component per slot it is encrypted to."""

    ciphertext: dict
    n_features: int

    def to_dict(self) -> dict:
        return {"ciphertext": self.ciphertext, "n_features": self.n_features}

    @classmethod
    def from_dict(cls, d: dict) -> "EncryptedModelInput":
        """Read :meth:`to_dict` back (the scheme checks the ciphertext when decrypting).

        Raises:
            ValueError: Unless *d* has exactly ``ciphertext`` (a dict) and ``n_features`` (a positive int).
        """
        if not isinstance(d, dict) or set(d) != {"ciphertext", "n_features"}:
            raise ValueError("an encrypted model input has exactly the keys ciphertext, n_features")
        n = d["n_features"]
        if not isinstance(d["ciphertext"], dict) or isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("ciphertext must be a dict and n_features a positive int")
        return cls(ciphertext=d["ciphertext"], n_features=n)


def issue_model_key(kg, model: CircuitModel, params: Mapping, *, requester: str, attributes=(),
                    label: str | None = None, clip: bool = False) -> dict:
    """The authority issues the key of the model *params* to the model owner *requester* (h1:
    :meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.issue_key` of
    :meth:`~pyfe4ai.ml.CircuitModel.key_values`). The authority sees the quantized weights.

    Args:
        kg: The authority, set up for ``model.circuit``.
        requester: The model owner's **authenticated** id (the library cannot authenticate it).
        attributes, label: As ``issue_key`` (the issuance policy's attributes, the slot's public name).

    Raises:
        FEValidationError: For a key generator of another circuit, or parameters that do not fit the model.
        FEKeyError: As ``issue_key`` (policy, cap, an authority of ``key_mode = "h2"``).
    """
    if not isinstance(model, CircuitModel):
        raise FEValidationError("model must be a pyfe4ai.ml.CircuitModel")
    if getattr(kg, "circuit", None) is None or kg.circuit.describe() != model.circuit.describe():
        raise FEValidationError("the key generator is not set up for the model's circuit (the same architecture, "
                                "widths and fixed-point scales)")
    if getattr(kg, "key_mode", "h1") != "h1":
        raise FEKeyError("this authority issues keys with key_mode='h2': the model owner requests its key "
                         "(request_model_key) and the authority answers with authorize()")
    return kg.issue_key(model.key_values(params, clip=clip), requester=requester, attributes=attributes, label=label)


def request_model_key(holder, model: CircuitModel, params: Mapping, *, clip: bool = False) -> dict:
    """The model owner's request for the key of *params* (h2): ``holder.request`` of :meth:`~pyfe4ai.ml.CircuitModel.key_values`,
    *holder* from ``BCFEGCRistretto255.key_holder(pp)``. Send the request (it holds the quantized weights) to the
    authority only; its ``authorize`` returns the grant, and ``holder.finish(grant)`` the key. The authority alone
    then cannot decrypt the model's slot.

    Raises:
        FEValidationError: For parameters that do not fit the model, or a holder of another circuit.
    """
    if not isinstance(model, CircuitModel):
        raise FEValidationError("model must be a pyfe4ai.ml.CircuitModel")
    setup = getattr(getattr(holder, "_pp", None), "setup", None)
    if setup is None or setup.circuit.describe() != model.circuit.describe():
        raise FEValidationError("the key holder is not for the model's circuit")
    return holder.request(model.key_values(params, clip=clip))


class ModelInputEncryptor:
    """A data owner's long-lived encryptor for one :class:`~pyfe4ai.ml.CircuitModel`: one crypto object of the
    scheme, so that its checks of the slot list's history apply from one encryption to the next -- with a pinned
    ``authority_vk``, a list older than one it already encrypted to (rolled back) or one that does not extend it
    (forked) is refused. Encryptions on one object run one at a time (a lock, renewed in a forked child).

    Args:
        model: The model.
        authority_vk, security_profile, min_slot_list_version: As :func:`~pyfe4ai.ml.encrypt_model_input`.

    Raises:
        FEValidationError: For a malformed option (checked at the first encryption, with the first public
            parameters).
    """

    def __init__(self, model: CircuitModel, *, authority_vk=None, security_profile: str = "toy",
                 min_slot_list_version: int = 0) -> None:
        if not isinstance(model, CircuitModel):
            raise FEValidationError("model must be a pyfe4ai.ml.CircuitModel")
        self.model = model
        self._options = {"authority_vk": authority_vk, "security_profile": security_profile,
                         "min_slot_list_version": min_slot_list_version}
        self._crypto = None
        self._lock = threading.Lock()
        forksafe.track(self)

    def _after_fork_in_child(self) -> None:
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        with self._lock:                                                 # one consistent moment of the history
            state = dict(self.__dict__)
            state["_crypto"] = copy.copy(self._crypto)                  # a copy owns its own crypto object
        del state["_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        forksafe.track(self)

    def __copy__(self) -> "ModelInputEncryptor":
        twin = object.__new__(type(self))
        twin.__setstate__(self.__getstate__())
        return twin

    def __repr__(self) -> str:
        return "ModelInputEncryptor({!r}, pinned={})".format(self.model, self._options["authority_vk"] is not None)

    def encrypt(self, features, pp: dict, *, slots=None, clip: bool = False) -> EncryptedModelInput:
        """Encrypt *features* to the slots of *pp* (the public parameters as the data owner has them now), with the
        checks of :func:`~pyfe4ai.ml.encrypt_model_input` and, with a pinned key, of the slot list's history.

        Raises:
            FEValidationError, FEConfigError: As :func:`~pyfe4ai.ml.encrypt_model_input`; also for a list
                rolled back or forked with respect to an earlier encryption of this object.
        """
        _check_model_pp(self.model, pp)
        x = self.model.data_values(features, clip=clip)
        with self._lock:
            if self._crypto is None:
                self._crypto = _crypto_class(pp)(dict(self._options, keys={"pp": pp}))
            else:
                self._crypto.keys = {"pp": pp}
            ct = self._crypto.encrypt(x, slots=slots)
        return EncryptedModelInput(ciphertext=ct, n_features=self.model.n_features)


def encrypt_model_input(features, model: CircuitModel, pp: dict, *, authority_vk=None,
                        security_profile: str = "toy", min_slot_list_version: int = 0, slots=None,
                        clip: bool = False) -> EncryptedModelInput:
    """The data owner encrypts its features for *model*: one component per selected slot of the signed slot list.

    Args:
        features: The float feature vector (numpy array, ``torch.Tensor`` or list), ``n_features`` long.
        pp: The authority's public parameters for ``model.circuit``.
        authority_vk: The authority's pinned verification key (``kg.verification_key``, obtained once over a channel
            you trust): the encryption then goes only to a slot list the authority signed. Without it, a forged
            slot would receive ``x``: ``security_profile="standard"`` refuses, ``"toy"`` warns.
        min_slot_list_version: Refuse an older slot list. Each call builds its own crypto object, so the
            rolled-back and forked checks of a long-lived encryptor (its history) do not carry from one call to
            the next: this floor (with a pinned key) is what refuses an older list here. A data owner that
            encrypts repeatedly uses one :class:`~pyfe4ai.ml.ModelInputEncryptor` instead, which keeps the
            history.
        slots: The slots to encrypt to (``None``: every slot of the list; slot ids, or labels -- which are not
            unique). Every selected slot's model gets its prediction.
        clip: Saturate features that do not fit instead of refusing them.

    Raises:
        FEValidationError: For public parameters of another circuit or that do not check (their signature
            included), features of another shape or that do not fit, or a refused slot list (see
            :meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255.encrypt`).
        FEConfigError: Under ``security_profile="standard"`` without ``authority_vk``.
    """
    encryptor = ModelInputEncryptor(model, authority_vk=authority_vk, security_profile=security_profile,
                                    min_slot_list_version=min_slot_list_version)
    return encryptor.encrypt(features, pp, slots=slots, clip=clip)


def predict(encrypted: EncryptedModelInput, model: CircuitModel, key: dict, pp: dict) -> int:
    """The model owner decrypts the prediction of its model on the encrypted features: the class (0 or 1 for a
    decision, the index in ``[0, k)`` for an argmax), and nothing else about the features.

    Raises:
        FEValidationError: For public parameters of another circuit, or a ciphertext that does not check.
        FEKeyError: For a key of another slot or setup, or a ciphertext without a component for the key's slot
            (made before the key, or not encrypted to it).
        FESchemeError: For a component that does not decrypt with the key (one error, whatever the cause).
    """
    _check_model_pp(model, pp)
    if not isinstance(encrypted, EncryptedModelInput):
        raise FEValidationError("encrypted must be an EncryptedModelInput (from encrypt_model_input)")
    if encrypted.n_features != model.n_features:
        raise FEValidationError("the encrypted input has {} features, the model {}".format(
            encrypted.n_features, model.n_features))
    out = _crypto_class(pp)({"keys": {"pp": pp}}).decrypt(encrypted.ciphertext, key)
    return model.label_of(out)


__all__ = [
    "CircuitModel",
    "EncryptedModelInput",
    "MODEL_KINDS",
    "ModelInputEncryptor",
    "encrypt_model_input",
    "issue_model_key",
    "predict",
    "request_model_key",
]
