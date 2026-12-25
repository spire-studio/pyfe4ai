"""The serialized objects of the schemes: their layouts and byte codecs.

Every object that leaves a scheme -- public parameters, parameter records,
encryption keys, functional keys and key shares, ciphertexts, partial
decryptions -- is a dict (JSON-friendly, with bytes for the binary formats).
Its layout is declared once as a :class:`~pyfe4ai.core.formats.record.Record`:
the fields in wire order, what each holds, and what an absent field means
(versions and their markers: :mod:`pyfe4ai.core.versions`). The schemes build
these dicts with ``Record.new`` and read them through record views, so the
dicts themselves are what they were: a record is the dict, not a copy.

* :mod:`~pyfe4ai.core.formats.record` -- :class:`~pyfe4ai.core.formats.record.Record` and :class:`~pyfe4ai.core.formats.record.Field`;
* :mod:`~pyfe4ai.core.formats.binary` -- the byte codecs of the Ring-LWE ciphertexts and values;
* :mod:`~pyfe4ai.core.formats.lwe` -- the LWE schemes (ABDP15, FullySec, the ABMPSW20 MCFE);
* :mod:`~pyfe4ai.core.formats.ring_lwe` -- the Ring-LWE schemes;
* :mod:`~pyfe4ai.core.formats.dl` -- the discrete-log and DCR schemes;
* :mod:`~pyfe4ai.core.formats.pairing` -- the pairing schemes (function-hiding IPFE, MIFE and MCFE) and the quadratic schemes;
* :mod:`~pyfe4ai.core.formats.ab_uipfe` -- the multi-client attribute-based unbounded IPFE (``mcfe/ab_uipfe_pairing``);
* :mod:`~pyfe4ai.core.formats.threshold` -- key shares, replicated pieces and partial decryptions of the threshold schemes.
* :mod:`~pyfe4ai.core.formats.garbled` -- the bounded-key circuit FE (``bcfe``): public parameters and slot lists, keys, ciphertexts, the requests and grants of the holder-generated issuance, and their digests.
* :mod:`~pyfe4ai.core.formats.identity` -- the identity directory of :mod:`pyfe4ai.ac` and the ciphertexts and keys bound to it.
* :mod:`~pyfe4ai.core.formats.keyissue` -- the threshold key issuance of ``sife/cp_ab_pairing`` and ``sife/kp_ab_pairing_adaptive``: key-server records, shares, requests, partial keys.
"""
