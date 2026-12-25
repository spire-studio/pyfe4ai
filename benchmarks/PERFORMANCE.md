# Performance

Headline timings of PyFE4AI 1.0.0 on the federated-learning aggregation path,
with the native backend (the Rust extension `pyfe4ai._rust_native`) and with
the Python backend. One thread unless stated, `security_profile="standard"`,
three clients, gradients with two decimal digits (`X = 100`, `Y = 1`).

**How it was measured.** Medians of seven passes on 2026-12-24, in a Linux
container on a virtual machine (Ubuntu 24.04, Python 3.10) on an Apple M4 Pro;
a one-thread job was bound to one virtual CPU, a four-thread job to four.
Timings vary with the machine and its load. The commands of
`benchmarks/run.py` reproduce them (see `README.md`), for example
`python benchmarks/run.py fl-compare --families ring_lwe --backend native`.
Numbers that were not measured again for 1.0.0 are in *Earlier measurements*
at the end; they come from another machine, so do not compare the two.

## MCFE over Ring-LWE (`mcfe/ring_lwe`), 10^4 gradient elements

The ciphertext format matters for the aggregator: `mcfe/ring_lwe` writes JSON
ciphertexts by default, and `ct_format="binary"` (crypto config, or
`FESchemeWrapper(..., crypto_options={"ct_format": "binary"})`) selects the
compact binary format.

| | ciphertexts | client | aggregator |
| --- | --- | ---: | ---: |
| native, 1 thread | JSON (default) | 15.5 ms | 6.10 ms |
| native, 1 thread | binary | 15.0 ms | 4.41 ms |
| native, 1 thread, `ring_modulus="rns"` | binary | 14.8 ms | 4.18 ms |
| native, 4 threads | binary | 5.29 ms | 2.61 ms |
| native, online phase after `precompute_gradient` / `prepare_aggregation` | binary | 0.16 ms | 2.18 ms |
| Python backend (`PYFE4AI_BACKEND=python`) | JSON (default) | 307 ms | 156 ms |

- The offline phase takes 14.9 ms per client, most of it exact discrete
  Gaussian sampling (FACCT, the default under `standard`), and 2.09 ms for
  the aggregator (the label-dependent key terms).
- Ciphertexts take 24.6 B per element with `ct_format="binary"` (68.4 B as
  JSON).
- On the Python backend most of the client's time is exact sampling in
  Python.

## Native and Python backends

The same code on its two backends (`PYFE4AI_BACKEND=native` and
`PYFE4AI_BACKEND=python`), one thread, each scheme's default options:

| workload | step | Python backend | native |
| --- | --- | ---: | ---: |
| MCFE Ring-LWE (`mcfe/ring_lwe`), 10^4 elements | client | 307 ms | 15.5 ms |
| | aggregator | 156 ms | 6.10 ms |
| decentralized MCFE (`mcfe/ring_lwe_decentralized`), 10^4 elements | client | 310 ms | 15.5 ms |
| | key share, per client | 23.1 ms | 2.60 ms |
| | aggregator | 149 ms | 5.43 ms |
| threshold MCFE (`mcfe/ring_lwe_threshold`), 10^4 elements, `s = 3, t = 2` | client | 434 ms | 22.5 ms |
| | partial decryption, per server | 256 ms | 6.34 ms |
| | every party of the round on one machine | 624 ms | 20.9 ms |
| dense-LWE MCFE (`mcfe/lwe`), 200 elements | client | 434 ms | 65.2 ms |
| | aggregator | 441 ms | 71.9 ms |
| DDH MCFE over ristretto255 (`mcfe/ddh_ristretto255`), 20 elements | client | 52.2 ms | 1.09 ms |
| | aggregator | 69.5 ms | 2.15 ms |
| pairing MCFE (`mcfe/fh_multi_ipe_pairing`), 5 elements | client | – | 7.42 ms |
| | aggregator | – | 99.5 ms |

- On the lattice schemes the Python backend takes about 5 to 40 times as
  long. The gap grows with native threads.
- "Every party of the round on one machine" is what `fl-compare` reports as
  the threshold aggregator: the key shares of the round for the `t` enrolled
  servers (6.95 ms native), their partial decryptions and the combination
  (1.03 ms). The weight part of the key shares is made once for all rounds
  (12.7 ms).
- Threshold MCFE writes binary ciphertexts by default, 71.3 B per element,
  and uses the RNS modulus and split key shares. With the options of earlier
  versions (`ct_format="json"`, `ring_modulus="prime"`, `key_shares="full"`)
  the client takes 31.1 ms, a partial decryption 47.0 ms and the round
  129.7 ms, at 222 B per element.
- The BLS12-381 pairing group has no Python implementation (both backends
  use the extension's), so the pairing scheme has no Python-backend time.
- The DDH, Damgård and Paillier schemes over 3072-bit integers take the same
  time on both backends: at 20 elements about 190 ms per client and about as
  long for the aggregator with `mcfe/ddh`, about 650 ms each with
  `mcfe/paillier`. The offline phase takes over nearly all of it: online, a
  client then needs 0.59 ms and 0.36 ms.

## SIFE FullySec Ring-LWE, packed (`sife/fullysec_ring_lwe`)

`benchmarks/run.py fullysec-packing`, native, one thread, times per
ciphertext:

| vectors | layout | vectors per ciphertext | encrypt | decrypt | raw size per vector |
| --- | --- | ---: | ---: | ---: | ---: |
| `eta = 1`, `X = 100`, `Y = 1` | elementwise | 1 | 103 ms | 64 ms | 1.15 MB |
| | packed | 4096 | 73 ms | 42 ms | 182 B |
| `eta = 10`, `X = Y = 50` | elementwise | 1 | 256 ms | 112 ms | 4.13 MB |
| | packed | 8192 | 330 ms | 123 ms | 494 B |

## Costs of the security defaults

- **Exact sampling.** FACCT replaces the rounded double-precision sampler for
  the Ring-LWE MIFE / MCFE family, the dense-LWE MCFE keys, SIFE FullySec and
  the ABDP15 public keys under `standard`. It is most of the MCFE client's
  15 ms, which the offline phase moves out of the round. Since 1.0.0 it
  branches on the values it draws only at its decisions, not on the values it
  returns (`docs/security.rst`, *Side channels*), which cost the clients of
  the Ring-LWE family about 6 to 10 % in a paired run of the 0.5 and 1.0 code
  on one machine.
- **ABDP15 at the reduction width `sigma'`.** Key generation of `sife/lwe` and
  `mife/lwe` under `standard` takes about twice as long as before (measured
  for 0.4.0 on an Apple M2 Max):
  - `sife/lwe`, `eta = 10`, `X = Y = 50`: `lwe_n` 1280, setup 8.3 s;
  - `sife/lwe`, `X = Y = 256`: `lwe_n` 1536, setup 17.2 s;
  - `mife/lwe` with 100 slots: `lwe_n` 1408, setup 47 s.

## Earlier measurements

Not measured again for 1.0.0. An Apple M2 Max (macOS, Python 3.13), one
thread, October 2026, version 0.4.0 or its integration branch, against v0.3.0
on the same machine:

| workload | v0.3.0 or Python path | 0.4.0 |
| --- | ---: | ---: |
| MCFE over Ring-LWE, 10^4 elements, JSON ciphertexts: client / aggregator | 197.5 / 280.0 ms | 18.2 / 7.5 ms |
| threshold MCFE, 10^4 elements, `s = 3`, `t = 3` (Shamir): key shares / partial decryption / aggregator | | 13.6 / 8.0 / 39.4 ms |
| dense-LWE MCFE, 200 elements: client / aggregator | 1021 / 1030 ms | 92.6 / 100.1 ms |
| DDH MCFE, per element: client / aggregator / ciphertext | 10.75 / 11.10 ms, 936 B (3072-bit group) | 0.069 / 0.139 ms, 75 B (`ddh_ristretto255`) |
| pairing schemes, one round of setup, keys, encryption and decryption: SGP / Quad / MCFE FH-Multi-IPE | 320 / 506 / 889 ms (charm MNT224) | 30 / 48 / 47 ms (BLS12-381) |

- With the defaults of the threshold MCFE a server's key share per round
  takes 0.89 MB at `t = 2` and 0.44 MB at `t = 3` (6.75 and 3.38 MB as whole
  key shares), plus the weight part once.
- The v0.3.0 pairing timings come from charm in the Docker image on the same
  Mac.

What runs natively, and what still runs in Python, is listed in the
docstring of `pyfe4ai.backend`.
