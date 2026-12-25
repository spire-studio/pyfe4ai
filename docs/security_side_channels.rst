.. _side-channel-measurements:

Side-channel measurements
=========================

How the timing of the native core was checked, with every number. The verdicts,
and the list of what was not checked, are in :ref:`side-channels` on
:doc:`security`. In short: nothing in PyFE4AI is guaranteed to be constant-time.

For the lattice kernels of the native core (``rust/core``) and the garbling
and label KEM of ``bcfe/gc_ristretto255``, the paths below were checked
before 1.0 in two ways:

* by reading the release build's code for branches on secret values,
  secret-indexed memory accesses and instructions whose latency depends on
  their operands (for the signed reduction also its inlined assembly after
  link-time optimisation);
* by statistical timing tests in the style of dudect (Reparaz, Balasch and
  Verbauwhede, DATE 2017; the targets of ``rust/core/examples/ct_dudect/main.rs``):
  fixed against random secret inputs, Welch's t-test, judged by the effect
  size against a constant-time control (SHAKE-256, whose two classes differ
  by +0.0034 % [+0.0005, +0.0063] at 8·10^7 batches on the code of the
  release, -0.0012 % [-0.0037, +0.0014] in an earlier run), on an Apple M4
  Max with nothing else timed. The numbers below were measured on the code of
  an earlier build of 1.0.0 (the runs before it gave the same verdicts), those of the NTT, the signed reductions, the flooding noise
  and the Ring-LWE encryption after their code changed in December 2026. The same targets were run again in December 2026 on an
  x86-64 server (Intel Xeon Silver 4410Y, Ubuntu 22.04, the code compiled by
  rustc for x86-64), one physical core per job; the verdicts agree with the M4
  Max except for the NTT of the earlier build (see its row) and the
  arbitrary-centre Gaussian, which was within the control there. In the
  *seeded* design both classes run the same
  code, which draws the secret from a seed into the same buffer, the fixed
  class reusing one seed; in the *scalar* design the secret is one value.
  An earlier design, which copied the inputs of the two classes from two
  buffers, gave a false signal for the signed reduction, and a first version
  of the replay test of the exact Gaussian sampler did the same; no number
  below for the current code rests on either (the old sampler's is marked).

Except for the arbitrary-centre Gaussian of the lattice trapdoor samplers
(toy parameters only; see its row), no difference in mean time that depends
on the secret values beyond the control's was found within the measured sample sizes, which is evidence for
these paths on this machine and compiler, not a guarantee. Without the
processor's data-independent-timing mode, the shape of the time distribution
of the garbling (``bcfe/gc_ristretto255``) depended on its seed, which is the
secret, while its means stayed within the control; the mechanism was not
found. Since 1.0 the native garbling sets that mode for its thread and puts
the previous value back afterwards (``DIT``, on aarch64 processors that have
it, as the Rust standard library detects it on macOS and Linux: Apple silicon
and other ARMv8.4 processors), and with it the same tests on the Apple M4 Max
were clean (see *Cropped tests* below). Only the garbling runs with it: not
the label encryption of a slot (on the worker threads), not the evaluation
and not the Python backend. DIT does not make branches or memory accesses
constant-time, and on other processors, x86-64 among them, the garbling runs
without such a mode. The assembly was read on aarch64 and, for the release
build, on x86-64 (rustc's own output, December 2026). The masks of the exact
Gaussian sampler and, since 1.0, the signed reduction and the conditional
subtractions of the NTT, of the modular addition, subtraction and Montgomery
product, and of the RNS residues and their CRT rest on an optimisation barrier
that holds on x86-64 and aarch64 (elsewhere a weaker one). So, since 1.0, do
the comparisons with ``q`` of the values of a key share read in the binary
format and of the draws of the Shamir and replicated sharings.

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Path
     - Design, batches
     - Result
   * - reduction of signed values (noise, randomness, plaintext) mod ``q``,
       64-bit words
     - seeded, 8·10^7 batches of 4096 reductions
     - within the control on both machines (Apple M4 Max: -0.0075 %
       [-0.0206, +0.0056]; x86-64: +0.0023 % [-0.0039, +0.0086]). Since 1.0
       there is no branch and no division on the value for any word size
       (before, a division for values of at least ``q``, which noise never
       reaches)
   * - the same with 256-bit words (``q`` of more than 125 bits, or of three
       or four RNS primes, the default of ``mcfe/ring_lwe_threshold``), a
       200-bit ``q``
     - seeded, 1024 reductions, 10^7 batches (x86-64: 2·10^7): a fixed draw
       of signed values, random non-negative values, and zeros, each against
       random signed values
     - within the control: -0.036 % [-0.088, +0.017] (two more fixed draws
       +0.027 % and +0.021 %), +0.012 % [-0.037, +0.060] and
       -0.0021 % [-0.0515, +0.0473] on the M4 Max, -0.0026 %
       [-0.016, +0.011], -0.0079 % [-0.020, +0.005] and +0.0036 % [-0.011,
       +0.018] on x86-64.
       In 0.4.0 to 0.5.0 this reduction branched on the sign and on zero: a
       fixed draw took 61 % less time than random ones on the M4 Max and 20
       to 25 % less on x86-64, non-negative values 71 % and 79 % less
   * - the uniform flooding noise of a partial decryption
       (``mcfe/ring_lwe_threshold``), 1024 values of 150 bits mod a 200-bit
       ``q``, the server's noise key secret
     - seeded, 3·10^6 batches (x86-64: 6·10^5)
     - within the control (+0.011 % [-0.021, +0.043], two more fixed keys
       -0.005 % and +0.041 %, t 2.4; x86-64: +0.021 % [-0.043, +0.084]).
       In 0.4.0 to 0.5.0 a branch compared the noise with its offset: the
       noise of a fixed key took 4.7 % less time on the M4 Max; on x86-64
       the means differed by at most 0.2 %, but the cropped tests flagged
       all four fixed keys
   * - comparisons of 256-bit words with a 200-bit ``q``: reading 1024 values
       of a key share in the binary format, and the rejection step that draws
       the coefficients of a Shamir sharing and the pieces of a replicated one
     - seeded, 10^7 batches (the rejection step 5·10^6; x86-64: 2·10^7): a
       fixed draw, and values that all share the top limbs of ``q``, each
       against random values below ``q`` (half of them sharing those limbs)
     - no test flagged on either machine. Apple M4 Max: reading +0.0078 %
       [-0.046, +0.062] (fixed) and -0.0047 % [-0.094, +0.085] (top), the
       rejection step -0.044 % [-0.093, +0.005] and -0.020 % [-0.070,
       +0.030]; x86-64: reading -0.0014 % [-0.0062, +0.0033] and -0.0042 %
       [-0.0090, +0.0005], the rejection step with the top values -0.0065 %
       [-0.0165, +0.0034]. With a fixed draw the rejection step on x86-64
       gave +0.014 % (t 2.5) and, for three more draws, +0.004 to +0.006 %
       (t below 1): together +0.0076 % [+0.0016, +0.0136], about 1.4 ns for
       1024 draws, which the tests do not flag but do not rule out either.
       In 0.4.0 to 0.5.0 both compared limb by limb and stopped at
       the first limb that differed, so their branches followed the top limbs
       of the values: on the M4 Max values sharing the top limbs of ``q`` took
       60 % less time to read than random ones and 44 % less in the rejection
       step, a fixed draw 41 % and 28 % less (x86-64: 27 % and 14 %, a fixed
       draw 29 % and 1.1 %)
   * - Montgomery products (64-bit words), by a secret factor
     - scalar, 4·10^7 batches of 4096
     - within the control (+0.0022 % [-0.0003, +0.0048])
   * - forward and inverse NTT (``n = 1024``, 60-bit ``q``)
     - seeded, 3·10^7 each
     - within the control on both machines, forward and inverse (x86-64:
       -0.0013 % [-0.0110, +0.0084] and -0.0029 % [-0.0118, +0.0060]; Apple M4
       Max: +0.016 % [-0.003, +0.035] and +0.012 % [-0.007, +0.031]). In an
       earlier build of 1.0.0 the conditional subtractions compiled to branches on
       x86-64, and there a fixed polynomial took 23.5 % less time than random
       ones (t ≈ -15 800); on the M4 Max, where they compiled to conditional
       selects, the forward NTT was within the control then too (+0.0023 %
       [-0.0027, +0.0073]; a first run gave +0.0034 % with a cropped t of 28,
       see below). They are now masks behind the optimisation barrier; this
       costs the M4 Max 4 to 9 % on the NTT and makes the NTT on x86-64 about
       26 % faster (60-bit ``q``), where the branches had been mispredicted
   * - the MCFE Ring-LWE encryption of 4096 elements (four chunks), the
       plaintext secret
     - seeded, 8·10^5
     - within the control (0.0000 % [-0.0165, +0.0165]; an earlier build,
       before the changes above, +0.0026 % [-0.0022, +0.0074])
   * - Shamir sharing of 256 secrets, ``t = 3``
     - seeded, 5·10^7
     - within the control (+0.0012 % [-0.0013, +0.0037])
   * - the half-gates garbling of ``bcfe/gc_ristretto255`` (data bits
       hardwired), the garbler's data bits secret; the same with the garbling
       seed (offset and labels) secret
     - seeded, 8·10^6 each
     - with DIT, which the garbling sets since 1.0: within the control (data
       bits -0.0018 % [-0.0082, +0.0046]; seed -0.0046 % [-0.0117, +0.0026]),
       the cropped tests clean (at most 1.64). Without DIT the means were
       within the control too (-0.0005 % and -0.0048 %), but with the seed
       secret the shape of the time distribution depended on the seed (see
       *Cropped tests* below)
   * - the label KEM of ``bcfe/gc_ristretto255`` in the native extension
       (``rust/native``), timed from Python by ``tools/ct_bcfe.py``: the table
       of a new slot chosen by ``w`` (with the authority's keys, and with the
       holder's), the fused encryption (garbling and label encryption) with
       ``x`` secret, and the decryption with the holder's slot (``w`` and its
       scalars) secret
     - one call per measurement, fixed against random, each with an A/A twin;
       1.5 to 2·10^5 calls (the encryption 10^5)
     - within the twins: the largest difference -0.015 % [-0.036, +0.007]
       (the decryption, whose A/A twin gave -0.015 % too); the encryption,
       measured again with the garbling's DIT, -0.0093 % [-0.0290, +0.0103]
       (its twin +0.0162 % [-0.0049, +0.0374]); a call takes 0.23 to
       1.06 ms, so the resolution is coarser than the core's harness (about
       25 to 110 ns)
   * - the arbitrary-centre Gaussian of the lattice trapdoor samplers
       (``gauss_center``; ``sife/ib_lwe``, toy only): one accepted trial per
       sample, 1024 samples per batch, the draws scripted (code of November
       2026)
     - fixed against random, 6·10^6 batches; variants (only the centres
       random, only the draws random, a fixed list of 1024 jobs) 4·10^6; a
       bench of the time per sample value with fresh draws and centres,
       3·10^5 batches per value
     - **not within the control.** The centre does not change the time
       (centres alone: -0.0005 %). The drawn values do: with fresh draws, a
       sample with ``z0 = 0`` takes about 5 ns less per 1024 samples
       (0.006 %) than the others; a batch that repeats one draw differs from
       fresh draws by 0.27 % to 0.29 % (either sign, with DIT too), and a
       fixed list of 1024 draws by 0.09 %, so the large differences follow the
       repetition of the draws rather than their values. The release assembly
       has no branch, memory access or division on secret values; the cause
       was not found. MP12 SamplePre (``mp12``) has no division or branch on
       secrets since November 2026 and was not timed separately. On the
       x86-64 server the fixed-against-random test was within the control
       (-0.0042 %, t -1.2)
   * - the exact Gaussian sampler (FACCT, ``sigma = 1000``), 1024 values, the
       random bits secret; the default sampler of the noise of the lattice
       MIFE and MCFE schemes. Since 1.0 its acceptance test and exponential
       have no branch on the values drawn and read their table whole (the
       samples are those of 0.4.0 to 0.5.0, bit for bit)
     - replayed, 5·10^5 to 10^6 batches: one seed's decisions held (which
       draws of ``y`` are repeated, which candidates rejected, which ``-0``
       drawn again), the values drawn anew within them (the sampler run on a
       scripted bit source; the library's instances share its code); seeded,
       2·10^5 to 6·10^5
     - **no difference by the values**: a fixed set of values against fresh
       ones with the same decisions differs by +0.0040 % [-0.0013, +0.0093]
       (10^6 batches; A/A -0.0031 % [-0.0084, +0.0021]), four more fixed sets
       by -0.0054 % to +0.0038 %, every interval containing 0 (6·10^5 batches
       each, on the same code before the version change); a first run of one
       of those gave +0.0068 % [-0.0014, +0.0151] with a cropped t of 8.05,
       which its rerun did not reproduce (3.55). The code of 0.4.0 to 0.5.0 differs by about
       -4 % (an output with ``y = 0`` skipped the acceptance test, and the
       exponential started from a floating-point estimate with correction
       loops; measured with the first version of the test below, whose
       artefact was at most about 0.5 %). The time follows the number of
       candidates and of draws of ``y`` (a fixed seed differs from random ones
       by +1.39 %, by its own number of candidates; -2.65 % for another seed
       on the code of 0.4.0 to 0.5.0), which do not depend on the values
       returned, and the order
       of the decisions: seeds with the same counts still differ by a few
       hundred nanoseconds per 1024 samples (-0.013 %, +0.011 %, +0.014 % and
       -0.027 % for four sets of seeds of one shape, t = 2.6 to 4.9; +0.022 %
       and -0.039 % between two single seeds), as before 1.0. Those tests
       change the
       order of the decisions with the values and cannot tell the two
       apart; the order does not depend on the values returned either. A
       real sample's own values against values drawn from the sampler's
       conditional distributions within its decisions: +0.0033 % [-0.0046,
       +0.0113] and +0.0011 % [-0.0064, +0.0086] (two seeds; -0.0052 % for its
       A/A in an earlier run). (A first version of this test let the two classes copy
       their values from different buffers, which left different lines in the
       cache and gave up to 0.5 %, also between identical values; the numbers
       above for the current code come from the corrected version, in which
       both classes prepare the same cache state.)
   * - the exact Gaussian sampler of wide widths (``facct_wide.rs``, ``k``
       of 199 bits as for the ``standard`` tMCFE, 256 values), since 1.0 as
       above (comparisons with ``k`` and tests for zero read every word)
     - seeds of one shape (as many candidates, draws of ``y`` and signs),
       1.2·10^6
     - -0.0104 % [-0.0183, -0.0026] (t -2.6, within the control by effect
       size) and -0.0005 % [-0.0089, +0.0079] in an earlier run; the code of
       0.4.0 to 0.5.0: +0.044 % [+0.037, +0.052]. Like the narrow seeds of one
       shape, this test changes the order of the decisions with the values and
       cannot tell them apart; its cropped tests differ (16.6 and 28), as
       between narrow seeds of one shape. The rest rests on the assembly (the
       branches left are the public parameters, the redraws and the deferral
       to the exact threshold)

*Cropped tests.* Besides the means, the harness compares the two classes'
times below several percentiles (as dudect does), which catches a difference
in the shape of the distributions. Some runs flagged them while their means
stayed within the control. The control itself did so on the M4 Max, in nine
of 15 runs since November 2026 (5.3 to 19.8; its means at most 0.03 % apart,
t at most 2.4), and in none of four on the x86-64 server. It still copies the
inputs of its classes from two buffers, the design that gave the false
signals above; the seeded tests of the signed reductions and the flooding
noise, run on the M4 Max together with it, stayed clean (at most 3.4). The
cause was not isolated, so a cropped flag in a test of that design does not
show a leak by itself. The wide sampler's seeds of one shape flag in both
runs (16.6 and 28, growing with the number of batches): that comes from the
method, which compares one seed's order of decisions with other seeds' (see
its row). A first run of the forward NTT flagged (28); its rerun on the same
code gave 0.55, and six more runs with three other fixed seeds, two runs each,
were all clean (at most 2.6): the flag did not recur with three other fixed
inputs (that run's own was not recorded), so it more likely came from that
run. The garbling with the seed secret, without DIT (as before 1.0), flagged
in a run on an earlier build of 1.0.0 (11), and in four of six more
runs with three fixed seeds, two runs each: two seeds in one of their two runs
each (7.8 and 13.0), the third in both (18.5 and 14.9). Two more designs
separate the secret from the method: with fresh seeds in both classes (an A/A
test) the cropped tests were clean in three runs (0.14, 1.78 and 1.21); with
two different fixed seeds against each other (both classes repeat a fixed
input, so only the seeds differ) they flagged in three runs (11.2, 18.1 and
19.5), in a rerun of the same three pairs on the same machine 2.5, 15.0 and
17.7, and on the release code without the garbling's DIT (``GARBLE_DIT=0``)
13.6, 19.8 and 18.5: eight of nine runs flagged. So without DIT the shape of
the garbling's time distribution depends on the seed, which is the secret.
Every mean stayed within the control (at most about 5.2 ns of about 49 µs).
Read in the code, the mask selections and SHAKE neither branch nor index
memory on secret data. On the same machine (Apple M4 Max) with the
processor's data-independent-timing mode (DIT) set, each of the same three
pairs was clean in three runs (nine in all): with DIT set by the timing harness (0.89, 1.51 and 1.12;
one of these runs was noisier and says less) and twice with DIT set by the
garbling itself, as since 1.0 (1.58, 0.82 and 0.92; and on the release code,
taking turns with the runs without it, 1.67, 2.19 and 1.69); the A/A test
with DIT was clean too (0.54 and 1.64). With DIT the garbling takes about 8 to
9 % longer there (53.4 µs against 49.4 µs on the release code), the
encryption of a ``bcfe`` slot 1.6 to 2.5 % longer. The flags did not follow
the labels' Hamming weight: of three pairs far apart in weight one flagged, of
three pairs of equal weight two did. This suggests data-dependent behaviour of
the processor that DIT turns off rather than a secret-dependent branch or
memory access in the code; which behaviour it is was not identified. On an
Apple M2 Max, in two runs of each setting, the same three pairs were clean
without DIT (1.86, 1.11 and 0.63; 1.24, 1.69 and 1.77), and DIT did not change
the garbling's time there; with DIT two of the six flagged (4.97 and 7.25),
and the other four gave 1.41 to 2.49. That machine was in use while these
ran, unlike the M4 Max, so the two flags may come from other work; this was
not checked. On the x86-64 server, which offers user code no such mode, the
three pairs ran twice each (the two settings of ``GARBLE_DIT`` run the same
code there): one pair flagged in both runs (14.9 and 12.9), the other two
were clean; the means stayed within the control. Three runs per setting on
one machine and two on each of the others are little, and other processors
may differ. Whether the dependence could be
exploited was not evaluated.
