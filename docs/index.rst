.. _pyfe4ai-python-functional-encryption-for-ai:

PyFE4AI documentation
=====================

.. container:: fe-lead

   **PyFE4AI** is a Python library of functional encryption for trustworthy
   AI. In functional encryption (FE), the holder of a key learns one function
   of the encrypted data, such as a weighted sum or a model's score, and the
   scheme is designed to reveal nothing else about the data.

.. raw:: html

   <figure class="fe-hero" role="img" aria-label="Decrypting the encryption of x with the key for a function f gives f of x. Inner products: x = (2, 1, 3) with the key for y = (4, 5, 6) gives 31. Quadratic functions: x = (1, 2) and y = (3, 1) with the key for F = diag(1, 2) gives 7. Boolean circuits (experimental): x = (5, 1, 2, 0) with the key for w = (3, -2, 1, -4) and b = 10 of the public circuit [w x + b >= 0] gives 1.">
     <p class="fe-main">Dec(<i>sk</i><sub><i>f</i></sub>, Enc(<i>x</i>)) = <span class="fe-fx"><i>f</i>(<i>x</i>)</span></p>
     <div class="fe-fns">
       <div class="fe-fn">
         <span class="fe-fn-name">Inner products</span>
         <span class="fe-fn-f">&#x27E8;<i>x</i>, <i>y</i>&#x27E9;</span>
         <span class="fe-fn-ex"><span><i>x</i> = (2, 1, 3)</span><span>key for <i>y</i> = (4, 5, 6)</span></span>
         <span class="fe-fn-out">31</span>
       </div>
       <div class="fe-fn">
         <span class="fe-fn-name">Quadratic functions</span>
         <span class="fe-fn-f"><i>x</i><sup>&#x22A4;</sup><i>F</i><i>y</i></span>
         <span class="fe-fn-ex"><span><i>x</i> = (1, 2), <i>y</i> = (3, 1)</span><span>key for <i>F</i> = diag(1, 2)</span></span>
         <span class="fe-fn-out">7</span>
       </div>
       <div class="fe-fn">
         <span class="fe-fn-name">Boolean circuits <em class="fe-tag">experimental</em></span>
         <span class="fe-fn-f"><i>C</i>(<i>w</i>, <i>x</i>)</span>
         <span class="fe-fn-ex"><span><i>x</i> = (5, 1, 2, 0)</span><span>key for <i>w</i> = (3, &minus;2, 1, &minus;4), <i>b</i> = 10</span><span><i>C</i>(<i>w</i>, <i>x</i>) = [<i>w</i>&middot;<i>x</i> + <i>b</i> &ge; 0]</span></span>
         <span class="fe-fn-out">1</span>
       </div>
     </div>
   </figure>

.. container:: fe-hero-note

   The inner product is the first example of :doc:`quickstart`, the circuit
   the first of :doc:`BCFE <api/bcfe>`; :doc:`choosing` says which scheme
   computes what.

The library has |n_schemes| schemes: inner products of one party's vector or
of many clients' vectors, with decentralized, threshold, function-hiding,
attribute-based and identity-based variants; quadratic functions; and boolean
circuits for a bounded number of keys. They rest on DDH, DCR, LWE, Ring-LWE
and pairing assumptions. Every scheme is built from its id with
:func:`pyfe4ai.create("family/variant", config) <pyfe4ai.core.registry.create>`,
and an optional Rust extension runs the hot paths.

.. warning::

   PyFE4AI is a research library and has **not been externally audited**. The
   default parameters are toy values and **not secure**, and nothing is
   guaranteed to be constant-time. Read `Before you rely on a scheme`_ first.

Where to start
--------------

.. list-table::
   :widths: 55 45

   * - Install the library and its Rust extension
     - :doc:`install`
   * - Encrypt, issue a key and decrypt for the first time
     - :doc:`quickstart`
   * - Find the scheme for a task, by who encrypts and who decrypts
     - :doc:`choosing`
   * - Sum the gradients or statistics of many clients
     - :doc:`threshold_ml`
   * - Run a model on encrypted inputs
     - :doc:`api/ml`
   * - See what is protected, against whom, and what is not
     - :doc:`threat_model`
   * - Move code or keys from 0.3, 0.4 or 0.5
     - :doc:`upgrading`

.. _security-status:

Before you rely on a scheme
---------------------------

* **Check its review status.** Of the |n_schemes| schemes, |n_reviewed| are
  *reviewed*, |n_experimental| *experimental*, |n_unreviewed| *unreviewed* and
  |n_known_insecure| *known-insecure*.
  ``pyfe4ai.get_scheme_status("family/variant")`` returns a scheme's entry;
  :ref:`review-status` says what each status means and :doc:`security` why a
  scheme has it. For the
  known-insecure ones, |refused_insecure|, a privacy defect of the published
  construction is known; the authors were notified on 2026-12-21.
* **Set** ``security_profile="standard"``. The default, ``"toy"``, is **not
  secure**. ``"standard"`` aims at 128-bit security, except that the
  pairing-based schemes stay at about 120 to 126 bits (BLS12-381, with a
  ``FESecurityWarning``). It refuses |n_refused| schemes: the two
  known-insecure ones and |n_refused_size| that have no parameter set both
  secure and usable (:ref:`security-profiles`).
* **Know who is trusted.** The key authority always is. The decryption servers
  of the threshold schemes are honest-but-curious: one deviating server can
  change the result unnoticed (:doc:`threat_model`).
* **Keep the ML adapter to experiments.** ``FESchemeWrapper`` runs the key
  generator and holds the master key, so it is a single trust domain.
* **Report a vulnerability privately**, not in a public issue (`SECURITY.md
  <https://github.com/spire-studio/pyfe4ai/blob/main/SECURITY.md#reporting-a-vulnerability>`__).
  To cite PyFE4AI, see the README's `Citing
  <https://github.com/spire-studio/pyfe4ai#citing>`__ section.

.. _contents:

All pages
---------

.. container:: fe-pages

   .. toctree::
      :maxdepth: 1
      :caption: Getting started

      install
      quickstart
      choosing

   .. toctree::
      :maxdepth: 1
      :caption: Guides

      threshold_ml
      environment
      threading

   .. toctree::
      :maxdepth: 1
      :caption: Security

      security
      threat_model
      audit

   .. toctree::
      :maxdepth: 1
      :caption: Versions

      upgrading
      compatibility
      deprecations

   .. toctree::
      :maxdepth: 1
      :caption: Reference

      api/index
      configuration
      glossary

.. _indices-and-tables:

Look a name up in the :ref:`index <genindex>` or the
:ref:`list of modules <modindex>`. The project also has a
`homepage <https://spire-studio.github.io/pyfe4ai/>`_, the
`source code <https://github.com/spire-studio/pyfe4ai>`_, an
`issue tracker <https://github.com/spire-studio/pyfe4ai/issues>`_ and a
`changelog <https://github.com/spire-studio/pyfe4ai/blob/main/CHANGELOG.md>`_.
