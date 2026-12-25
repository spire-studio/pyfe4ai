"""The examples on real data (scikit-learn's bundled breast-cancer and digits data): each runs as a script in a fresh
interpreter, with a parameter cache of its own, exits with 0 without a warning (the scripts assert that every
decryption equals the computation in the clear), prints the lines that show what it is for, and leaves nothing in the
parameter cache (their key generators keep their records in temporary directories).

They need scikit-learn (skipped without it: it is not a dependency of the library) and the native extension: on the
Python backend they are much slower. The digits example runs on three images for the bounded-key network. The README
check runs everywhere.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pyfe4ai import backend

ROOT = Path(__file__).resolve().parents[2]

_NATIVE = backend.available() and os.environ.get("PYFE4AI_BACKEND", "auto") != "python"
_SKLEARN = importlib.util.find_spec("sklearn") is not None

ACC = r"\d\.\d{3}"
MS = r"\d+(\.\d)? ms"

#: The example, its arguments and its whole output, line by line (regular expressions).
EXAMPLES = {
    "ml_fl_training_breast_cancer.py": ([], [
        r"training rows per hospital: hospital_a 152, hospital_b 152, hospital_c 151",
        r"encrypted federated training, 200 rounds: test accuracy " + ACC,
        # the encryption changes the gradients by their rounding to 4 decimal places only
        r"the same rounds in the clear: test accuracy {}, same predictions on 114/114 test rows".format(ACC),
        r"scikit-learn on the pooled data: test accuracy " + ACC,
        r"per round: {} to encrypt per hospital, {} to decrypt the sum; ciphertext \d+ KB per hospital \(JSON\)"
        .format(MS, MS),
    ]),
    "ml_inference_breast_cancer.py": ([], [
        r"float model: test accuracy {} on 114 patients".format(ACC),
        r"inner-product FE \(sife/ring_lwe\): 114 patients in one ciphertext \(up to \d+\), \d+\.\d MB \(JSON\)",
        r"  the model owner gets a risk score per patient: accuracy {}, same predictions as the float model on "
        r"\d+/114 patients, largest score difference \d\.\d{{3}}".format(ACC),
        r"  {} to encrypt, {} to decrypt the batch".format(MS, MS),
        r"bounded-key FE \(bcfe/gc_ristretto255\): one ciphertext per patient, \d+ KB \(JSON\)",
        r"  the model owner gets the decision 0 / 1 only: accuracy {}, same predictions as the float model on "
        r"\d+/114 patients".format(ACC),
        r"  {} to encrypt, {} to decrypt per patient \(medians\)".format(MS, MS),
    ]),
    "ml_inference_digits.py": (["--mlp-images", "3"], [
        r"float models: logistic regression {}, MLP {} test accuracy on 360 images".format(ACC, ACC),
        r"inner-product FE \(sife/ring_lwe\), 10 keys: 360 images in one ciphertext, \d+\.\d MB \(JSON\)",
        r"  the server gets 10 class scores per image: accuracy {}, same predictions as the float model on "
        r"\d+/360 images".format(ACC),
        r"  {} to encrypt the batch, {} to decrypt it with the 10 keys".format(MS, MS),
        r"bounded-key FE \(bcfe/gc_ristretto255\), MLP 64-16-10: one ciphertext per image, \d+\.\d MB \(JSON\)",
        r"  the server gets the digit only: [0-3]/3 of the first 3 test images right, same predictions as the "
        r"float network on [0-3]/3",
        r"  {} to encrypt, {} to decrypt per image \(medians\)".format(MS, MS),
    ]),
}


@pytest.mark.skipif(not _NATIVE, reason="needs the native extension (much slower on the Python backend)")
@pytest.mark.skipif(not _SKLEARN, reason="needs scikit-learn (not a dependency of the library)")
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_the_example_runs_and_shows_what_it_is_for(name, tmp_path):
    args, expected = EXAMPLES[name]
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, str(ROOT / "examples" / name), *args], capture_output=True, text=True,
                         env=env, cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""                     # no warning: neither the library's nor scikit-learn's
    lines = res.stdout.splitlines()
    assert len(lines) == len(expected), res.stdout
    for line, pattern in zip(lines, expected):
        assert re.fullmatch(pattern, line), (pattern, line)
    # the key generators' records live in temporary directories, not in the user's parameter cache
    assert not (tmp_path / "cache" / "authority").exists()


def test_the_examples_are_listed_in_the_readme():
    readme = (ROOT / "examples" / "README.md").read_text("utf-8")
    section = readme.split("## ML / Privacy-Preserving AI", 1)[1].split("\n## ", 1)[0]
    for name in EXAMPLES:
        assert "`{}`".format(name) in section
