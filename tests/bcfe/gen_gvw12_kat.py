"""Write the known answers of the stateless bounded-collusion schemes (``tests/bcfe/kat/gvw12_kat.json``).

    python tests/bcfe/gen_gvw12_kat.py

The cases are ``KAT_CASES`` of ``tests/bcfe/test_gvw12.py``: a fixed master seed, PRF key and setup nonce, a fixed
key, and a ciphertext from a fixed SHAKE-256 stream; recorded are the pp digest, SHA-256 digests of the key and the
ciphertext as canonical JSON, and the decryption.
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tests.bcfe.test_gvw12 import KAT, generate_kat  # noqa: E402

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        data = generate_kat(Path(tmp))
    KAT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print("wrote", KAT)
