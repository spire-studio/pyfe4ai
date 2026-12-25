"""mcfe/ab_uipfe_pairing: an input value does not reach an error message."""

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import MCFEABUIPFEPairing, MCFEABUIPFEPairingKeyGenerator

pytestmark = pytest.mark.usefixtures("own_parameter_cache")

SECRET = 123457          # beyond bound_x = 100, and distinctive in a message


@pytest.fixture
def client(own_parameter_cache):
    kg = MCFEABUIPFEPairingKeyGenerator({"n": 2, "bound_x": 100, "bound_y": 10, "pairing_group_param": GROUP})
    kg.setup()
    return MCFEABUIPFEPairing({"id": "nid_0", "keys": {"pp": kg.get_public_parameters(),
                                                        "sk": kg.get_private_keys("nid_0")}})


def test_encrypt_does_not_quote_an_out_of_bound_value(client):
    # the scalar path (int_vector) keeps the value out: the reference behaviour
    with pytest.raises(FEValidationError) as err:
        client.encrypt([1, SECRET], "L", attributes=["at:a"])
    assert str(SECRET) not in str(err.value)


def test_encrypt_lst_ndarray_does_not_quote_an_out_of_bound_value(client):
    with pytest.raises(FEValidationError) as err:
        client.encrypt_lst_ndarray([np.array([1, SECRET])], "L", attributes=["at:a"])
    assert str(SECRET) not in str(err.value)


def test_encrypt_lst_ndarray_does_not_quote_a_negative_out_of_bound_value(client):
    with pytest.raises(FEValidationError) as err:
        client.encrypt_lst_ndarray([np.array([[-SECRET]])], "L", attributes=["at:a"])
    assert str(SECRET) not in str(err.value)
