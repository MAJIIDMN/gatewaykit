import pytest
from pydantic import BaseModel

from gatewaykit.core.registry import Registry, StageSpec


class Params(BaseModel):
    size: int = 1


def make_registry() -> Registry:
    reg: Registry = Registry("thing")

    @reg.register("box", Params)
    def box(params: Params, **deps):
        """A box."""
        return ("box", params.size, deps)

    return reg


def test_create_validates_params_and_passes_deps():
    reg = make_registry()
    assert reg.create({"impl": "box", "size": 3}, owner="me") == ("box", 3, {"owner": "me"})
    assert reg.describe("box") == "A box."


def test_unknown_impl_and_params_are_rejected():
    reg = make_registry()
    with pytest.raises(KeyError, match="Unknown thing 'nope'"):
        reg.create(StageSpec(impl="nope"))
    with pytest.raises(ValueError, match="unknown params"):
        reg.create({"impl": "box", "colour": "red"})


def test_duplicate_registration_fails():
    reg = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register("box")(lambda p: None)
