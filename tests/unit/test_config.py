import pytest
import yaml

from gatewaykit.config import load_config, parse_overrides

BASE = {
    "name": "t",
    "providers": {"a": {"impl": "fake"}, "b": {"impl": "fake"}},
    "models": {
        "small": {"targets": [{"provider": "a", "model": "a-1"}, {"provider": "b", "model": "b-1"}]}
    },
    "limits": {"keys": [{"tenant": "team-a", "key": "demo-a"}]},
    "pricing": {
        "as_of": "2026-12-21",
        "models": {"a-1": {"input_per_mtok": 1, "output_per_mtok": 2}},
    },
}


def write(tmp_path, data, name="c.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def test_load_and_override(tmp_path):
    cfg = load_config(write(tmp_path, BASE), parse_overrides(["resilience.max_retries=0"]))
    assert cfg.resilience.max_retries == 0
    assert [t.provider for t in cfg.models["small"].targets] == ["a", "b"]
    assert cfg.pricing.models["a-1"].output_per_mtok == 2


def test_extends_deep_merges(tmp_path):
    write(tmp_path, BASE, "base.yaml")
    child = write(tmp_path, {"extends": "base.yaml", "name": "child", "router_alias": "smart"})
    cfg = load_config(child)
    assert (cfg.name, cfg.router_alias, list(cfg.providers)) == ("child", "smart", ["a", "b"])


def test_unknown_provider_in_route_fails(tmp_path):
    bad = dict(BASE, models={"m": {"targets": [{"provider": "zzz", "model": "x"}]}})
    with pytest.raises(ValueError, match="unknown provider 'zzz'"):
        load_config(write(tmp_path, bad))


def test_pricing_from_file(tmp_path):
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(BASE["pricing"]))
    cfg = load_config(write(tmp_path, dict(BASE, pricing=str(tmp_path / "p.yaml"))))
    assert cfg.pricing.as_of == "2026-12-21"


def test_key_needs_exactly_one_source(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="exactly one"):
        load_config(write(tmp_path, dict(BASE, limits={"keys": [{"tenant": "x"}]})))
    monkeypatch.setenv("GK_TEST_KEY", "from-env")
    cfg = load_config(
        write(tmp_path, dict(BASE, limits={"keys": [{"tenant": "x", "key_env": "GK_TEST_KEY"}]}))
    )
    assert cfg.limits.keys[0].resolve() == "from-env"


def test_overrides_parse_yaml_scalars():
    assert parse_overrides(["a.b=1", "a.c=true", "d=x"]) == {"a": {"b": 1, "c": True}, "d": "x"}
    with pytest.raises(ValueError):
        parse_overrides(["oops"])


def test_changing_impl_replaces_the_stage_spec(tmp_path):
    base = dict(BASE, router={"impl": "rules", "cheap": "small", "strong": "small"})
    write(tmp_path, base, "base.yaml")
    child = write(
        tmp_path, {"extends": "base.yaml", "router": {"impl": "static", "model": "small"}}
    )
    assert load_config(child).router.params == {"model": "small"}
    same = write(tmp_path, {"extends": "base.yaml", "router": {"strong": "x"}}, "same.yaml")
    assert load_config(same).router.params == {"cheap": "small", "strong": "x"}
