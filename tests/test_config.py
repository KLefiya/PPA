from pathlib import Path

import pytest

from reliable_adc.config import apply_overrides, config_hash, deep_merge, load_config, save_config


def test_deep_merge_is_recursive_and_pure():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    merged = deep_merge(base, {"b": {"c": 20}, "e": 5})
    assert merged == {"a": 1, "b": {"c": 20, "d": 3}, "e": 5}
    assert base == {"a": 1, "b": {"c": 2, "d": 3}}


def test_overrides_are_parsed_as_yaml():
    cfg = apply_overrides({"train": {"lr": 0.1}}, ["train.lr=3e-4", "model.pretrained=false"])
    assert cfg["train"]["lr"] == pytest.approx(3e-4)
    assert cfg["model"]["pretrained"] is False


@pytest.mark.parametrize("bad", ["no_equals", "a..b=1"])
def test_bad_overrides_raise(bad):
    with pytest.raises(ValueError):
        apply_overrides({}, [bad])


def test_override_through_scalar_raises():
    with pytest.raises(ValueError, match="not a mapping"):
        apply_overrides({"a": 1}, ["a.b=2"])


def test_base_inheritance(tmp_path: Path):
    (tmp_path / "base.yaml").write_text("data: {size: 64}\ntrain: {epochs: 10, lr: 0.1}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\ntrain: {epochs: 30}\n")
    cfg = load_config(tmp_path / "child.yaml", ["data.size=32"])
    assert cfg == {"data": {"size": 32}, "train": {"epochs": 30, "lr": 0.1}}


def test_hash_is_order_independent_and_roundtrips(tmp_path: Path):
    a = {"x": 1, "y": {"z": [1, 2]}}
    b = {"y": {"z": [1, 2]}, "x": 1}
    assert config_hash(a) == config_hash(b)
    save_config(a, tmp_path / "run" / "config.yaml")
    assert load_config(tmp_path / "run" / "config.yaml") == a


def test_string_overrides_stay_strings():
    cfg = apply_overrides({}, ["data.resize=pad", "name=run-1"])
    assert cfg == {"data": {"resize": "pad"}, "name": "run-1"}


@pytest.mark.parametrize("raw", ['"3e-4"', "'00123'", "!!str 1e-3"])
def test_explicit_strings_are_not_coerced_to_float(raw):
    cfg = apply_overrides({}, [f"name={raw}"])
    assert isinstance(cfg["name"], str)


def test_plain_scientific_notation_becomes_float():
    assert apply_overrides({}, ["lr=1e-3"])["lr"] == pytest.approx(1e-3)
