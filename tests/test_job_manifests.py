from pathlib import Path

import pytest

from reliable_adc.config import load_config
from reliable_adc.splits import SCHEMES

ROOT = Path(__file__).resolve().parents[1]
# Wafer-map CNN manifests (m1_*, m2_*); A+ manifests (a1_*) are checked in their own tests.
MANIFESTS = sorted((ROOT / "jobs" / "myriad" / "manifests").glob("m*.txt"))
LOSSES = ("ce", "weighted_ce", "focal", "logit_adjusted")


def _lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.name)
def test_manifest_lines_resolve_to_valid_unique_runs(manifest: Path):
    names = []
    for line in _lines(manifest):
        cfg = load_config(ROOT / "configs" / "cnn" / "base.yaml", line.split())
        assert cfg["split"]["scheme"] in SCHEMES
        assert cfg["loss"]["name"] in LOSSES
        assert cfg["split"]["fold"] < (1 if cfg["split"]["scheme"] == "official" else 5)
        s = cfg["split"]
        default = f"{s['scheme']}_f{s['fold']}_{cfg['loss']['name']}_s{cfg['seed']}"
        names.append(cfg["output"]["name"] or default)
    assert len(names) == len(set(names)), "two manifest lines would write the same run directory"
