"""Full forwards after the same strict loads used by the training/sampling CLIs."""
from dataclasses import replace
from io import BytesIO
import pickle

import pytest
import torch

from pixelmini.config import ModelConfig
from pixelmini.model import MiniPixelUMM
from pixelmini.train import EMA


def _inputs():
    generator = torch.Generator().manual_seed(201)
    return (torch.randn(1, 5, 32, generator=generator),
            torch.tensor([[False, True, False, True, True]]),
            torch.tensor([[[2, 0, 0], [2, 0, 1], [3, 2, 1], [4, 3, 2], [4, 3, 1]]]),
            torch.ones(5, 5, dtype=torch.bool))


@pytest.mark.parametrize("container", ["old_flat", "old_cloud", "axis_dict", "legacy_ema", "axis_ema"])
def test_strict_checkpoint_replays_layout_through_sdpa(container):
    torch.manual_seed(77)
    legacy = container in {"old_flat", "old_cloud", "legacy_ema"}
    source = MiniPixelUMM(replace(ModelConfig.toy(), legacy_rope=legacy)).eval()
    args = _inputs()
    with torch.no_grad():
        expected = source(*args)
    if container.endswith("ema"):
        ema = EMA(source, 0.9999)
        ema.update(source)
        states = ema.shadow
    else:
        states = dict(source.state_dict())
    if container.startswith("old_"):
        states.pop("_rope_layout_version")
    out = BytesIO()
    torch.save({"model": states, "step": 10} if container == "old_cloud" else states, out)
    out.seek(0)
    loaded = torch.load(out, weights_only=True)
    if container == "old_cloud":
        loaded = loaded["model"]
    model = MiniPixelUMM(ModelConfig.toy()).eval()
    model.load_state_dict(loaded, strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(*args), expected)
    assert model.rope.legacy is legacy
    assert model.state_dict()["_rope_layout_version"].item() == float(not legacy)
    if container == "old_flat":
        assert "_rope_layout_version" not in loaded
    # Re-saving a converted old checkpoint must retain its effective layout.
    replay = MiniPixelUMM(ModelConfig.toy())
    replay.load_state_dict(dict(model.state_dict()), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(replay(*args), expected)


def test_explicit_override_and_partial_parameter_load():
    torch.manual_seed(39)
    legacy = MiniPixelUMM(replace(ModelConfig.toy(), legacy_rope=True))
    state = dict(legacy.state_dict())
    modern = MiniPixelUMM(replace(ModelConfig.toy(), legacy_rope=False))
    modern.load_state_dict(state)
    assert not modern.rope.legacy
    assert modern.state_dict()["_rope_layout_version"].item() == 1.
    with torch.no_grad():
        assert not torch.allclose(legacy(*_inputs()), modern(*_inputs()))
    reloaded = MiniPixelUMM(ModelConfig.toy())
    reloaded.load_state_dict({"embed.weight": state["embed.weight"]}, strict=False)
    assert not reloaded.rope.legacy
    state["_rope_layout_version"] = torch.tensor(7.)
    with pytest.raises(RuntimeError, match="axis-wise"):
        modern.load_state_dict(state)


def test_pickle_roundtrip_new_and_pre_marker_module():
    source = MiniPixelUMM(ModelConfig.toy())
    restored = pickle.loads(pickle.dumps(source))
    assert not restored.rope.legacy
    with torch.no_grad():
        torch.testing.assert_close(restored(*_inputs()), source(*_inputs()))

    # The historical Module stored one rope on its backbone and none on blocks.
    old = MiniPixelUMM(replace(ModelConfig.toy(), legacy_rope=True))
    with torch.no_grad():
        expected = old(*_inputs())
    del old._rope_layout_version
    del old.rope.legacy
    del old.c.legacy_rope
    for block in old.blocks:
        del block.rope
    restored = pickle.loads(pickle.dumps(old))
    assert restored.rope.legacy
    with torch.no_grad():
        torch.testing.assert_close(restored(*_inputs()), expected)
