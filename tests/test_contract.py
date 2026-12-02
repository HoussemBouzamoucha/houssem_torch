"""The contract file between a model project and the engine, and the
engine's plan for it (which kernels each shape gets). No GPU needed."""
import json

import numpy as np
import pytest

from houssem_torch.contract import Contract
from houssem_torch.backends.cuda import engine


def contract_dict(**over):
    d = {"format": "houssem_torch.contract", "version": 1,
         "model": {"vocab_size": 16384, "d_model": 512, "n_heads": 8,
                   "d_ff": 2048, "n_encoder_layers": 6,
                   "n_decoder_layers": 6, "max_len": 128},
         "batches": [[128, 32, 32], [64, 64, 64]],
         "precision": "fp16",
         "optimizer": {"betas": [0.9, 0.98], "eps": 1e-9,
                       "weight_decay": 0.01, "max_grad_norm": 1.0},
         "loss_scale": {"init": 65536, "growth_interval": 2000},
         "seed": 3}
    d.update(over)
    return d


def test_json_round_trip(tmp_path):
    c = Contract.from_dict(contract_dict())
    path = tmp_path / "run.json"
    c.to_json(path)
    assert Contract.from_json(path) == c
    assert Contract.load(str(path)) == c
    assert c.batches == ((128, 32, 32), (64, 64, 64))
    assert c.step_options()["max_grad_norm"] == 1.0
    assert c.step_options()["seed"] == 3


def test_minimal_contract_takes_defaults():
    c = Contract.from_dict({"model": {"vocab_size": 1000, "d_model": 256,
                                      "n_heads": 4, "d_ff": 1024},
                            "batches": [[32, 40, 40]]})
    assert c.precision == "fp16" and c.max_grad_norm is None
    assert c.betas == (0.9, 0.98) and c.growth_interval == 2000


@pytest.mark.parametrize("over, message", [
    ({"lr": 1e-3}, "unknown top-level"),
    ({"optimizer": {"momentum": 0.9}}, "unknown optimizer"),
    ({"model": {"vocab_size": 100, "dmodel": 64}}, "unknown config keys"),
    ({"batches": [[64, 200, 64]]}, "longer than model.max_len"),
    ({"batches": [[64, 32]]}, "rows, src_len, tgt_len"),
    ({"batches": [[64, 32, 32], [64, 32, 32]]}, "duplicate"),
    ({"batches": []}, "at least one"),
    ({"precision": "bf16"}, "precision"),
    ({"version": 2}, "version 2"),
    ({"format": "something"}, "format"),
])
def test_bad_contracts_are_rejected(over, message):
    with pytest.raises(ValueError, match=message):
        Contract.from_dict(contract_dict(**over))


def model(**over):
    m = contract_dict()["model"]
    m.update(over)
    return m


def test_plan_base_config_is_fast():
    p = engine.plan(contract_dict())
    assert p.fast, str(p)
    assert p.shapes[(128, 32, 32)] == ["whole", "whole", "whole"]
    assert p.shapes[(64, 64, 64)] == ["whole", "whole", "whole"]
    assert "every shape runs on the fast path" in str(p)


def test_plan_long_sequences_and_head_128_use_flash():
    # d_k 128 (thin model), 100-token sentences: streamed attention.
    c = contract_dict(model=model(d_model=512, n_heads=4, max_len=256),
                      batches=[[32, 100, 100], [64, 32, 32]])
    p = engine.plan(c)
    assert p.fast, str(p)
    assert p.shapes[(32, 100, 100)] == ["flash", "flash", "flash"]
    assert p.shapes[(64, 32, 32)] == ["whole", "whole", "whole"]


def test_plan_reports_lost_fast_paths():
    # d_k 48: not a power of two -> unfused attention, reported with why.
    p = engine.plan(contract_dict(model=model(d_model=384, n_heads=8)))
    assert p.ok and not p.fast
    assert all(paths == ["unfused"] * 3 for paths in p.shapes.values())
    assert any("head size 48" in w for w in p.warnings)
    # fp32: no fused attention at all.
    p = engine.plan(contract_dict(precision="fp32"))
    assert any("fp32" in w for w in p.warnings)
    # vocabulary above the register-resident cross-entropy.
    p = engine.plan(contract_dict(model=model(vocab_size=50000)))
    assert p.cross_entropy == "generic kernel"
    assert any("cross-entropy" in w for w in p.warnings)
    # vocabulary not divisible by 8.
    p = engine.plan(contract_dict(model=model(vocab_size=16383)))
    assert any("vocab_size 16383" in w for w in p.warnings)


def test_plan_errors_for_unsupported_models():
    p = engine.plan(contract_dict(model=model(norm_position="post")))
    assert not p.ok and any("post" in e for e in p.errors)
    p = engine.plan(contract_dict(model=model(d_model=520, n_heads=8)))
    assert any("divisible by 32" in e for e in p.errors)


def test_plan_matches_the_step_decision():
    """plan() must use the same rule as the compiled step (one function)."""
    from houssem_torch.backends.cuda.train_step import TrainStep, attention_path
    assert TrainStep._fused_attention_plan.__doc__.strip() == \
        "See `attention_path`."
    assert attention_path(64, 64, 64) == "whole"
    assert attention_path(64, 64, 64, fused_attention="flash") == "flash"
    assert attention_path(64, 64, 64, half=False) is None


def test_read_checkpoint_without_gpu(tmp_path):
    """A checkpoint is plain npz + JSON: readable on a CPU-only machine."""
    c = Contract.from_dict(contract_dict())
    w = {"a": np.arange(6, dtype=np.float32).reshape(2, 3)}
    header = {"format": engine.CHECKPOINT_FORMAT,
              "version": engine.CHECKPOINT_VERSION,
              "contract": c.to_dict(), "engine": {"scalars": [0.0] * 11},
              "extra": {"step": 7}}
    path = tmp_path / "ck.npz"
    np.savez(path, header=np.array(json.dumps(header)),
             **{"weights/a": w["a"], "adam_m/a": w["a"] * 0,
                "adam_v/a": w["a"] * 0})
    ck = engine.read_checkpoint(path)
    assert ck["contract"] == c and ck["extra"] == {"step": 7}
    np.testing.assert_array_equal(ck["weights"]["a"], w["a"])
    bad = tmp_path / "bad.npz"
    np.savez(bad, x=np.zeros(1))
    with pytest.raises(ValueError, match="not a houssem_torch checkpoint"):
        engine.read_checkpoint(bad)


# ---------------------------------------------------------------------------
# keep_last rotation and final model files (no GPU)
# ---------------------------------------------------------------------------

def fake_checkpoint(path, step=0):
    header = {"format": engine.CHECKPOINT_FORMAT,
              "version": engine.CHECKPOINT_VERSION,
              "contract": Contract.from_dict(contract_dict()).to_dict(),
              "engine": {}, "extra": {"step": step}}
    np.savez(path, header=np.array(json.dumps(header)))


def test_rotate_keeps_the_newest_of_the_series_only(tmp_path):
    for i in (100, 200, 1000, 300):
        fake_checkpoint(tmp_path / f"ckpt_step{i}.npz", i)
    fake_checkpoint(tmp_path / "other_step50.npz")      # another series
    fake_checkpoint(tmp_path / "run2_ckpt_step10.npz")  # another series
    (tmp_path / "ckpt_step7.npz").write_bytes(b"not a checkpoint")
    np.savez(tmp_path / "ckpt_step8.npz", x=np.zeros(1))  # npz, no header
    deleted = engine._rotate(tmp_path / "ckpt_step1000.npz", 2)
    assert sorted(f.name for f in deleted) == ["ckpt_step100.npz",
                                               "ckpt_step200.npz"]
    left = sorted(f.name for f in tmp_path.iterdir())
    assert left == ["ckpt_step1000.npz", "ckpt_step300.npz", "ckpt_step7.npz",
                    "ckpt_step8.npz", "other_step50.npz",
                    "run2_ckpt_step10.npz"]


def test_rotate_never_deletes_the_new_file(tmp_path):
    # Saving an older-numbered checkpoint into a newer series keeps it.
    for i in (500, 600):
        fake_checkpoint(tmp_path / f"c{i}.npz")
    fake_checkpoint(tmp_path / "c100.npz")
    engine._rotate(tmp_path / "c100.npz", 1)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c100.npz", "c600.npz"]


def test_keep_last_needs_a_numbered_name():
    with pytest.raises(ValueError, match="numbered"):
        engine.save(None, "final.npz", keep_last=2)
    with pytest.raises(ValueError, match="at least 1"):
        engine.save(None, "ckpt_1.npz", keep_last=0)


def test_model_file_round_trip_without_gpu(tmp_path):
    """read_model / cpu_model on an export-format file (written by hand
    here, as export would), and read_model on a checkpoint."""
    import houssem_torch as ht
    from houssem_torch.models import Transformer
    c = Contract.from_dict(contract_dict(model={
        "vocab_size": 32, "d_model": 32, "n_heads": 2, "d_ff": 64,
        "n_encoder_layers": 1, "n_decoder_layers": 1, "max_len": 16},
        batches=[[4, 8, 8]]))
    ht.manual_seed(1)
    w = Transformer(c.model).state_dict()
    header = {"format": engine.MODEL_FORMAT, "version": engine.MODEL_VERSION,
              "contract": c.to_dict(), "dtype": "fp16", "extra": {"bleu": 1}}
    path = tmp_path / "model.npz"
    np.savez(path, header=np.array(json.dumps(header)),
             **{f"weights/{k}": v.astype(np.float16) for k, v in w.items()})
    m = engine.read_model(path)
    assert m["contract"] == c and m["extra"] == {"bleu": 1}
    for k in w:
        assert m["weights"][k].dtype == np.float32
        np.testing.assert_allclose(m["weights"][k], w[k], rtol=1e-3, atol=1e-4)
    model = engine.cpu_model(path)
    got = model.state_dict()
    for k in w:
        np.testing.assert_array_equal(got[k], m["weights"][k])
    with pytest.raises(ValueError, match="not a houssem_torch model"):
        bad = tmp_path / "bad.npz"
        np.savez(bad, x=np.zeros(1))
        engine.read_model(bad)
