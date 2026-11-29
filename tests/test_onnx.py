"""ONNX export tests. Skipped when torch or the ONNX packages are missing."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from mnist.torch_models import CNN, MLP  # noqa: E402
from mnist.torch_models.export import (  # noqa: E402
    export_onnx,
    load_run,
    onnx_logits,
    verify,
)


@pytest.fixture(scope="module")
def small_cnn():
    torch.manual_seed(0)
    model = CNN((4, 8), hidden=16, dropout=0.5)
    # Non-trivial batch norm statistics, so the export must fold them correctly.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
    return model.eval()


@pytest.mark.parametrize("model_name", ["cnn", "mlp"])
def test_onnx_matches_torch(tmp_path, small_cnn, model_name):
    model = small_cnn if model_name == "cnn" else MLP([32]).eval()
    path = export_onnx(model, tmp_path / "model.onnx")
    x = np.random.default_rng(0).uniform(size=(37, 784)).astype(np.float32)
    report = verify(model, path, x)
    assert report["max_abs_diff"] < 1e-4
    assert report["same_predictions"] == 1.0


def test_onnx_batch_dimension_is_dynamic(tmp_path, small_cnn):
    path = export_onnx(small_cnn, tmp_path / "model.onnx")
    x = np.random.default_rng(1).uniform(size=(5, 784)).astype(np.float32)
    assert onnx_logits(path, x[:1]).shape == (1, 10)
    assert onnx_logits(path, x, batch_size=5).shape == (5, 10)


def test_onnx_has_documented_io_names(tmp_path, small_cnn):
    import onnx

    graph = onnx.load(export_onnx(small_cnn, tmp_path / "model.onnx")).graph
    assert [i.name for i in graph.input] == ["input"]
    assert [o.name for o in graph.output] == ["logits"]


def test_load_run_restores_weights(tmp_path, small_cnn):
    config = {"model": "cnn", "channels": [4, 8], "hidden": [16], "dropout": 0.5}
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(small_cnn.state_dict(), tmp_path / "model.pt")
    model, cfg = load_run(tmp_path)
    assert cfg.model == "cnn"
    x = torch.rand(3, 1, 28, 28)
    torch.testing.assert_close(model(x), small_cnn(x))
