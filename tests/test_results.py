import json

from mnist.results import describe, load_run, markdown_table


def _write_run(path, config, metrics):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    (path / "metrics.json").write_text(json.dumps(metrics))
    return path


def test_describe_models():
    assert describe({"hidden": [256, 128]}) == "MLP 784-256-128-10"
    assert describe({"model": "cnn", "channels": [32, 64], "hidden": [128]}) == (
        "CNN 32-64 conv + 128 dense"
    )


def test_table_from_runs(tmp_path):
    base = {"num_params": 1000, "model_bytes": 2_500_000, "train_seconds": 12.4}
    numpy_run = _write_run(
        tmp_path / "a",
        {"hidden": [16], "epochs": 3},
        {**base, "test_acc": 0.98, "hardware": {"cpu": "Test CPU"}},
    )
    torch_run = _write_run(
        tmp_path / "b",
        {"model": "mlp", "hidden": [16], "epochs": 3},
        {**base, "test_acc": 0.9812, "torch": "2.0", "hardware": {"cpu": "Test CPU"}},
    )
    table = markdown_table([load_run(numpy_run), load_run(torch_run)])
    lines = table.splitlines()
    assert lines[2] == (
        "| MLP 784-16-10 | NumPy (from scratch) | 1,000 | 2.50 MB | 3 | 12 s | 98.00 % |"
    )
    assert "PyTorch" in lines[3] and "98.12 %" in lines[3]
    assert lines[-1] == "Hardware: Test CPU, CPU only."
