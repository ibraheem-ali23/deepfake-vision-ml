from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.data.transforms import build_transforms  # noqa: E402
from src.models.architectures import MODEL_NAMES, build_model, count_parameters, parameter_groups  # noqa: E402
from src.training.metrics import EarlyStopping, binary_metrics, bootstrap_ci  # noqa: E402
from src.training.train_classifier import effective_config  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return effective_config(load_config(smoke_test=True), smoke_test=True)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_backward_shapes(cfg, name):
    model = build_model(name, cfg, pretrained=False)
    x = torch.randn(2, 4, 3, 64, 64)
    out = model(x)
    assert out["logit"].shape == (2,)
    aux = out.get("frame_logits", out.get("attention"))
    assert aux.shape == (2, 4)
    if "attention" in out:
        assert torch.allclose(out["attention"].sum(1), torch.ones(2), atol=1e-5)
    out["logit"].sum().backward()
    assert any(p.grad is not None for p in model.head.parameters())


def test_rnn_models_differ_only_in_temporal_module(cfg):
    lstm, gru = (build_model(n, cfg, pretrained=False) for n in ("cnn_bilstm", "cnn_bigru"))
    assert isinstance(lstm.rnn, torch.nn.LSTM) and isinstance(gru.rnn, torch.nn.GRU)
    assert lstm.rnn.bidirectional and gru.rnn.num_layers == 2
    n_enc = lambda m: sum(p.numel() for p in m.encoder.parameters())  # noqa: E731
    assert n_enc(lstm) == n_enc(gru)
    assert count_parameters(gru)["total"] < count_parameters(lstm)["total"]


def test_partial_finetuning_and_frozen_batchnorm(cfg):
    model = build_model("cnn_only", cfg, pretrained=False)
    enc = model.encoder
    enc.set_trainable_blocks(0)
    assert not any(p.requires_grad for p in enc.parameters())
    enc.set_trainable_blocks(2)
    total = len(enc.stages)
    assert all(p.requires_grad for s in list(enc.stages)[-2:] for p in s.parameters())
    assert not any(p.requires_grad for s in list(enc.stages)[: total - 2] for p in s.parameters())
    model.train()
    assert not enc.stages[0].training and enc.stages[-1].training  # frozen stages keep BN in eval mode


def test_random_init_trains_full_backbone(cfg):
    from src.models.architectures import effective_trainable_blocks

    assert effective_trainable_blocks({"pretrained": False, "trainable_blocks": 2}) == -1
    assert effective_trainable_blocks({"pretrained": True, "trainable_blocks": 2}) == 2
    model = build_model("cnn_only", cfg)  # smoke cfg: pretrained=False
    assert all(p.requires_grad for p in model.encoder.parameters())
    x = torch.randn(8, 3, 64, 64)
    with torch.no_grad():
        model.train()
        model.encoder(x)  # one training-mode pass populates the cumulative BN statistics
        model.eval()
        f = model.encoder(x)
    assert f.std(0).mean() > 1e-4, "eval-mode features collapsed"


def test_parameter_groups_exclude_norms_from_decay(cfg):
    model = build_model("cnn_bigru", cfg, pretrained=False)
    groups = {g["name"]: g for g in parameter_groups(model, 1e-3, 0.1, 0.01)}
    assert groups["backbone_decay"]["lr"] == pytest.approx(1e-4)
    assert groups["head_no_decay"]["weight_decay"] == 0.0
    n = sum(len(g["params"]) for g in groups.values())
    assert n == len(list(model.parameters()))


def test_augmentation_is_identical_across_frames(cfg):
    torch.manual_seed(0)
    frame = torch.randint(0, 255, (3, 96, 96), dtype=torch.uint8)
    seq = frame.unsqueeze(0).repeat(6, 1, 1, 1)  # 6 identical frames
    tf = build_transforms({**cfg, "preprocessing": {**cfg["preprocessing"], "image_size": 64,
                                                     "augment": {**cfg["preprocessing"]["augment"], "jpeg_p": 1.0, "gaussian_blur_p": 1.0}}},
                          train=True)
    for _ in range(5):
        out = tf(seq)
        assert out.shape == (6, 3, 64, 64) and out.dtype == torch.float32
        assert torch.allclose(out, out[:1].expand_as(out)), "frames received different augmentations"


def test_binary_metrics_and_bootstrap():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 0, 2)
    assert m["roc_auc"] == pytest.approx(1.0) and m["accuracy"] == pytest.approx(0.75)
    assert binary_metrics([1, 1], [0.2, 0.9])["roc_auc"] is None
    ci = bootstrap_ci([0, 0, 1, 1, 0, 1], [0.1, 0.4, 0.8, 0.7, 0.3, 0.9], n_boot=200)
    assert ci["roc_auc"]["low"] is not None and ci["roc_auc"]["low"] <= ci["roc_auc"]["high"]


def test_early_stopping():
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.5, 1) and not es.step(0.4, 2) and not es.should_stop
    assert not es.step(0.5, 3) and es.should_stop and es.best_epoch == 1
    es_min = EarlyStopping(patience=1, mode="min")
    assert es_min.step(1.0, 1) and es_min.step(0.5, 2) and not es_min.step(0.6, 3) and es_min.should_stop
