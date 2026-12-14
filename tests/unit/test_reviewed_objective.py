"""CPU-only analytic controls, no policy model or optimizer."""

import sys
import json
import hashlib
import pytest

from scenesmith.scene_expert.slow_memory.reply_export import balanced_weights, SCHEMA
from scripts.train_sceneexpert_repair_sft import reviewed_loss, main


def test_equal_family_objective_and_gradients():
    import torch

    rows = [
        dict(family=f, parent_sha256=p, i=i)
        for i, (f, p) in enumerate([("a", "p"), ("a", "p"), ("a", "q"), ("b", "r")])
    ]
    assert balanced_weights(rows) == [1 / 8, 1 / 8, 1 / 4, 1 / 2]

    def evaluate(batch):
        logits = (
            torch.linspace(-1, 1, 4 * 5 * 3, dtype=torch.float64)
            .reshape(4, 5, 3)
            .requires_grad_()
        )
        labels = torch.tensor(
            [
                [-100, -100, -100, 1, 2],
                [-100, 1, 0, 2, 1],
                [-100, -100, -100, 2, -100],
                [-100, 0, 1, 1, 0],
            ]
        )
        expected = torch.zeros_like(logits)
        objective = 0.0
        for item, w in zip(batch, balanced_weights(batch)):
            i = item["i"]
            value = reviewed_loss(logits[i : i + 1], labels[i : i + 1], w)
            value.backward()
            objective += value.item()
            mask = labels[i, 1:] != -100
            truth = torch.nn.functional.one_hot(labels[i, 1:][mask], 3)
            predicted = logits.detach()[i, :-1][mask].softmax(-1)
            expected[i, :-1][mask] += w * (predicted - truth) / mask.sum()
        torch.testing.assert_close(logits.grad, expected, atol=1e-12, rtol=0)
        return objective, logits.grad

    base, grad = evaluate(rows)
    duplicate, replica_grad = evaluate(rows + rows[:2])
    assert abs(base - duplicate) < 1e-12
    torch.testing.assert_close(grad, replica_grad, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="empty"):
        reviewed_loss(torch.zeros(1, 3, 2), torch.full((1, 3), -100), 1.0)
    with pytest.raises(ValueError, match="nonfinite"):
        reviewed_loss(
            torch.full((1, 3, 2), float("nan")),
            torch.zeros((1, 3), dtype=torch.long),
            1.0,
        )


def test_reviewed_mode_rejects_training(tmp_path, monkeypatch, capsys):
    p = tmp_path / "shadow.json"
    p.write_text(json.dumps(dict(schema=SCHEMA, training_authorized=True)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trainer",
            "--train",
            "--export",
            str(p),
            "--export-sha256",
            hashlib.sha256(p.read_bytes()).hexdigest(),
            "--processor-sha256",
            "x",
            "--model",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert "CPU audit only" in capsys.readouterr().err


def test_empty_and_conflicting_families():
    with pytest.raises(ValueError, match="no approved"):
        balanced_weights([])
    with pytest.raises(ValueError, match="ambiguous parent"):
        balanced_weights([dict(family=f, parent_sha256="p") for f in ("one", "two")])
