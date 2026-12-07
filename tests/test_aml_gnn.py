"""The daily-refreshed graph of the GNN (fincrime.aml.gnn): no future, exact means, shapes. CPU only; skipped
where PyTorch is not installed (`uv run --extra deep ...`)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fincrime.aml import gnn  # noqa: E402

# (from, to, day, count, dollars): 4 accounts
ROWS = np.array([
    [0, 1, 0, 2, 100.0],
    [1, 2, 1, 1, 50.0],
    [0, 2, 3, 1, 70.0],  # the pair 0 -> 2 appears on day 3
    [2, 3, 5, 4, 10.0],  # day 5
])  # fmt: skip


def graph(rows: np.ndarray = ROWS) -> gnn.GraphData:
    return gnn.graph_from_pair_days(rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2].astype(int),
                                    rows[:, 3], rows[:, 4], n_nodes=4)  # fmt: skip


def test_snapshot_uses_only_days_before():
    s = gnn.snapshot(graph(), d=3)  # days 0, 1, 2 only
    out_cnt = torch.expm1(s.x[:, gnn.NODE_STATS.index("out_cnt")])
    assert out_cnt.tolist() == pytest.approx([2, 1, 0, 0])  # the day-3 payment 0 -> 2 is not there yet
    dense = s.a_out.to_dense()
    assert dense[0].tolist() == pytest.approx([0, 1, 0, 0])  # account 0 has paid only account 1 before day 3
    assert s.x[3, gnn.NODE_STATS.index("seen")] == 0  # account 3 appears on day 5


def test_mean_matrices_average_neighbours():
    s = gnn.snapshot(graph(), d=4)  # pairs 0->1, 1->2, 0->2
    h = torch.tensor([[1.0], [10.0], [100.0], [1000.0]])
    assert torch.sparse.mm(s.a_out, h).squeeze(1).tolist() == pytest.approx([55.0, 100.0, 0.0, 0.0])
    assert torch.sparse.mm(s.a_in, h).squeeze(1).tolist() == pytest.approx([0.0, 1.0, 5.5, 0.0])


def test_embeddings_ignore_the_future():
    torch.manual_seed(0)
    model = gnn.EdgeGNN(n_num=2, cat_sizes=[3], hidden=8)
    model.eval()
    later = ROWS.copy()
    later[3] = [3, 0, 7, 99, 1e6]  # change only something that happens on day 7
    with torch.no_grad():
        h1 = model.embed(gnn.snapshot(graph(ROWS), d=5))
        h2 = model.embed(gnn.snapshot(graph(later), d=5))
    assert torch.allclose(h1, h2)  # the graph of days < 5 is identical


def test_edge_scores_shape_and_gradient():
    model = gnn.EdgeGNN(n_num=2, cat_sizes=[3, 5], hidden=8)
    s = gnn.snapshot(graph(), d=6)
    h = model.embed(s)
    logits = model.score(h, torch.tensor([0, 1]), torch.tensor([1, 2]), torch.zeros(2, 2),
                         torch.tensor([[1, 0], [3, 5]]))  # fmt: skip
    assert logits.shape == (2,)
    logits.sum().backward()
    assert model.layers[0].out_lin.weight.grad is not None  # gradients flow through the sparse aggregation
