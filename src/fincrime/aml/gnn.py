"""Project 2B, step 5: a graph neural network (GNN) on the account graph, refreshed every day, past only.

The problem with a GNN on transactions is time. IBM's GNNs see, for a test transaction, the graph of the whole test
period, so neighbours that come AFTER the transaction. Everything else in this project is strictly past-only, so the
GNN must be too. Design ("daily-refreshed graph", like a bank recomputing account embeddings every night):

- Nodes = accounts (2.08 million). Edges = PAIRS of accounts that have traded (A -> B), not single transactions
  (multi-edges collapsed: far fewer edges, and the pair history is what matters).
- For a transaction on day d, the graph contains only what happened on days < d: pairs that first traded before d,
  and node statistics (counts and dollars sent / received) summed over days < d. Nothing from day d itself or later.
- A SAGE-style layer (the formula of GraphSAGE with mean aggregation, Hamilton et al. 2017), written with torch.sparse
  so that 2 million nodes and millions of edges fit an 8 GB laptop GPU:
      h' = ReLU( W_self h  +  W_out mean(h of the accounts I paid)  +  W_in mean(h of the accounts that paid me) )
  Two layers = each account sees its neighbours and its neighbours' neighbours (2 hops, both directions).
  `A @ h` with A the row-normalised sparse adjacency IS the mean over neighbours; torch.sparse.mm does it without
  building one message per edge (PyG's SAGEConv builds an E x hidden message tensor: several GB here).
- The transaction is then scored by a small network on [embedding of A, embedding of B, transaction features]:
  an "edge classifier" (A and B are the edge's two ends).

Training: each step picks one training day d, builds the graph of days < d on the GPU, computes all embeddings, and
scores that day's training transactions (all laundering + 5 % of the rest). Validation PR-AUC (sample) after each
epoch chooses when to stop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

NODE_STATS = ["out_cnt", "in_cnt", "out_usd", "in_usd", "out_deg", "in_deg", "seen"]


@dataclass
class GraphData:
    """Everything the daily snapshots are built from, on one device.

    pair_src, pair_dst, pair_first_day: one entry per pair of accounts (A -> B), first day they traded.
    row_pair, row_day, row_cnt, row_usd: one entry per (pair, day): number of payments and dollars that day.
    n_nodes: number of accounts.
    """

    pair_src: torch.Tensor
    pair_dst: torch.Tensor
    pair_first_day: torch.Tensor
    row_pair: torch.Tensor
    row_day: torch.Tensor
    row_cnt: torch.Tensor
    row_usd: torch.Tensor
    n_nodes: int

    def to(self, device: torch.device) -> GraphData:
        return GraphData(*(getattr(self, f).to(device) for f in
                           ("pair_src", "pair_dst", "pair_first_day", "row_pair", "row_day", "row_cnt", "row_usd")),
                         n_nodes=self.n_nodes)  # fmt: skip


def graph_from_pair_days(src: np.ndarray, dst: np.ndarray, day: np.ndarray, cnt: np.ndarray, usd: np.ndarray,
                         n_nodes: int) -> GraphData:  # fmt: skip
    """GraphData from (from_id, to_id, day, count, dollars) rows: one per pair and day, self-transfers excluded."""
    key = src.astype(np.int64) * n_nodes + dst.astype(np.int64)
    uniq, pair = np.unique(key, return_inverse=True)
    first = np.full(len(uniq), np.iinfo(np.int32).max, dtype=np.int64)
    np.minimum.at(first, pair, day.astype(np.int64))
    return GraphData(
        pair_src=torch.from_numpy(uniq // n_nodes), pair_dst=torch.from_numpy(uniq % n_nodes),
        pair_first_day=torch.from_numpy(first), row_pair=torch.from_numpy(pair.astype(np.int64)),
        row_day=torch.from_numpy(day.astype(np.int64)), row_cnt=torch.from_numpy(cnt.astype(np.float32)),
        row_usd=torch.from_numpy(usd.astype(np.float32)), n_nodes=n_nodes,
    )  # fmt: skip


@dataclass
class Snapshot:
    """The graph as it was known at the START of day d: node features x and the two mean-aggregation matrices."""

    x: torch.Tensor  # n_nodes x len(NODE_STATS), log-scaled
    a_out: torch.Tensor  # sparse: row i averages the accounts i has paid
    a_in: torch.Tensor  # sparse: row i averages the accounts that have paid i


def _mean_matrix(rows: torch.Tensor, cols: torch.Tensor, n: int) -> torch.Tensor:
    deg = torch.zeros(n, device=rows.device).index_add_(0, rows, torch.ones_like(rows, dtype=torch.float32))
    vals = 1.0 / deg[rows]
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()


def snapshot(g: GraphData, d: int) -> Snapshot:
    """Graph of days < d only (strictly before the day of the transactions it will score)."""
    n = g.n_nodes
    r = g.row_day < d  # (pair, day) rows strictly before d
    p = g.row_pair[r]
    src, dst = g.pair_src[p], g.pair_dst[p]
    cnt, usd = g.row_cnt[r], g.row_usd[r]
    z = lambda: torch.zeros(n, device=src.device)  # noqa: E731
    out_cnt, in_cnt = z().index_add_(0, src, cnt), z().index_add_(0, dst, cnt)
    out_usd, in_usd = z().index_add_(0, src, usd), z().index_add_(0, dst, usd)
    e = g.pair_first_day < d  # pairs that existed before d
    es, ed = g.pair_src[e], g.pair_dst[e]
    one = torch.ones_like(es, dtype=torch.float32)
    out_deg, in_deg = z().index_add_(0, es, one), z().index_add_(0, ed, one)
    seen = ((out_cnt + in_cnt) > 0).float()
    x = torch.stack([out_cnt, in_cnt, out_usd, in_usd, out_deg, in_deg], dim=1)
    x = torch.cat([torch.log1p(x), seen[:, None]], dim=1)
    return Snapshot(x=x, a_out=_mean_matrix(es, ed, n), a_in=_mean_matrix(ed, es, n))


class SageLayer(nn.Module):
    """h' = ReLU(W_self h + W_out (A_out h) + W_in (A_in h)): GraphSAGE (mean) in both edge directions."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.self_lin, self.out_lin, self.in_lin = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False), \
            nn.Linear(d_in, d_out, bias=False)  # fmt: skip

    def forward(self, h: torch.Tensor, s: Snapshot) -> torch.Tensor:
        return torch.relu(self.self_lin(h) + self.out_lin(torch.sparse.mm(s.a_out, h))
                          + self.in_lin(torch.sparse.mm(s.a_in, h)))  # fmt: skip


class EdgeGNN(nn.Module):
    """Account embeddings from a 2-layer SAGE network, then an edge classifier on [h_A, h_B, transaction features].

    Categorical transaction features (payment format, currencies) get small learned embeddings (nn.Embedding).
    """

    def __init__(self, n_num: int, cat_sizes: list[int], hidden: int = 32, layers: int = 2, cat_dim: int = 4):
        super().__init__()
        dims = [len(NODE_STATS)] + [hidden] * layers
        self.layers = nn.ModuleList(SageLayer(a, b) for a, b in zip(dims[:-1], dims[1:], strict=True))
        self.cats = nn.ModuleList(nn.Embedding(k + 1, cat_dim) for k in cat_sizes)  # +1: unseen level
        d = 2 * hidden + n_num + cat_dim * len(cat_sizes)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def embed(self, s: Snapshot) -> torch.Tensor:
        h = s.x
        for layer in self.layers:
            h = layer(h, s)
        return h

    def score(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, num: torch.Tensor,
              cat: torch.Tensor) -> torch.Tensor:  # fmt: skip
        parts = [h[src], h[dst], num] + [emb(cat[:, i]) for i, emb in enumerate(self.cats)]
        return self.head(torch.cat(parts, dim=1)).squeeze(1)  # logits
