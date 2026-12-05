"""Project 2A, step 6: from a probability to an action (accept / review / block), by expected cost.

The business question
---------------------
A score does not say what to DO. Every payment ends in one of three actions, each with a cost:
- accept: if it is a fraud, the bank loses the amount (assumption: no recovery, no chargeback to the merchant);
- review: an analyst looks at it before it is settled; cost = analyst time. Assumption: the review finds the truth,
  so a reviewed fraud costs nothing more and a reviewed legitimate payment goes through;
- block: the payment is refused without review; a fraud blocked costs nothing, a legitimate payment blocked costs
  customer friction (a call to the bank, a lost sale, possibly a lost customer): a fixed cost, optionally plus a
  share of the amount.
All unit costs are ASSUMPTIONS written in configs/costs.yaml, never learned from data; this is why step 6 always
shows how the result moves when each cost is halved or doubled.

Expected cost of each action for a payment with fraud probability p and amount M (p must be CALIBRATED, step 5):
    accept = p x M
    review = c_review
    block  = (1 - p) x (c_block_fixed + s x M)
Without any limit, the best action is simply the cheapest of the three. Accept-vs-block alone has a closed-form
threshold: block when p > c_block / (M + c_block) (function below), so the threshold FALLS when the amount rises:
a 5,000 payment is blocked at a lower probability than a 20 payment.

The capacity constraint
-----------------------
Analysts can review at most a share of each day's payments (configs: 1 %, the same alert budget as steps 2-4). When
more payments would prefer a review, those where the review SAVES the most are kept: saving = (cost of the best
action without review) - c_review. The others fall back to accept or block, whichever is cheaper. Per day rather than
per month: a queue cannot be carried over for weeks. Simplification: the day's capacity is computed from the day's
total number of payments, known only at the end of the day; a live system would use a running quota.

A limit on blocking good customers (added after the first run)
-------------------------------------------------------------
With a false block costing only 20 $ fixed, the cheapest policy blocks any payment where p x amount exceeds about
20 $: on the first run it blocked 5 % of all test payments, 64 % of them legitimate. Cheapest on paper, unacceptable
in practice: a bank also watches the share of good customers it declines (complaints, churn, regulator). Two ways to
encode that: raise the cost of a false block, or add a constraint. The constraint is easier to defend because it is
stated in the business's own terms ("at most 1 good payment in 1,000 declined"). It is implemented as a floor on the
probability: block only when p >= floor. The floor is chosen on validation as the LOWEST floor whose share of
legitimate payments blocked is within the tolerance (configs/costs.yaml: max_good_block_share), then applied once to
test. Payments that may no longer be blocked fall back to review (if capacity allows) or accept.

What is NOT modelled: the delay a review imposes on a good customer, partial recoveries, fraud that adapts to the
policy, analyst errors. Each would change the numbers, not the method.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from fincrime.common.config import load_yaml

ACCEPT, REVIEW, BLOCK = 0, 1, 2
ACTION_NAMES = {ACCEPT: "accept", REVIEW: "review", BLOCK: "block"}


def accept_vs_block_threshold(amount: float, false_block_cost: float) -> float:
    """p* where accepting (p*M) and blocking ((1-p)*c) have equal expected cost."""
    return false_block_cost / (amount + false_block_cost)


@dataclass(frozen=True)
class Costs:
    review: float = 5.0
    false_block_fixed: float = 20.0
    false_block_share_of_amount: float = 0.0
    daily_review_capacity_share: float = 0.01
    max_good_block_share: float = 0.001

    @classmethod
    def from_yaml(cls, path: str = "configs/costs.yaml") -> Costs:
        cfg = load_yaml(path)
        if cfg.get("missed_fraud", "amount") != "amount":
            raise ValueError("only missed_fraud: amount is implemented")
        return cls(
            review=float(cfg["review"]),
            false_block_fixed=float(cfg["false_block_fixed"]),
            false_block_share_of_amount=float(cfg.get("false_block_share_of_amount", 0.0)),
            daily_review_capacity_share=float(cfg["daily_review_capacity_share"]),
            max_good_block_share=float(cfg.get("max_good_block_share", 0.001)),
        )

    def scaled(self, **factors: float) -> Costs:
        """Copy with some costs multiplied, e.g. scaled(review=2.0) for the sensitivity analysis."""
        return replace(self, **{k: getattr(self, k) * v for k, v in factors.items()})

    def false_block(self, amount: np.ndarray) -> np.ndarray:
        return self.false_block_fixed + self.false_block_share_of_amount * amount


def expected_costs(p: np.ndarray, amount: np.ndarray, costs: Costs) -> np.ndarray:
    """(n, 3) array of expected costs for accept, review, block."""
    p = np.asarray(p, dtype="float64")
    amount = np.asarray(amount, dtype="float64")
    return np.column_stack([p * amount, np.full(len(p), costs.review), (1 - p) * costs.false_block(amount)])


def decide(
    p: np.ndarray, amount: np.ndarray, day: np.ndarray, costs: Costs, allow_block: bool = True,
    block_floor: float = 0.0,
) -> np.ndarray:
    """Cheapest action per payment, with at most `daily_review_capacity_share` of each day's payments reviewed.

    block_floor: blocking is only allowed when p >= block_floor (0 = no limit).
    """
    exp = expected_costs(p, amount, costs)
    if not allow_block:
        exp[:, BLOCK] = np.inf
    exp[np.asarray(p) < block_floor, BLOCK] = np.inf
    no_review = np.where(exp[:, BLOCK] < exp[:, ACCEPT], BLOCK, ACCEPT)
    best_no_review = np.minimum(exp[:, ACCEPT], exp[:, BLOCK])
    saving = best_no_review - exp[:, REVIEW]  # > 0: a review is worth its cost
    actions = no_review.copy()
    day = np.asarray(day)
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        capacity = int(np.floor(costs.daily_review_capacity_share * len(rows)))
        wanted = rows[saving[rows] > 0]
        keep = wanted[np.argsort(-saving[wanted], kind="stable")[:capacity]]  # largest savings first
        actions[keep] = REVIEW
    return actions


def choose_block_floor(
    p: np.ndarray, y: np.ndarray, amount: np.ndarray, day: np.ndarray, costs: Costs,
    floors: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99),
) -> tuple[float, pd.DataFrame]:
    """Lowest floor whose share of legitimate payments blocked is <= costs.max_good_block_share (on labelled data).

    Lowest, because among the floors that respect the tolerance, a lower floor blocks more frauds; the table shows
    the whole trade-off (cost vs good customers blocked) so the tolerance itself can be discussed.
    """
    y = np.asarray(y)
    rows = {}
    for f in floors:
        a = decide(p, amount, day, costs, block_floor=f)
        cost = realised_cost(y, amount, a, costs).sum()
        good_blocked = int(((a == BLOCK) & (y == 0)).sum())
        rows[f] = {"total_cost": cost, "blocks": int((a == BLOCK).sum()), "good_blocked": good_blocked,
                   "good_block_share": good_blocked / max(1, int((y == 0).sum())),
                   "frauds_stopped": int(((a != ACCEPT) & (y == 1)).sum())}
    table = pd.DataFrame(rows).T
    table.index.name = "block_floor"
    ok = table.index[table["good_block_share"] <= costs.max_good_block_share]
    chosen = float(ok.min()) if len(ok) else float("inf")  # inf = never block
    return chosen, table


def top_share_review(score: np.ndarray, day: np.ndarray, share: float) -> np.ndarray:
    """Reference policy of steps 2-4: review the top `share` of each day's scores, accept everything else."""
    actions = np.full(len(score), ACCEPT)
    day = np.asarray(day)
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        k = int(np.floor(share * len(rows)))
        actions[rows[np.argsort(-score[rows], kind="stable")[:k]]] = REVIEW
    return actions


def realised_cost(y: np.ndarray, amount: np.ndarray, actions: np.ndarray, costs: Costs) -> np.ndarray:
    """Cost of each payment once the truth is known (same assumptions as expected_costs, with p replaced by y)."""
    y = np.asarray(y)
    amount = np.asarray(amount, dtype="float64")
    return np.select(
        [actions == ACCEPT, actions == REVIEW, actions == BLOCK],
        [y * amount, np.full(len(y), costs.review), (1 - y) * costs.false_block(amount)],
    )


def policy_summary(y: np.ndarray, amount: np.ndarray, actions: np.ndarray, costs: Costs) -> dict[str, float]:
    """Total cost and its parts, in the currency of the amounts, plus what the analysts see."""
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype="float64")
    acc, rev, blk = actions == ACCEPT, actions == REVIEW, actions == BLOCK
    return {
        "total_cost": float(realised_cost(y, amount, actions, costs).sum()),
        "fraud_loss": float(amount[acc & y].sum()),
        "review_cost": float(rev.sum() * costs.review),
        "false_block_cost": float(costs.false_block(amount[blk & ~y]).sum()),
        "reviews": float(rev.sum()),
        "blocks": float(blk.sum()),
        "frauds_stopped": float(((rev | blk) & y).sum()),
        "fraud_amount_stopped_share": float(amount[(rev | blk) & y].sum() / max(1e-9, amount[y].sum())),
        "good_customers_blocked": float((blk & ~y).sum()),
        "review_hit_rate": float(y[rev].mean()) if rev.any() else float("nan"),
    }


def summary_table(y, amount, policies: dict[str, np.ndarray], costs: Costs) -> pd.DataFrame:
    return pd.DataFrame({name: policy_summary(y, amount, a, costs) for name, a in policies.items()}).T
