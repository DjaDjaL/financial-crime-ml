# Transaction monitoring red flags

Source: our own synthesis of indicators commonly used in transaction monitoring (in the spirit of public guidance such as FATF and Wolfsberg Group publications), reduced to what can be observed in this data: payments, accounts, entity types, amounts, currencies, formats and timing. It is guidance for a level-1 review, not a legal definition.

## Rapid movement of funds (pass-through)

Funds are received and sent on within a short period, often within 48 hours, in similar amounts, leaving a low balance. This is the single most useful indicator for layering. Check the receiver's outgoing payments right after it received the alerted amount, and the sender's incoming payments right before it paid. A pass-through ratio close to one (money out roughly equal to money in over the window) strengthens the indicator.

## New relationships carrying large amounts

A first-time payment between two accounts that carries a large amount is unusual, but common in false alerts as well. On its own it is weak evidence. It becomes meaningful when combined with another indicator: the sender was just funded by new accounts, the receiver forwards the money quickly, or several new relationships open at the same time.

## Funds collected from many or young accounts

An account that receives from many distinct payers within a few days, especially when the payers are themselves new or were just funded, may be a collection point. Check the upstream funding of the sender with trace_funds_upstream: number of distinct payers in 72 hours, share of new relationships, and how many funders each payer had.

## Money returning to the sender

Funds that come back to the sender, directly or through a chain of accounts, suggest a cycle or round-tripping. A single reciprocal payment between established business partners is normal; repeated returns of similar amounts within days are not.

## Bursts of similar amounts

Several payments of similar amounts to or from many accounts in a short time (for example five payments between 9,000 and 9,900 USD in two days) suggest structuring or distribution. In this data the structuring rule (payments just below 10,000 USD) was not effective on its own; treat it as a supporting indicator.

## Activity inconsistent with the account history

A sudden change: an account that only received small cheque or cash payments starts receiving or sending large electronic transfers, or a dormant account becomes very active. Compare the last 7 days with the previous history in the account profile.

## Indicators that weaken suspicion

A long, regular relationship between the two accounts (many earlier payments at similar amounts and intervals); amounts consistent with the account's usual activity; payments between accounts of the same entity; no onward movement of the funds; counterparties with a long history. Write them down: a closed case must say what was checked.
