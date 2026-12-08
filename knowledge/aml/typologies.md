# Laundering typologies in the AMLworld data

Source: our own summary of the eight laundering patterns described by Altman et al. (2023), "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", written for investigators. It describes how each pattern looks in transaction data, what to check, and what it can be confused with.

## Fan-out

One account sends money to many different accounts within a short period, usually a few days. The amounts are often similar and the receivers are frequently new counterparties of the sender. What to check: the number of distinct receivers paid in the last 72 hours, how many of them are first-time relationships, and whether the sender received a large amount just before (which would make the account a distributor). Confusion: a company paying its suppliers or a payroll run also pays many accounts; the difference is that legitimate payers have a stable history with the same receivers, at regular dates.

## Fan-in

Many different accounts send money to one account within a short period. The collecting account often has little other activity and the senders are frequently new counterparties. What to check: the number of distinct payers in the last 72 hours, whether the payers are young or have themselves just been funded, and what the collector does with the money afterwards. Confusion: a merchant receiving card or invoice payments from many customers; legitimate collectors show regular, long-running inflows and outflows to suppliers, not a sudden burst.

## Gather-scatter

An account first collects funds from many sources (fan-in) and then quickly redistributes them to many destinations (fan-out). It combines both patterns around one central account. What to check: inflows from many payers followed within days by outflows to many receivers, the share of the collected money that has already left, and whether the receivers are new. Confusion: a treasury or cash-pooling account of a group; those move money between related entities on a schedule.

## Scatter-gather

One source sends money to several intermediary accounts, which all forward it to a single destination. The intermediaries usually hold the money only briefly. What to check: for the alerted payment, whether the receiver also pays the same final account as other recipients of the original sender, and whether intermediaries pass the money on within about 48 hours. Upstream tracing of the destination shows several payers that were all funded by the same source.

## Cycle

Money travels through a chain of accounts and comes back to the account where it started. In AMLworld a cycle can have up to about ten hops. What to check: payments returning to the original sender through one or more intermediaries, often with slightly decreasing amounts (fees deducted along the way). A direct reciprocal payment between two accounts is the shortest possible loop. Confusion: genuine two-way business relationships (a company that both buys from and sells to a partner).

## Bipartite

A group of sender accounts pays a group of receiver accounts, with many payments between the two groups and few links outside them. What to check: whether the sender's counterparties also pay each other's counterparties, and whether several new accounts appear on both sides at the same time.

## Stack

Two or more bipartite layers placed one after another: money moves from a first group to a second group, then to a third. It is a layering structure designed to put distance between the source and the final use of funds. What to check: whether the receivers of the alerted payment forward funds within days to another set of new accounts, and whether the sender was itself funded by a set of new accounts shortly before.

## Random

Money hops through a random path of accounts, in AMLworld up to about ten hops, often quickly and with amounts that stay similar from one hop to the next. What to check: a sequence of pass-through accounts that each receive and re-send a similar amount within a short time, with no stable relationships.

## Laundering outside documented patterns

In the AMLworld data, part of the laundering is not attached to any of the eight patterns: individual illicit payments that look isolated. These are the hardest cases; the model and the investigator mostly rely on the flow around the payment (new relationship, pass-through, collection from young accounts). When no pattern is visible, use the typology value OTHER only if concrete indicators remain, otherwise NONE.
