# Caveats about this data set

Source: findings from our own exploration of the IBM AMLworld HI-Medium data (project 2B, steps 1 to 6). They explain signals that look suspicious but are artefacts of the simulator or of the observation window.

## Start of the data

The data starts on 2022-09-01. Every account that is active at the start appears for the first time on 2022-09-01 or 2022-09-02. Such an account has an unknown history; it is not a young account. Treat an account as young only if it first appears clearly later than the start of the data.

## Payment format ACH

In this simulator, the payment format ACH carries most of the laundering (about 87 % of laundering transactions), far more than in real banking. The detection model uses it heavily. A reason based on payment_format is therefore weak evidence that would not transfer to real data; do not escalate because a payment is ACH.

## Currency exchange

No laundering transaction in this data involves a currency exchange (paid and received currencies always match for laundering). A payment without exchange is therefore not informative, and a reason based on cross_currency is an artefact.

## No customer information

There is no know-your-customer information: no declared activity, income, business purpose or beneficial owner. The absence of an explanation for an activity is therefore not evidence of laundering. Judge on the money flows only.

## Hub accounts

A few accounts have hundreds of thousands of payments (bank-like hubs). Their profiles are dominated by volume; a payment to or from a hub says little about laundering by itself. Focus on the other party of the payment.

## Alerts already filtered by a strong model

Every alert comes from the top 0.1 % of scores of a gradient-boosting model (LightGBM). A majority of alerts turn out to be laundering, but the share varies from one period to another. False alerts look like laundering by construction: they share the model's reasons (large first-time payment, ACH). The question at level 1 is what the flows add beyond those reasons.
