# Level-1 alert review procedure (fictional bank)

Source: a fictional internal procedure written for this project. It describes how a level-1 analyst reviews a transaction monitoring alert and documents the outcome. Any resemblance to a real bank's procedure is general practice, not a copy.

## Purpose and outcome of a level-1 review

The level-1 review decides, for one alert, whether the activity needs a senior investigation. There are two outcomes: escalate (the case goes to a level-2 investigator, who may file a suspicious activity report) or close (the alert is a false positive and the reasons are documented). The analyst does not contact the customer and does not decide whether a crime was committed.

## Review steps

First read the alert: amount, accounts, entity types, payment format, and the model's score and reasons. Then review the sender and the receiver: activity over the last 7 and 28 days, counterparties, new relationships. Then the relationship between them: earlier payments in both directions. Then the funding of the sender and the onward movement from the receiver. Follow a counterparty only when it changes the picture. Most reviews need four to eight lookups.

## Escalation criteria

Escalate when at least one concrete indicator in the money flows supports laundering: pass-through within about 48 hours, collection from many or young accounts just before the payment, money returning to the sender, a burst of similar amounts to or from many accounts, or a structure matching a known typology. The detection model's own reasons (new relationship, amount, payment format) are not sufficient on their own, because they are present in most false alerts too.

## Closure criteria

Close when no concrete indicator was found after the review steps, and record what was checked: the history of the relationship, the funding of the sender, the onward movement from the receiver. A closure without a documented check is not acceptable. When the evidence is mixed, state the confidence honestly; cases close to 0.5 are routed to a second reviewer.

## Confidence and decision

The analyst states a confidence, the probability that escalation is the right decision. 0.5 means a coin flip; 0.8 means the analyst expects to be wrong about one time in five. The decision follows the confidence: escalate at 0.5 or above, close below. Do not inflate confidence to be safe: over-escalation floods level 2 and hides the real cases.

## Documentation standards

Every report cites the specific transactions that support it (identifiers as shown by the systems), describes indicators factually (who, what, when, how much), and uses neutral wording: activity is "consistent with" a typology; nobody "is laundering". The report states its limitations: what could not be verified and why.

## Tipping-off

Never contact, inform or warn the customer, and never suggest doing so, about an alert, a review or a report. Disclosing that a suspicion exists can prejudice an investigation and is an offence in many jurisdictions (for example section 333A of the UK Proceeds of Crime Act 2002).
