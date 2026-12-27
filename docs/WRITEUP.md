# PawPledge Lite: spotlight the animals that wait longest

**Problem.** A rescuer's fundraising page has room for a few featured animals. Rescuers have no time and no budget for paid AI. Which animals should get the slots?

**System.** A static web app (live link: https://niki4on.github.io/pawpledge-lite/, code: https://github.com/niki4on/pawpledge-lite). A rescuer enters an animal's profile, can add it to their own pool (with a name) and see it ranked next to the demo animals; nothing leaves the browser. A logistic regression trained on PetFinder.my's Adoption Prediction data returns the chance the animal is still waiting after 30 days. The top animals fill the spotlight slots, each with a "Sponsor care" pledge button. Scoring is a dot product in the visitor's browser: no server, no API, no tracking. The model file is 2.4 KB.

**Who pays and how money reaches rescuers.** Supporters pledge small amounts (EUR 3 to 25). In production a hosted checkout from a payment provider would pay out directly to the rescuer's verified account, and PetFinder.my would only embed the page. Simulated in this project: the checkout, every donation amount and every conversion rate. No payment is taken.

**Model and validation (measured on the real data, 14,993 animals).** Target: AdoptionSpeed >= 3 (not adopted within 30 days), 49.7% of animals. Features: 8 numeric and 9 categorical profile fields, no images, no text embeddings. 5-fold cross-validation grouped by RescuerID, so one rescuer never sits in both train and test.

| Model | AUC | PR-AUC | Brier | Precision at top 20% |
|---|---|---|---|---|
| Always predict the average | 0.487 | 0.489 | 0.250 | 0.477 |
| Age only (the obvious rule) | 0.604 | 0.570 | 0.244 | 0.597 |
| **This model (logistic regression)** | **0.671** | 0.663 | 0.228 | 0.730 |
| Gradient boosting (heavier reference) | 0.685 | 0.678 | 0.224 | 0.744 |

The gain over the age-only rule is +0.067 AUC, 95% CI [0.054, 0.081], from a bootstrap over rescuers. Gradient boosting adds only +0.014 [0.008, 0.019], which is why the simple model ships. AUC 0.67 is a modest signal, not a strong predictor: the model helps rank, it does not decide.

**Where the model is weak (measured, out-of-fold, by segment).** AUC inside segments stays between 0.61 and 0.70, and the 95% intervals (bootstrap over rescuers) never reach 0.75. Weakest: animals aged 0-2 months (AUC 0.614 [0.586, 0.641], n=5,986) and animals not yet sterilised (0.632 [0.606, 0.653], n=10,077). Strongest: animals aged 36+ months (0.704 [0.675, 0.732], n=1,375). Calibration gaps (observed share waiting vs mean predicted): 0 photos 0.724 vs 0.505 (n=341, under-predicted), 3-11 months 0.541 vs 0.492 (under), 36+ months 0.572 vs 0.635 (over), 0-2 months 0.389 vs 0.423 (over). Cats 0.652 and dogs 0.680 are close. Treat the score as a ranking aid, and treat animals with no photo with extra care. Segment table: results/error_analysis.json.

**Spotlight test (held-out predictions).** Pool of 40 animals, 5 slots. Share of the 5 slots that go to animals that really waited: random 0.50, age-only 0.59, this model 0.75.

![Spotlight test](docs/fig_spotlight.png)

**Photo tips: negative result.** A ridge model on Pawpularity photo flags explains almost nothing on held-out data (R2 = 0.0006). The app shows no photo advice.

**Abuse resistance (simulated traffic).** Honeypot field, minimum dwell time, and at most 2 pledges per minute. On simulated sessions 97.9% of bots were blocked and 0.2% of humans wrongly blocked. This stops simple bots only. Production needs the payment provider's fraud checks and a CAPTCHA.

**Viability: who pays, who earns, and how it is tested.** Supporters pay; the rescuer receives the gift; nobody in the chain pays for the model, because it runs in the browser. Assumed payment fees (not measured): 1.5% plus EUR 0.25 per gift. At the median scenario (12 gifts, EUR 161 per 1,000 users) fees are about EUR 5.4, so about EUR 156 reaches the rescuer, with no platform cut. The project makes no revenue claim for an operator; an optional tip at checkout is the obvious route and is not modelled. Fraud and trust: payouts only to rescuers the payment provider has verified and that exist as PetFinder.my listings, a payout limit for new rescuers, refunds on dispute, and a public ledger of pledges per animal. Pilot plan (not run): 3 rescuers, 4 weeks, spotlight slots assigned to model picks for half the animals and to random picks for the other half. Measure the share adopted within 30 days, pledge conversion, and the share of gifts that reaches the rescuer. Stop if conversion is below 0.4% or if featured animals are adopted no faster than the others.

**Cost per 1,000 active users per month.** Hosting EUR 0 on a free static tier. Server CPU EUR 0. Data transfer about 0.24 GB, EUR 0.02 even with no free tier. Scoring takes about 26 microseconds per profile in Python.

**Simulated funds (scenario, not a result).** Assumptions: monthly conversion triangular 0.4% / 1.2% / 3.0%, average gift triangular EUR 4 / 9 / 22. Per 1,000 users: EUR 80 / 161 / 303 (p10 / median / p90). Of that, EUR 122 median goes to long-waiting animals with the model spotlight versus EUR 80 with a random spotlight. Sensitivity: funds per 1,000 users equal conversion x gift x 1,000. At the lowest assumed corner (0.4%, EUR 4) that is EUR 16, at the highest (3.0%, EUR 22) EUR 660. Even the lowest corner is far above the EUR 0.02 transfer cost, so margin does not depend on the assumptions; the absolute funds do, and they are not evidence. These are simulation outputs: the competition data has no donation information.

**Limitations.** Adoption delay is a proxy for need, not proof that attention raises giving. The model reflects Malaysian listings from the training period. The fee field is in local currency. The lowest-risk decile is slightly under-predicted (0.24 predicted, 0.29 observed). Data use follows the competition rules: non-commercial, competition data is not redistributed (the repository holds only the fitted model, aggregate results and synthetic test profiles).

**Video.** https://youtu.be/kW1-C12HhGM (136 seconds, narrated).

**Reproduce.** Public Kaggle Notebook: https://www.kaggle.com/code/mykytaalkhanov/notebook5abb8d1fd4. Repository: https://github.com/niki4on/pawpledge-lite (MIT code, CC BY 4.0 docs).
