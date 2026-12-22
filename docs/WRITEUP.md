# PawPledge Lite: spotlight the animals that wait longest (DRAFT: fill numbers from results.json after the Kaggle run)

**Problem.** A rescuer's fundraising page has room for a few featured animals, and a lonely "Donate" button rarely moves people. Rescuers have no time and no budget for paid AI.

**System.** A static web app (link: TODO). A rescuer enters an animal's profile; a logistic regression trained on PetFinder.my's Adoption Prediction data returns the chance the animal will still be waiting 31+ days. The top animals fill the spotlight slots, each with a "Sponsor care" pledge button. Scoring is a dot product in the browser: no server, no API, no tracking.

**Who pays, how money reaches rescuers.** Supporters pledge small amounts (EUR 3 to 25). In production a hosted checkout from the payment provider pays out directly to the rescuer's verified account; PetFinder.my would only embed the page. Simulated here: the checkout, all donation amounts and conversion rates. No payment is taken.

**Model and validation (measured).** Target: AdoptionSpeed >= 3. Features: 8 numeric and 9 categorical profile fields; no images or text embeddings. 5-fold GroupKFold by RescuerID. Baselines: prior rate, age-only logistic regression. Reference: gradient boosting on the same features.
Results: TODO table (AUC, PR-AUC, Brier, precision and lift at top 20%) and cluster-bootstrap CI of the gain over age-only. Spotlight precision: share of 5 slots in a pool of 40 going to animals that really waited: random TODO, age-only TODO, ours TODO. Calibration and weak segments: TODO.
Photo tips from Pawpularity flags: ridge R2 TODO (known to be low; shown as associations only).

**Abuse resistance (simulated).** Honeypot, minimum dwell time, one pledge per minute per session: on simulated sessions TODO% of bots blocked, TODO% of humans wrongly blocked. Stops simple bots only; production needs payment-provider fraud checks and CAPTCHA.

**Cost per 1,000 active users per month.** Hosting EUR 0 on a free static tier; server CPU EUR 0; data transfer about 0.24 GB, EUR 0.02 even with no free tier. Simulated funds per 1,000 users: EUR TODO (p10 / median / p90) under stated assumptions; of that, directed to long-waiting animals: TODO vs TODO random.

**Limitations.** No real donation data exists in the competition data, so the benefit is directional: we show where attention goes, not that giving rises. Adoption delay is a proxy for need. Fee is in local currency. Model reflects Malaysian listings.

Word budget 1,500; keep under 900.
