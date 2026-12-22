# Kaggle "PetFinder.my - AI Fur Good": criteria and our plan
Source: https://www.kaggle.com/competitions/petfinder-ai-fur-good (read 2026-12-22). Deadline 2027-02-28 23:59 UTC. 169 teams at the time of reading.

## Must-have to be scored
1. Link to a working digital fundraising system that judges can test on fresh inputs (add-on or standalone). Paid APIs may be gated.
2. Public Kaggle Notebook that runs end to end with the data analysis / model behind the system. No ML = not eligible.
3. Purely digital fundraising. Never scrape or query live PetFinder.my.
4. Kaggle Writeup, max 1,500 words, with demo video max 3 min, cover image, screenshots, and estimated hosting + inference cost per 1,000 users vs expected funds.
5. Writeup must say who pays, how money reaches rescuers, which payment/sponsor hooks are simulated, how the model was validated.

## Rubric (100 pts)
| Category | Weight | Our answer |
|---|---|---|
| Data science and modeling | 30 | Simple baselines vs logistic regression vs gradient boosting, group CV by rescuer, honest error analysis, calibration |
| Impact and viability | 30 | Spotlight queue for scarce attention slots, sponsor-a-need pledges, bot/abuse guard; money effect shown as labelled simulation |
| Functionality and UX | 20 | Static web app, works offline, fresh-input form, edge cases handled, tests |
| Operating cost and margin | 10 | Client-side inference, static hosting, near-zero cost per 1,000 users |
| Writeup and demo video | 10 | Clear, short, no flashy editing |

## Prizes (cash)
Main: $20k / $10k / $5k. Category awards $5k each: Budget Deployment (near-zero inference/hosting cost, classical ML, static hosting), Community Engagement (verified engagement to funding incl. bot filtering), Premium Feature (pet owners pay a few dollars). We target Budget Deployment first, Community Engagement second; main track is a stretch.

## Process
Videos are screened first (Top 100 shortlist), so the demo video must show the working system clearly in the first minute.
Data: PetFinder Adoption Prediction (14,993 profiles) and Pawpularity (9,912) starter datasets, license "Subject to Competition Rules": use inside the competition only, do not redistribute raw data; we ship only model coefficients and synthetic demo pets.
