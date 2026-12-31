# Protocol

Written before looking at any result on personal records (31 December 2026).

## Question

A lifter has not beaten their best total for some meets. How likely are they to beat it at the next meet, and within the next two or three?

## Data

OpenPowerlifting, export of 26 December 2026. Full power meets (squat, bench press and deadlift), raw equipment, men and women. Earlier meets are used for the history. Only meets from 1 January 2012 are used as outcomes.

## Definitions

- **Personal record (PR):** a total higher than every earlier raw full power total of the same lifter. The first valid total is the starting point, not a PR.
- **Stall of k meets:** k meets in a row, after the last PR or the first total, without a new PR. A meet without a valid total counts as a meet without a PR.
- One row per lifter and day. If a lifter has several rows on the same day, the highest total is kept.
- Removed: no-shows, doping disqualifications, unsanctioned meets, and names that seem to mix two people (two sexes, birth years more than 2.5 years apart, or two meets on the same day).
- Token meets (a best lift under half of the lifter's earlier best in that lift) are removed.

## Analysis

1. Kaplan-Meier estimate of the number of further meets until a PR, starting after 1, 2, 3, 4 and 5 or more meets without one. A lifter who has no further meets is censored.
2. Logistic regression for a PR at the next meet. It uses only what the lifter knows before that meet: length of the stall, months since the best total, how far the last total was from it, age, sex, experience, level and months until the next meet.
3. The model is fitted on meets up to 2023 and tested once on meets from 2024 to 2026. It is compared with a constant rate, with the stall length alone, and with gradient boosting.

The model is useful if its log loss on the test years is lower than with the stall length alone, with a 95% interval (bootstrap by lifter) that excludes zero.

## Checks

- Only lifters with a recorded and consistent age, to reduce the effect of namesakes.
- Only drug-tested meets.
- Weights for the probability of competing again, because lifters who stop are not seen.
- PR in Dots instead of kilograms.

## What this cannot show

The data have no training, injuries or goals. The results describe what happened to similar lifters. They do not say what ends a stall.

## Changes after the first run

- The table by distance of the last total from the best (Figure 2 of the README) was added after seeing that this was the strongest input of the model.
- The chance within two and three meets for a single lifter was added for the calculator. It uses one logistic model for each meet ahead, and it was tested on the same years.
- The group with no meets since the best total first mixed lifters after a real PR with lifters after their first total. The first total is not a PR, so the two are now separate. After a real PR the chance at the next meet is 66%. For the mixed group it was 72%.
- The last group was planned as "5 or more". Because each plateau is counted when it first reaches the length, it was in practice almost only plateaus of exactly 5 meets (3,638 of 3,670). It is now called 5. The rate over all meets from the fifth on is 9.7%, and the calculator uses this one.
- The share of lifters who compete again within two years is reported next to the weighted results.
