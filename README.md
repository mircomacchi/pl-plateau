# Is my powerlifting plateau normal?

**After three meets without a new best total, about half of the lifters who keep competing beat it within the next three.**

**[Open the calculator](https://mircomacchi.github.io/pl-plateau/)**

Author: Mirco Macchi

Every powerlifter wants to beat their best total (squat, bench press and deadlift added together). At some point it stops happening, for one meet or for many. I wanted to know when this is normal and when it is not, so I followed 208,160 lifters through their raw full power meets since 2012, using the public [OpenPowerlifting](https://www.openpowerlifting.org) data.

![Line chart with two falling lines: the chance of a new PR at the next meet falls from 66% just after a PR to 16% after five meets without one. Within three meets it falls from 90% to 33%](images/stalls.png)

*Figure 1: Chance of a new personal record (PR) in the total, by number of meets in a row without one. The estimates (Kaplan-Meier) also use lifters who have no later meets yet. The bands are 95% intervals.*

## Findings

- **One meet without a PR is common.** After it, 55% of lifters set a PR at the next meet and 80% within the next three.
- **The chance falls with every meet.** At the next meet it is 40% after two meets without a PR, 28% after three and 21% after four.
- **How close the last total was matters as much as the number of meets.** After three meets without a PR, 46% of lifters set one at the next meet if their last total was within 2% of their best. If it was more than 10% below, 7% did.

![Line chart: chance of a PR at the next meet by number of meets without one, with one line for each distance of the last total from the best. After three meets it is 46% if the last total was within 2% of the best, 27% at 2 to 5% below, 14% at 5 to 10% below and 7% at more than 10% below](images/distance.png)

*Figure 2: Chance of a PR at the next meet, by distance of the last total from the best. Meets after a bomb-out are left out. The last point includes every meet from the fifth on, so it also contains very long plateaus.*

These data cannot say whether a long plateau itself makes a PR harder. Lifters who improve fast set a PR and leave the group early. Those who remain are more often lifters who improve slowly.

## Calculator

The calculator gives the chance of a PR at the next one, two and three meets for a lifter with your age, level, history and plateau. [Open it here](https://mircomacchi.github.io/pl-plateau/), or download this repository and open `web/index.html`. It works in kilograms or pounds, and nothing you type leaves the page.

## Can it be predicted?

I fitted a logistic model on meets up to 2023 and tested it once on 253,782 meets from 2024 to 2026. It uses only what the lifter knows before the meet.

Log loss says how wrong the predicted chances are, so lower is better. AUC says how well a method ranks lifters: 0.5 is guessing and 1 is perfect.

| Method | Log loss | AUC |
|---|---|---|
| Same rate for everyone | 0.650 | 0.50 |
| Number of meets without a PR | 0.611 | 0.62 |
| Logistic model | 0.567 | 0.72 |
| Gradient boosting | 0.564 | 0.73 |

The logistic model is better than the number of meets alone (difference in log loss -0.043, 95% interval -0.044 to -0.042). Gradient boosting is slightly better still. I kept the logistic model because its formula fits in a web page.

The predicted chances are close to what happened, except for the lifters with the lowest chance. In the lowest tenth the model predicts a PR at the next meet for 19% of them, and 21.5% set one. Within three meets it predicts 39%, against 44%. For these lifters the calculator is a little too pessimistic.

An AUC of 0.72 also means that a single result remains hard to predict.

## Checks

- **Namesakes.** The data identify lifters by name. I removed 9,056 names that seem to mix two people. With only the meets that have a recorded age, all the numbers in Figure 1 change by less than 1 point.
- **Drug-tested meets only.** The numbers change by at most 1 point.
- **Dots instead of kilograms.** A PR in Dots, which corrects for body weight, is slightly less frequent: 38% instead of 40% after two meets, 27% instead of 28% after three.
- **Lifters who stop.** After a PR, 69% compete again within two years. After three meets without one, 73% do. The lowest number is after the first total: 49%. Giving more weight to lifters who look like those who stop changes the chance at the next meet by 2 points or less.

## Related work

[DA-401](https://github.com/escanod1/DA-401) studied what predicts a new best after a first plateau of two meets, in 10,792 drug-tested lifters. [DataSci26](https://github.com/zacewing/DataSci26) compared the next meet after a flat trend and after other trends. This project gives the chance for each number of meets without a PR, tests the forecast on later years, and has a calculator.

## Limits

- The data have results, not training, injuries or goals. They cannot say what ends a plateau.
- All the numbers are for lifters who compete again. Those who stop may have had a lower chance, in ways that the data do not show.
- A PR here is a higher total in a raw full power meet. A lifter can have a PR in one lift, or after losing weight, and still count as being in a plateau.
- The first total in the data is the starting point and does not count as a PR. After it, 80% beat it at the next meet. Older meets may be missing.

The plan, written before the results, and the later changes are in [PROTOCOL.md](PROTOCOL.md).

## Run it

Download the [bulk CSV](https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html) and unzip it into `data/`. It makes a folder with the date in its name. I used the export of 26 December 2026 (revision a3d94123). Newer exports have other names and give slightly different numbers.

```bash
uv sync
uv run python -m pl_plateau.report data/openpowerlifting-2026-12-26/openpowerlifting-2026-12-26-a3d94123.csv
uv run python -m pl_plateau.figure
uv run pytest
```

The tables are in `results/`.

## Data

This project uses data from [OpenPowerlifting](https://www.openpowerlifting.org), which are in the public domain. The code is under the MIT licence.

See also [pl-weight-classes](https://github.com/mircomacchi/pl-weight-classes), on moving up a weight class.
