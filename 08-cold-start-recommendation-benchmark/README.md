# Cold-Start Recommendation Benchmark

**Popularity won for new users.** On MovieLens 100K, hiding five already
rated movies raised its test NDCG@10 from 0.3708 to 0.3977. None of the
personalized methods beat popularity at one, three or five ratings.
For new movies, personalized genre matching scored 0.0650, above the
tied popularity list (0.0305) but below the genre prior (0.0982).

## Two cold-start questions

Cold start means recommending with limited interaction history. What can
one, three or five ratings tell us about a new user? Can we rank a new movie
from its genres before anyone has rated it in the training data?

NDCG@10 measures how close the first ten recommendations come to putting
every known hit at the top. Earlier hits earn more credit. A perfect ordering
scores 1. The [walkthrough](notebooks/experiment.ipynb) works through a
ten-slot example and reads only saved aggregates and figures.

```mermaid
flowchart TD
    A[Verify MovieLens ZIP] --> B[Hold out users]
    A --> C[Hold out movies independently]
    B --> D[Fit on training users]
    C --> E[Build profiles from training movies]
    D --> F[Select on validation users]
    E --> G[Select on validation movies]
    F --> H[Freeze and test on new users]
    G --> I[Freeze and test on new movies]
    H --> J[Aggregate metrics and paired intervals]
    I --> J
    F --> K[Local recommendation model]
```

## Data and setup

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) comes from
GroupLens at the University of Minnesota. This noncommercial research
benchmark follows the [original terms and format](https://files.grouplens.org/datasets/movielens/ml-100k/README).
Keep the archive, records, metadata and trained arrays private. Redistribution
requires separate permission. Cite F. Maxwell Harper and Joseph A. Konstan
(2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

The verified release has 100,000 unique user–movie ratings from 943 users
across 1,682 movies. All movies have ratings. Eighteen exact titles repeat
(18 extra rows), so movie IDs are the keys. No row has all 19 flags off.
Two have only the unknown flag. The loader ignores demographics.
See [cache instructions and checksums](data/README.md).

Run in PowerShell from this directory with Python 3.11. The CPU benchmark
needs no credentials. Installation and the first download need internet access.

```powershell
if (!(Test-Path .venv)) { py -3.11 -m venv .venv }
$python = ".\.venv\Scripts\python.exe"
& $python --version
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m pytest -q
& $python -m src.data
& $python -m src.train
```

Training regenerates [aggregate results](results/data.json), the four
figures and a [local model](models/README.md). To redraw the plots from
those aggregates alone, run `& $python -m src.plot`.

## What gets ranked?

Both experiments start with sorted IDs and seed 42. Independent random
streams handle entity splits, timestamps, ranking ties, random lists and
bootstrap draws. A held-out rating of 4 or 5 is relevant. We rank **every**
eligible movie. Unrated movies receive no gain because their relevance is
unknown. There is no negative sampling.

### A. A new user enters a familiar catalog

Training uses 79,039 ratings from 755 people and only the 1,654 movies
they rated. Validation and test each have 94 other users. Dropping movies
outside that catalog removes 21 validation and 8 test interactions.

1. Sort each history by rating timestamp. All 94 test users have some
   tied timestamps. A seeded permutation within each user resolves ties
   independently of stars and input order.
2. Reserve the first five ratings for onboarding. Only later positives
   earn credit, giving 5,386 validation and 5,808 test targets across users.
3. Reveal 0, 1, 3 or 5 slots. Hide **only** the visible movies from the
   ranking. Unrevealed slots stay eligible but cannot earn credit. This
   keeps the target fixed and leaves 1,654, 1,653, 1,651 or 1,649 candidates.
4. Require five slots, at least one later positive and at least ten
   remaining candidates at five ratings. All 94 users in each split
   qualify at every budget. Onboarding never changes the fitted model.

### B. A familiar user sees only new movies

An independent split assigns 1,346 movies to training and 168 each to
validation and test. Only the 81,773 training interactions build profiles
and genre statistics. During selection, rank the entire validation pool.
During testing, rank the entire separate test pool. New movies supply only
IDs and genres to the scorers. No held-out rating statistics enter them.

All 943 users have at least five training ratings. Requiring a positive
in the current pool excludes 66 validation and 77 test users. That leaves
877 validation users with 5,256 positives and 866 test users with 4,516.
This measures discovery within a new catalog. A mixed catalog would pose
a different question.

## Scoring and selection

- **Random** assigns uniform independent keys per user. **Popularity**
  counts training ratings of at least four per movie. A shared seeded
  permutation breaks score ties without favoring smaller IDs. For new
  movies popularity and item-based collaborative filtering (CF) both
  produce all-zero scores, so their lists match exactly.
- **Content** L2-normalizes each movie's 18 known genre flags. Sum the
  vectors weighted by `stars − 3`, normalize again and take the dot product
  with each movie vector. Three stars add nothing, low ratings subtract
  and missing genres give zero vectors. Empty, cancelling or uninformative
  profiles fall back to popularity for users or the prior for movies.
- **Item CF** takes cosine similarity between movie vectors of training
  stars with missing entries set to zero. Multiply by `c / (c + 10)` for
  `c` co-raters. Keep the strongest 20, 80 or 200 other movies per candidate.
  Sum retained similarities to visible movies weighted by `stars − 3` and
  divide by the sum of absolute weights across the prefix. This preserves
  similarity differences with just one rating. Zero weight or a constant
  CF signal falls back to popularity for standalone CF.
- **User hybrid** combines popularity, content and CF rank percentiles.
  Tied scores share their average rank, scaled as `(rank − 1) / (N − 1)`
  among N eligible movies. Constant inputs contribute zero. For each
  neighborhood size the weights are balanced (0.4, 0.2, 0.4), popular
  (0.6, 0.1, 0.3) or social (0.2, 0.1, 0.7). If personalization gives
  no signal, use popularity. At budget zero every personalized policy
  takes this fallback.
- **Genre prior** estimates each genre's positive fraction as
  `(positives + 20 × overall training fraction) / (ratings + 20)`.
  Each interaction counts once per active genre. Average the rates across
  a candidate's genres, using the overall fraction if none are known.
  **Movie blends** put 25%, 50% or 75% weight on content percentiles and
  the rest on prior percentiles.

The [fixed grids](src/config.py) allow every baseline except random to win.
Choose one user policy by mean validation NDCG@10 across 1, 3 and 5 ratings.
Choose one movie policy by validation NDCG@10. Exact ties favor the first
listed method, starting with popularity, then content, CF and hybrids for
users, or tied CF, prior, content and blends for movies. Smaller neighbor
counts come first, then weights in the order above. Freeze each choice and
its training statistics before testing. No validation refit.

## Test results

Each row averages over eligible users with equal weight. Precision is
hits divided by ten, recall is hits divided by all relevant targets, and
hit rate is the fraction of users with at least one hit. NDCG sums
`1 / log₂(rank + 1)` for hits at ranks 1–10 and divides by the sum for
hits at the first `min(10, number of targets)` ranks. Coverage counts
distinct recommended IDs across users divided by the full task catalog.
All five measures use ten unique unseen recommendations.

### New users

Validation favored popularity (0.3546) over the strongest hybrid (0.2902)
and CF (0.2636). The table and curves show the best validation setting
in each family. All grid results are in [data.json](results/data.json).

| Ratings | Popularity | Hybrid | CF | Content | Random |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.3708 | 0.3708 | 0.3708 | 0.3708 | 0.0408 |
| 1 | 0.3765 | 0.3060 | 0.2528 | 0.1458 | 0.0409 |
| 3 | 0.3867 | 0.3349 | 0.2601 | 0.0914 | 0.0409 |
| 5 | 0.3977 | 0.3576 | 0.3216 | 0.0948 | 0.0409 |

These are mean NDCG@10 scores. At five ratings, CF with 200 neighbors
found a larger fraction of the targets (recall 0.0929 versus 0.0784)
despite scoring lower on NDCG.

![Test NDCG and recall by visible ratings](results/figures/new_users.png)

The selected policy uses only the IDs of rated movies to remove them.
Its NDCG gains over zero ratings were +0.0058, +0.0159 and +0.0270.
**Compared with popularity given the same visible IDs the gain is zero**
at every budget. The selected list is the baseline itself.

| Ratings | Recall | Precision | Hit rate | Coverage |
|---:|---:|---:|---:|---:|
| 0 | 0.0724 | 0.3500 | 0.8617 | 0.60% |
| 1 | 0.0733 | 0.3574 | 0.8617 | 0.67% |
| 3 | 0.0769 | 0.3670 | 0.8723 | 0.73% |
| 5 | 0.0784 | 0.3777 | 0.8723 | 0.79% |

### New movies

Content won validation at 0.0756, just ahead of the 75% content blend
at 0.0748. The prior moved from 0.0221 on validation to 0.0982 on test.
The 25% content blend scored highest on test (0.1136). Switching to it
after seeing this result would invalidate the comparison.

| Method | NDCG | Recall | Precision | Hit rate |
|---|---:|---:|---:|---:|
| Random | 0.0506 | 0.0657 | 0.0328 | 0.2691 |
| Popularity / CF | 0.0305 | 0.0372 | 0.0288 | 0.2182 |
| Genre prior | 0.0982 | 0.1313 | 0.0725 | 0.4815 |
| Selected content | 0.0650 | 0.0865 | 0.0433 | 0.3187 |

![Test NDCG for new movies including all blends](results/figures/new_movies.png)

Content reached 125 of 168 new movies (74.40%) across all lists.
The prior showed the same ten to everyone (5.95%). Coverage alone says
little about relevance, as the random reference illustrates.

![Catalog coverage for both tasks](results/figures/coverage.png)

### Uncertainty and limitations

The primary paired NDCG differences use 5,000 seeded resamples of users
with replacement. Each draw preserves both scores for each sampled user.
The 2.5th and 97.5th percentiles give a 95% interval. For new users,
all four comparisons with popularity are exactly zero [0, 0]. For new
movies, selected content minus the genre prior is **−0.0332**
[−0.0446, −0.0219]. A secondary comparison with tied popularity gives
+0.0345 [+0.0258, +0.0431]. The extra comparisons in `secondary` are
descriptive and were added after inspecting the primary results.

![Paired differences with 95 percent intervals](results/figures/differences.png)

These intervals condition on the fitted models, split and tie order.
They miss variation from changing the movie pool or training population.
An interval spanning zero would leave the direction uncertain. The
different validation and test outcomes caution against generalizing
from one split.

These are simulated entity holdouts. There is no global release timeline.
Rating time can differ from viewing time, and tied timestamps obscure
the actual order. This historical dataset contains active raters.
Exposure affects which movies get rated, and users choose what to rate.
An unobserved movie might be loved if shown. Offline gains cannot establish
that asking for ratings improves real user satisfaction.

## Local recommendations

```powershell
& $python -m src.recommend --json examples/single.json --top-k 10
& $python -m src.recommend --batch examples/batch.json --output results/recommendations.json
```

A [single profile](examples/single.json) has exactly one `ratings` array
of objects like `{"movie_id": 1, "rating": 5}`. IDs must be distinct
integers in the training catalog. Stars are integers from 1 to 5. An empty
array is valid. The [batch](examples/batch.json) is a nonempty array of
profiles in response order. Its second profile matches the single example.

The CLI returns the method, a fallback flag and ranked movie IDs with
scores. For the selected popularity policy, scores count positive training
ratings. Its fallback flag is false even with no history because popularity
is already the primary method. Rated IDs are excluded. Choose a positive
`--top-k` (default 10) no larger than the remaining catalog.

Inputs use UTF-8 JSON up to 1 MiB. Batches allow up to 100,000 returned
recommendations. Choose a **fresh** JSON filename directly under
`results/` each time. The aggregate file is reserved and existing files
are protected. Keep private requests and responses in ignored locations.

## Execute the walkthrough

```powershell
& $python -m ipykernel install --prefix .venv --name python3
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
& $python -m jupyter nbconvert --to notebook --execute notebooks/experiment.ipynb --output executed.ipynb --output-dir .venv --ExecutePreprocessor.timeout=600
```

The executed copy stays in the local environment. The public notebook
has no outputs or machine paths.
