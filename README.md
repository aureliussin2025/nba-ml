# NBA Player Points Regression

An end-to-end machine learning project that evaluates how well a linear
regression model predicts an NBA player's points from recent form, rest, and
game location.

The project retrieves game logs from the NBA Stats API, builds chronological
features with pandas and NumPy, trains a scikit-learn model, compares it with a
rolling-average baseline, and exposes the evaluation metrics through FastAPI.

## What the project does

1. Accepts an NBA player's full name and returns the player's NBA ID.
2. Downloads that player's regular-season game logs for four seasons.
3. Builds one training example for every appearance after the first five in
   each season.
4. Trains a multiple linear regression model on the 2022-23, 2023-24, and
   2024-25 seasons.
5. Evaluates it on the unseen 2025-26 season.
6. Compares the model's mean absolute error (MAE) with a five-game rolling
   average baseline.
7. Produces an actual-versus-predicted points graph.

```text
NBA Stats API
     |
     v
pandas game logs -> feature engineering -> linear regression
                                              |
                                              v
                              MAE comparison + graph + FastAPI
```

## Model design

The prediction target is the number of points scored in the current game.

| Feature | Meaning | Encoding |
| --- | --- | --- |
| `avg_last_5` | Average points across the player's previous five appearances | Number of points |
| `time_between_games` | Days since the player's previous appearance | Number of days |
| `home_or_away` | Location of the current game | Away = `0`, home = `1` |

The five games used by `avg_last_5` do not include the game being predicted.
This prevents the target value from leaking into the model's inputs.

The baseline prediction is simply `avg_last_5`. Comparing the regression with
this baseline answers a useful question: does combining all three features add
value beyond predicting that the player will continue their recent scoring
form?

## Evaluation

The split is chronological rather than random:

| Purpose | Seasons |
| --- | --- |
| Training | 2022-23, 2023-24, 2024-25 |
| Testing | 2025-26 |

MAE is reported in points. For example, an MAE of `8.0` means that a model's
predictions differ from the player's actual scoring by eight points on average.
Both model and baseline MAE values are calculated on exactly the same test
games.

### Held-out test results

The following results were generated on September 4, 2026 using the four
players selected before evaluating the model. Every value comes from the
unseen 2025-26 season.

| Player | Test games | Model MAE | Baseline MAE | MAE reduction | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anthony Edwards | 56 | 8.148 | 8.764 | 0.616 | 7.0% |
| Shai Gilgeous-Alexander | 63 | 5.738 | 5.940 | 0.202 | 3.4% |
| Devin Booker | 59 | 5.996 | 6.641 | 0.644 | 9.7% |
| Jalen Brunson | 69 | 6.456 | 7.090 | 0.634 | 8.9% |
| **All players (game-weighted)** | **247** | **6.547** | **7.069** | **0.522** | **7.4%** |

The regression achieved a lower MAE than the rolling baseline for all four
players. Across all 247 test games, it reduced the average error by 0.522
points per game, or 7.4%. It also produced a smaller absolute error than the
baseline in 136 of 247 individual games (55.1%).

This is a modest but consistent improvement for the selected players. It
suggests that combining recent scoring, time since the player's previous
appearance, and game location adds some predictive value beyond the five-game
average alone. It does not establish statistical significance or guarantee
that the result generalises to other player types.

![Anthony Edwards actual points, regression predictions, and rolling-average baseline](actual_vs_predicted.png)

## Project structure

```text
nba-ml/
|-- main.py                 # FastAPI routes
|-- linear_regression.py    # Data collection, training, and evaluation
|-- features.py             # Chronological feature construction
|-- models.py               # Pydantic response models
|-- graph.py                # Evaluation graph generation
|-- requirements.txt        # Python dependencies
`-- actual_vs_predicted.png # Example output for Anthony Edwards
```

## Setup

Python 3.10 or newer is recommended.

```powershell
cd C:\Users\aurel\nba-ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The application fetches data from `stats.nba.com` at runtime, so it requires an
internet connection. The unofficial NBA endpoints can occasionally be slow or
rate-limited.

## Run the API

Start the development server:

```powershell
python -m uvicorn main:app --reload
```

Open the interactive API documentation at
<http://127.0.0.1:8000/docs>.

### Find a player ID

```http
GET /nba-ml/player_name?name=Anthony%20Edwards
```

Example response:

```json
{
  "id": 1630162
}
```

### Evaluate a player

```http
GET /nba-ml/player_id?id=1630162
```

Response shape:

```text
{
  "model_mae": <number>,
  "baseline_mae": <number>
}
```

The player must have at least six regular-season appearances in every season
from 2022-23 through 2025-26.

## Generate the graph

Run:

```powershell
python graph.py
```

Enter a player ID when prompted. The script prints the metrics and the first
few evaluation rows, displays the graph, and saves it as
`actual_vs_predicted.png`.

## Current limitations

- Every evaluation makes four live NBA API requests and retrains the model.
- Players without sufficient data in all four selected seasons are rejected.
- The model uses only three simple features and does not account for minutes,
  injuries, opponent strength, roster changes, or player availability.
- The FastAPI endpoint exposes evaluation metrics; it does not yet return a
  true next-game prediction.
- The graph title is currently hard-coded for Anthony Edwards even if another
  player ID is entered.
- There are not yet automated tests for feature alignment or data leakage.

## Possible next steps

- Resolve player details dynamically so graphs use the selected player's name.
- Cache downloaded game logs instead of calling the NBA API on every request.
- Add tests for chronological ordering, feature/target alignment, and leakage.
- Save trained models and separate training from prediction.
- Add an endpoint that builds the latest feature row and returns a genuine
  next-game prediction.

This project is for learning and model evaluation, not betting or financial
advice.
