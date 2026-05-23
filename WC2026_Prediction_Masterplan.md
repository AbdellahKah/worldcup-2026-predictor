# 🏆 FIFA World Cup 2026 — DataCamp Prediction Competition
## Full Project Masterplan — Targeting First Place

> **Deadline:** June 11, 2026 at 09:00 UTC  
> **Platform:** DataCamp DataLab (Python notebook)  
> **Goal:** Predict all 104 matches across group stage + knockout rounds

---

## 📋 Table of Contents

1. [Competition Rules & Scoring](#1-competition-rules--scoring)
2. [Data Available](#2-data-available)
3. [Point Value Analysis — Where the Competition Is Won](#3-point-value-analysis--where-the-competition-is-won)
4. [Overall Architecture](#4-overall-architecture)
5. [Module 1 — Goals & Scoreline (Dixon-Coles)](#5-module-1--goals--scoreline-dixon-coles)
6. [Module 2 — Bracket Simulation (Monte Carlo)](#6-module-2--bracket-simulation-monte-carlo)
7. [Module 3 — Corners](#7-module-3--corners)
8. [Module 4 — Yellow Cards](#8-module-4--yellow-cards)
9. [Module 5 — Red Cards](#9-module-5--red-cards)
10. [Module 6 — Penalties (Knockout)](#10-module-6--penalties-knockout)
11. [Dark Horse Strategy](#11-dark-horse-strategy)
12. [External Data Sources](#12-external-data-sources)
13. [Key Libraries & Repos](#13-key-libraries--repos)
14. [Feature Engineering Checklist](#14-feature-engineering-checklist)
15. [Calibration & Validation Strategy](#15-calibration--validation-strategy)
16. [Portfolio / Bracket Game Theory](#16-portfolio--bracket-game-theory)
17. [Implementation Roadmap](#17-implementation-roadmap)
18. [Watch List — Dark Horses 2026](#18-watch-list--dark-horses-2026)
19. [Common Pitfalls to Avoid](#19-common-pitfalls-to-avoid)

---

## 1. Competition Rules & Scoring

### Match Phases

- **Group Stage (matches 1–72):** 48 teams across 12 groups of 4. Each team plays the other 3 in their group once. Top teams from each group advance.
- **Knockout Stage (matches 73–104):** Round of 32 → Round of 16 → Quarter-finals → Semi-finals → Third-place playoff → Final. Single elimination.

### What to Predict Per Match

| Field | Group Stage | Knockout Stage |
|---|---|---|
| `home_goals` | ✅ | ✅ |
| `away_goals` | ✅ | ✅ |
| `corners` | ✅ | ✅ |
| `yellow_cards` | ✅ | ✅ |
| `red_cards` | ✅ | ✅ |
| `winning_team` (`home`/`away`/`draw`) | ✅ | ❌ |
| `matchup` (both team names) | ❌ | ✅ |
| `match_winner` (`home`/`away`) | ❌ | ✅ |
| `penalties` (`True`/`False`) | ❌ | ✅ |

> ⚠️ For knockout scores: predict result after 90 min + extra time. Penalty shootout NOT included.  
> ⚠️ Empty/None values score 0 — every field must be filled.

### Scoring System

| Category | Condition | Points |
|---|---|---|
| Score | Exact scoreline | 25 |
| Score | Correct goal difference, wrong score | 10 |
| Score | Correct total goals, wrong score | 10 |
| Corners | Exact number | 10 |
| Corners | Off by ±2 | 5 |
| Yellow cards | Exact number | 10 |
| Yellow cards | Off by ±1 | 5 |
| Red cards | Exact number | 5 |
| Winning team *(group only)* | Correct | 40 |
| Matchup *(knockout only)* | Both teams correct | 20 |
| Matchup *(knockout only)* | One team correct | 10 |
| Match winner *(knockout only)* | Correct | 20 |
| Penalties *(knockout only)* | Correct | 5 |

### Round Multipliers

| Round | Multiplier |
|---|---|
| Group stage | ×1 |
| Round of 32 | ×1 |
| Round of 16 | ×2 |
| Quarter-final | ×4 |
| Semi-final | ×8 |
| Third-place playoff | ×8 |
| **Final** | **×16** |

---

## 2. Data Available

### Provided by DataCamp

**`data/group_fixtures.csv`** — 72 group stage matches
| Column | Description |
|---|---|
| `match_id` | Unique match identifier |
| `group` | Group letter (A–L) |
| `home_team` | Home team name |
| `away_team` | Away team name |
| `date` | Match date (UTC) |
| `venue` | Stadium and city |

**`data/knockout_slots.csv`** — 32 knockout matches
| Column | Description |
|---|---|
| `match_id` | Unique match identifier |
| `round` | Round name (e.g. `Quarter-final`) |
| `multiplier` | Score multiplier for this round |
| `slot_home` | Home team slot description (e.g. `Winner Group A`) |
| `slot_away` | Away team slot description |

### External Data (Bring Your Own)
- Historical international match results
- FIFA rankings (monthly snapshots)
- Player-level squad data
- WC-specific match statistics (corners, cards, per-tournament)
- Betting market odds (calibration signal)

---

## 3. Point Value Analysis — Where the Competition Is Won

### Maximum Points Per Match by Round

| Prediction | Group (×1) | R16 (×1) | QF (×4) | Semi (×8) | Final (×16) |
|---|---|---|---|---|---|
| Exact score | 25 | 25 | 100 | 200 | **400** |
| Correct GD / total goals | 10 | 10 | 40 | 80 | **160** |
| Winning team / winner | 40 / 20 | 20 | 80 | 160 | **320** |
| Corners exact | 10 | 10 | 40 | 80 | **160** |
| Corners off by 2 | 5 | 5 | 20 | 40 | **80** |
| Yellow cards exact | 10 | 10 | 40 | 80 | **160** |
| Yellow cards off by 1 | 5 | 5 | 20 | 40 | **80** |
| Red cards exact | 5 | 5 | 20 | 40 | **80** |
| Matchup both correct | — | 20 | 80 | 160 | **320** |
| Matchup one correct | — | 10 | 40 | 80 | **160** |
| Penalties correct | — | 5 | 20 | 40 | **80** |
| **Max total** | **~115** | **~115** | **~460** | **~920** | **~1,840** |

### Key Insight
> The **Final alone** is worth more points (~1,840 max) than all 72 group stage matches combined (~8,280 max but spread across many hard predictions). Nailing the bracket — getting the right teams to the right rounds — is the single highest-ROI activity.

**Priority order for model quality investment:**
1. Knockout bracket simulation (matchup correctness × multiplier)
2. Exact scoreline for QF, SF, Final
3. Corners & yellow cards for QF, SF, Final
4. Group stage winning team (40 pts × 72 matches = 2,880 pts max)
5. Group stage exact scores
6. Everything else

---

## 4. Overall Architecture

```
Raw Data (historical results + FIFA rankings + squad stats + betting odds)
         │
         ▼
  Feature Engineering
  (attack/defense strength, form, squad level, home boost, rivalry H2H)
         │
         ▼
  ┌──────────────────────────────────────────────────────┐
  │              PREDICTION MODULES                       │
  │                                                      │
  │  [1] Dixon-Coles Poisson  →  home_goals, away_goals  │
  │  [3] Poisson Regression   →  corners                 │
  │  [4] Neg-Binomial Reg.    →  yellow_cards            │
  │  [5] Always 0             →  red_cards               │
  │  [6] Logistic Regression  →  penalties               │
  └──────────────────────────────────────────────────────┘
         │
         ▼
  Monte Carlo Tournament Simulation
  (100,000 runs → most likely team per knockout slot)
         │
         ▼
  Betting Market Calibration
  (adjust probabilities where market disagrees with model)
         │
         ▼
  Dark Horse Portfolio Decisions
  (deliberate strategic picks for 1–2 bracket upsets)
         │
         ▼
  Final Prediction DataFrame (104 rows × all required columns)
```

---

## 5. Module 1 — Goals & Scoreline (Dixon-Coles)

### Why Dixon-Coles

Standard Poisson regression models each team's goals independently. But football scores are correlated — a 0-0 result is more common than independence would predict, and a 1-1 is underestimated. Dixon-Coles (1997) corrects this with a `τ` (tau) correction factor applied to low-scoring outcomes (0-0, 1-0, 0-1, 1-1).

### Mathematical Core

For a match between Home team `i` and Away team `j`:

```
λ_home = exp(α_i + β_j + γ)   # expected home goals
μ_away = exp(α_j + β_i)        # expected away goals

where:
  α_i = attack parameter of team i
  β_j = defense parameter of team j  (negative = strong defense)
  γ   = home advantage parameter (global)
```

The Dixon-Coles correction for low scores:

```python
def tau(x, y, lambda_, mu, rho):
    if x == 0 and y == 0: return 1 - lambda_ * mu * rho
    elif x == 0 and y == 1: return 1 + lambda_ * rho
    elif x == 1 and y == 0: return 1 + mu * rho
    elif x == 1 and y == 1: return 1 - rho
    else: return 1.0
```

`ρ` (rho) is estimated from the data — typically small negative (~-0.1), correcting for the over-representation of draws.

### Time-Decay Weighting

Recent matches must count more. Apply exponential decay:

```python
import numpy as np

def time_weight(date, half_life_days=180):
    days_ago = (pd.Timestamp.today() - pd.to_datetime(date)).days
    return np.exp(-np.log(2) * days_ago / half_life_days)
```

**Recommended half-life:** 180 days (6 months). This means:
- A match from today: weight = 1.0
- A match from 6 months ago: weight = 0.5
- A match from 18 months ago: weight = 0.125

**Training window:** Use only the last **24–30 months** of international results. Beyond that, team compositions have changed enough that older data adds noise, not signal.

### Using the `bpl` Library (Recommended)

```python
import bpl
import pandas as pd

# df must have columns: home_team, away_team, home_goals, away_goals, date
df_train = pd.read_csv("international_results_filtered.csv")

# Optional team-level covariates (FIFA ranking, squad club level, etc.)
df_X = pd.read_csv("team_covariates.csv")  # columns: team, fifa_rank, squad_level, ...

model = bpl.BPLModel(data=df_train, X=df_X)
model.fit(seed=42)

# Predict scoreline probability matrix for any matchup
score_matrix = model.score_n_goals_proba(n=10, home_team="Morocco", away_team="France")
# Returns 10×10 matrix: P(home=i, away=j) for i,j in 0..9

# Most likely scoreline
import numpy as np
most_likely = np.unravel_index(score_matrix.argmax(), score_matrix.shape)
# e.g. (1, 0) → predict 1-0 home win
```

### Getting the Exact Scoreline Prediction

Don't just take the mode of the distribution. Consider:
- **Mode** = maximizes exact score points (25 pts)
- **Partial credit** = correct goal difference or total goals earns 10 pts

The optimal choice balances expected points across the distribution. For most matches, the mode of a bivariate Poisson is the right call. For very uncertain matches (close λ/μ), a 1-1 draw is often the highest expected-value prediction.

### Handling Knockout Matches

For R16 onward, scores can go to extra time. Normal time still produces a result, but teams play more conservatively knowing extra time is available. Practical adjustment: **slightly lower λ and μ for knockout matches** (estimated -0.15 to -0.2 goals per team vs. equivalent group stage match).

---

## 6. Module 2 — Bracket Simulation (Monte Carlo)

### Why You Need This

Knockout matchups are unknown in advance — they depend on who qualifies and from which position. You can't model "QF match 1" without first simulating who gets there. A bracket simulation does this rigorously.

### Algorithm

```
For simulation run s = 1 to 100,000:
  1. For each group stage match: sample scoreline from DC distribution
  2. Compute group standings (points, GD, goals scored as tiebreakers)
  3. Determine which 2–3 teams advance from each group
  4. Slot advancing teams into R32 bracket per FIFA rules
  5. For each knockout match: sample scoreline; if tied after 90 min, simulate ET/penalties
  6. Record which team wins each slot at every stage

After 100,000 runs:
  - For each knockout slot: pick the team that appears most frequently
  - Compute confidence: frequency / 100,000
```

### Simulation Output Per Slot

```python
# Example output structure
knockout_predictions = {
    "QF_1": {"home": "France",  "home_prob": 0.34, "away": "Morocco", "away_prob": 0.21},
    "QF_2": {"home": "Brazil",  "home_prob": 0.41, "away": "USA",     "away_prob": 0.19},
    # ...
    "FINAL": {"home": "France", "home_prob": 0.28, "away": "Brazil",  "away_prob": 0.22},
}
```

### Ready-Made Resource

`github.com/zvizdo/fifa-wc-2026-simulation` — already implements this full pipeline for WC 2026:
- Dixon-Coles correction
- 100,000 WC 2026 simulations
- Group stage → knockout bracket resolution
- Stage-by-stage matchup probability output

Use this as the base engine and plug in your calibrated DC model parameters.

### Tie-Breaking Rules (Critical to Get Right)

FIFA group stage tiebreakers in order:
1. Points (3 for win, 1 for draw, 0 for loss)
2. Goal difference
3. Goals scored
4. Points in H2H matches
5. Goal difference in H2H matches
6. Goals scored in H2H matches
7. FIFA ranking (if still tied)

Getting this wrong = wrong teams advance = wrong knockout matchup predictions = massive point loss at multiplied rounds.

---

## 7. Module 3 — Corners

### Statistics
- WC historical average: **~9–10 corners per match**
- Range: typically 5–15, with a Poisson-like distribution centered around 9.5
- Higher in possession-heavy vs. defensive low-block matchups

### Feature Engineering

Per-team features:
- `avg_corners_forced` (attacking — how many corners does this team earn per game)
- `avg_corners_conceded` (defensive — how many does this team give up)
- `style_index` — high press teams (Germany, Spain, Portugal, Brazil, England) force more corners
- `defensive_block_index` — compact low-block teams (Morocco, Japan, Iran) concede fewer corners

Match-level expected corners:
```python
expected_corners = (home_avg_forced + away_avg_conceded) / 2 
                 + (away_avg_forced + home_avg_conceded) / 2
# Adjust for match importance (knockout = slightly fewer corners, more cautious play)
```

### Prediction Strategy

Fit a Poisson regression. Report the **mode** (most likely count). Since off-by-2 earns 5 pts, you want the prediction closest to the true value's center of mass.

Default safe predictions:
- Balanced matchups: **9 or 10**
- High-press vs. low-block: **7 or 8** (less corners when one team defends deep)
- Two attacking teams: **11 or 12**

---

## 8. Module 4 — Yellow Cards

### Statistics
- WC historical average: **~3–4 yellow cards per match**
- Knockout matches: **~4–5** (higher stakes, more tactical fouls)
- Group stage dead rubbers (3rd match, result already decided): **~2–3**

### Feature Engineering

```python
features = [
    'home_avg_yellows_last_10',      # team's disciplinary history
    'away_avg_yellows_last_10',
    'match_importance',              # group stage=1, R32=1.5, R16=2, QF=3, SF=4, Final=5
    'predicted_goal_diff',           # closer game = more fouling = more cards
    'home_is_underdog',              # underdogs foul more
    'is_rivalry',                    # historical derbies produce more cards
]
```

### Model

Use **Negative Binomial regression** (better than Poisson for overdispersed count data). Target: total yellows in the match.

Off-by-1 earns 5 pts, so you're almost guaranteed partial credit on every match if calibrated correctly. Consistency here = significant accumulated points.

---

## 9. Module 5 — Red Cards

### Statistics
- WC average: **~0.15 red cards per match** (about 1 every 6–7 matches)
- Probability of 0 reds: ~86%
- Probability of 1 red: ~12%
- Probability of 2+ reds: ~2%

### Prediction Strategy

**Always predict 0.** The expected value calculation:

```
E[points | predict 0] = 0.86 × 5 + 0.14 × 0 = 4.3 pts per match
E[points | predict 1] = 0.12 × 5 + 0.88 × 0 = 0.6 pts per match
```

Predicting 0 is ~7× more valuable in expectation. This is not a modelling decision — it is a pure probability calculation.

> Exception: If there is a known high-tension rivalry match (e.g., a team with a suspended player returning, a historically violent fixture), you might consider predicting 1, but the math rarely supports this.

---

## 10. Module 6 — Penalties (Knockout)

### Statistics
- WC knockout matches: roughly **25–30% go to penalties** after a draw
- Probability of a draw in knockout (after 90 min): ~25–30%
- Conditional on a draw: ~40–50% go to penalties (rest decided in extra time)
- Overall penalty probability per knockout match: ~12–15%

### Strategy

**Default: predict `False` for all knockout matches.** Expected value:

```
E[points | predict False] = 0.85 × 5 = 4.25 pts
E[points | predict True]  = 0.15 × 5 = 0.75 pts
```

### Exception

For certain knockout matchups where teams are **evenly matched** and **historically defensive** (think Portugal vs. France, Argentina vs. Brazil), you may want to flag `True`. Look at:
- Are both teams defensively solid? (low DC expected goals)
- Are they historically prone to 0-0 / 1-1 draws?
- Is your DC model giving close to 50/50 with λ < 1.2 for both teams?

---

## 11. Dark Horse Strategy

### Why Models Fail at Dark Horses

Every model is backward-looking. It estimates team strength from historical results. Dark horses win through:

1. **Generational peak** — players reaching their personal best simultaneously
2. **Tactical revolution** — a new coach deploying a system opponents haven't seen
3. **Tournament cohesion** — a tight unit beats technically superior assembled squads
4. **Host / crowd effect** — systematic and measurable but underweighted by models
5. **Variance exploitation** — knockout football at 90 minutes is high-variance

Examples:
- **Morocco 2022**: Regragui appointed August 2022. His 5-4-1 low block had never been played against. Hakimi + Ounahi + En-Nesyri all at simultaneous peak.
- **Turkey 2002**: Senol Güneş, tactical underdog, beat Japan (hosts) and Senegal in knockouts.
- **Croatia 2018**: Modric's Ballon d'Or year. Rakitic + Kovačić had played together for years. Survived 3 extra-time games.
- **South Korea 2002**: Co-hosts. Hiddink system. Beat Spain, Italy, Portugal.

### The 5 Fixes

#### Fix 1: Shrink Training Window + Heavy Time Decay
- Max 24 months of data
- Half-life: 180 days (exponential decay)
- A coach change resets the team — only use results under the current manager if he's been in charge > 12 months

#### Fix 2: Squad Club Level as Covariate
Add to DC model:
```python
team_covariates = {
    'fifa_ranking': int,            # lower = better
    'avg_club_ranking': float,      # weighted avg league tier of each player
    'pct_top5_league': float,       # % of starters in PL/LaLiga/Bundesliga/SA/L1
    'pct_champions_league': float,  # % of squad playing UCL this season
    'avg_squad_age': float,         # peak = 26–28
    'manager_tenure_months': int,   # longer = more cohesion
    'qualifying_form': float,       # pts per game in qualifying
}
```

#### Fix 3: Betting Market Calibration
Pre-tournament odds encode scouting, injury news, and squad depth beyond what results alone show.

```python
# Example calibration approach
model_prob = dc_simulation_probs['Morocco']['reach_semi']   # e.g. 0.05
market_prob = 1 / decimal_odds['Morocco_semi']              # e.g. 0.12

# Blend: trust market more for teams with < 20 qualifying matches in training data
blended_prob = 0.4 * model_prob + 0.6 * market_prob
```

Sources for odds: Betfair, Pinnacle, Oddschecker.

#### Fix 4: Host Nation Structural Boost
USA, Canada, Mexico all deserve explicit adjustments:
- Add +0.35 expected goals to home advantage for matches on home soil
- Apply crowd amplifier to pressure situations (penalties, ETF decisions)
- USA specifically: Pulisic, Reyna, Weah all at peak age (23–27), playing in major European leagues, with MetLife crowd (82,500 for USA group matches)

#### Fix 5: Portfolio Strategy (see Section 16)
Include 1–2 deliberate dark horse picks in QF/SF/Final bracket where:
- Market odds imply team is underrated vs. your DC model
- Team has structural advantages not captured in recent results
- The field of competitors will NOT pick this team (relative gain)

---

## 12. External Data Sources

### Historical Match Results
| Source | Content | URL |
|---|---|---|
| Kaggle: martj42 | International results 1872–present | `kaggle.com/datasets/martj42/international-football-results-from-1872-to-2022` |
| football-data.co.uk | Domestic + international stats | `football-data.co.uk` |
| StatsBomb Open Data | Match events (shots, corners, cards) | `github.com/statsbomb/open-data` |
| FBREF | Squad-level stats, advanced metrics | `fbref.com` |

### FIFA Rankings
| Source | URL |
|---|---|
| FIFA official rankings archive | `fifa.com/fifa-world-ranking/men` |
| Kaggle FIFA rankings dataset | Search "FIFA world rankings history" |

### WC 2026 Fixtures & Groups
| Source | URL |
|---|---|
| DataCamp provided | `data/group_fixtures.csv`, `data/knockout_slots.csv` |
| Wikipedia WC 2026 | `en.wikipedia.org/wiki/2026_FIFA_World_Cup` |

### Squad & Player Data
| Source | Content |
|---|---|
| Transfermarkt | Market value, squad composition, age |
| SofaScore | Recent form, per-player ratings |
| FBRef | Advanced passing, pressing, defensive metrics |
| Kaggle: FIFA video game datasets | Player ratings 2022–2024 (proxy for quality) |

### Corners & Cards Historical Stats
| Source | Note |
|---|---|
| FBREF per-team stats | Filter by competition type = international |
| Football-data.co.uk | Has corners + card columns in match CSVs |
| StatsBomb | Most granular but requires processing |

### Betting Odds (Calibration)
| Source | Type |
|---|---|
| Betfair Exchange | Real market probabilities |
| Pinnacle | Sharp book, most accurate implied probs |
| Oddschecker | Aggregator for shopping best odds |
| The-odds-api.com | API for programmatic access |

---

## 13. Key Libraries & Repos

### Core Python Libraries

```python
# Statistical modelling
pip install bpl                    # Bayesian Dixon-Coles, key library
pip install scipy                  # optimization (L-BFGS-B for DC parameter fitting)
pip install statsmodels            # negative binomial regression for cards/corners
pip install scikit-learn           # logistic regression, preprocessing

# Data
pip install pandas numpy
pip install kaggle                 # download datasets programmatically

# Simulation
pip install tqdm                   # progress bars on Monte Carlo loop
```

### Key GitHub Repositories

| Repo | Use |
|---|---|
| `zvizdo/fifa-wc-2026-simulation` | Dixon-Coles + 100K Monte Carlo for WC 2026 specifically. **Use as bracket engine.** |
| `dashee87/blogScripts` | Time-weighted Dixon-Coles tutorial in Python. Reference for DC implementation. |
| `RyanSCodes/Dixon-Coles-Football-Predictor` | Clean standalone DC implementation |
| `imarranz/modelling-football-scores` | DC with home advantage, form, H2H, travel |
| `Masekoane/worldcup-2026-prediction` | XGBoost + FIFA rankings + simulation for WC 2026 |

### Reference Papers

| Paper | Key Contribution |
|---|---|
| Dixon & Coles (1997) — *Modelling Association Football Scores* | Original DC model |
| Rue & Salvesen (2000) — *Prediction and retrospective analysis of soccer matches* | Dynamic ability estimation |
| Groll et al. (2018) — *Prediction of the FIFA World Cup 2018* | Covariate-enriched Poisson model |

---

## 14. Feature Engineering Checklist

### Per-Team Features (fit from historical data)

- [ ] `attack_strength` — DC model α parameter
- [ ] `defense_strength` — DC model β parameter  
- [ ] `home_advantage` — global γ parameter
- [ ] `form_last5` — points per game in last 5 internationals
- [ ] `form_last10` — points per game in last 10 internationals
- [ ] `goals_scored_per90_last10` — attacking output
- [ ] `goals_conceded_per90_last10` — defensive solidity
- [ ] `corners_forced_per90` — attacking corner generation
- [ ] `corners_conceded_per90` — defensive corner concession
- [ ] `yellows_per90` — disciplinary tendency
- [ ] `reds_per90` — extreme events
- [ ] `fifa_ranking` — official FIFA points
- [ ] `avg_squad_age` — peak = 26–28
- [ ] `pct_top5_european_league` — squad club quality
- [ ] `manager_tenure_months` — cohesion proxy
- [ ] `qualifying_pts_per_game` — recent competitive form
- [ ] `h2h_wins_last5` — head-to-head momentum

### Per-Match Features (derived at prediction time)

- [ ] `is_home_nation` — USA/Canada/Mexico on home soil (+boost)
- [ ] `expected_goal_diff` — derived from DC model
- [ ] `match_competitiveness` — abs(λ - μ), close = more cards, more corners
- [ ] `round_multiplier` — 1/1/2/4/8/16
- [ ] `is_knockout` — boolean
- [ ] `altitude_venue` — some WC 2026 venues are at altitude (Mexico City)
- [ ] `travel_distance` — Africa/Asia teams traveling to USA
- [ ] `days_rest` — days since last match

---

## 15. Calibration & Validation Strategy

### Backtest Setup

Use **past World Cups as validation sets:**

| Training | Validation |
|---|---|
| 2010–2017 results | WC 2018 |
| 2014–2021 results | WC 2022 |

Evaluate:
- **Brier score** for match outcome probabilities
- **Log-loss** for scoreline distributions
- **Expected points** using the DataCamp scoring formula (simulate competition score on historical WC)

### Calibration Check

Plot your predicted probabilities vs. actual frequencies. If you predict 60% win probability for the home team, you should be right ~60% of the time. Use isotonic regression or Platt scaling to recalibrate if needed.

```python
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

frac_positive, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
plt.plot(mean_pred, frac_positive)
plt.plot([0, 1], [0, 1], 'k--')  # perfect calibration line
```

### Market Calibration

Compare your DC model win probabilities against Pinnacle's implied probabilities for the same fixtures. Track the gap. If your model systematically disagrees with the market by >15%, investigate why — the market is usually right.

---

## 16. Portfolio / Bracket Game Theory

### The Field's Bias

The majority of DataCamp competition entries will:
- Predict France/Brazil/England/Germany/Argentina to win every round
- Have no quantitative model for corners and cards (will use gut feeling)
- Not simulate the bracket → random or naive matchup predictions

### Your Relative Gain Strategy

Points in this competition are **relative** — you need to score more than the field, not just score high in absolute terms.

If France wins the World Cup, every well-modelled entry will have predicted France to be there. **You gain nothing relative to the field.** You only gain relative ground when you correctly predict something the field got wrong.

### Dark Horse Picks — The Expected Value Argument

For each knockout dark horse pick:
```
EV_gain = (prob_dark_horse_advances) × (your_multiplied_points) 
        - (prob_dark_horse_fails)   × (points_field_scores_you_miss)
```

If the field gives 0% chance to Morocco reaching the SF, and your model gives 15%, and the actual probability is 20%:
- If Morocco reach SF: you gain ~(160 + 80) × 8 = large relative to field
- If Morocco don't: you lose those points relative to field — but so does everyone else who predicted wrong teams

**Recommended dark horse strategy:**
- Keep 1 dark horse in the **SF bracket** (high multiplier exposure)
- Keep 1 dark horse in the **QF bracket** (less risky, still good multiplier)
- Don't dark horse the Final unless your model + market align strongly

---

## 17. Implementation Roadmap

### Phase 1 — Data Pipeline (Days 1–2)
- [ ] Download Kaggle international results dataset
- [ ] Filter to last 24 months + time-decay weights
- [ ] Download FIFA rankings (current + historical)
- [ ] Scrape/assemble team covariate table (squad level, age, manager tenure)
- [ ] Download WC-specific corner + card stats from FBREF or football-data.co.uk

### Phase 2 — Core Model (Days 3–5)
- [ ] Fit Dixon-Coles via `bpl` library with time-decay weights
- [ ] Validate attack/defense parameters against known strong/weak teams
- [ ] Fit separate Poisson model for corners
- [ ] Fit Negative Binomial model for yellow cards
- [ ] Calibrate model probabilities against betting market odds

### Phase 3 — Tournament Simulation (Days 6–7)
- [ ] Implement or adapt `zvizdo/fifa-wc-2026-simulation` bracket engine
- [ ] Plug in calibrated DC parameters
- [ ] Run 100,000 simulations
- [ ] Extract per-slot team probabilities
- [ ] Apply dark horse portfolio decisions (review simulation output vs. market)

### Phase 4 — Prediction Assembly (Days 8–9)
- [ ] Map group stage predictions → `group_fixtures.csv` format
- [ ] Map knockout predictions → `knockout_slots.csv` format
- [ ] Fill all fields (no None/empty values)
- [ ] Apply host nation boosts (USA, Canada, Mexico)
- [ ] Review all Final/SF/QF predictions manually — these are worth the most

### Phase 5 — Final Review & Submit (Day 10)
- [ ] Double-check all 104 rows are complete
- [ ] Verify scoreline reasonableness (no 7-0 predictions)
- [ ] Verify corners (5–15 range), yellows (1–6 range), reds (always 0)
- [ ] Run notebook end-to-end without errors
- [ ] Publish before June 11, 2026 at 09:00 UTC ⚠️

---

## 18. Watch List — Dark Horses 2026

| Team | Reason | Risk Level |
|---|---|---|
| 🇺🇸 **USA** | Home nation. MetLife atmosphere. Pulisic (29), Reyna (23), Weah (24) all at peak. Have beaten Germany and Netherlands recently. | Low-Medium |
| 🇲🇦 **Morocco** | Proven SF performance in 2022. Same core squad + deeper bench. Structural 5-4-1 that confounds attacking teams. | Medium |
| 🇯🇵 **Japan** | Consistently overperforms ELO. Beat Germany + Spain in WC 2022 group. Experienced tournament players (Minamino, Doan, Ito). | Medium |
| 🇨🇦 **Canada** | Home nation. Davies (25), David (25), Larin — all in prime. First WC since 1986 = motivated. | Medium |
| 
| 🇸🇳 **Senegal** | AFCON holders 2022. Mané still contributing. Diatta, Sarr,  provide depth. Very physical and organized. | High |
| 🇵🇹 **Portugal** |

**Recommended Bracket Picks:**
- USA to reach QF at minimum (home nation effect)
- Morocco or Japan to upset one favored team in R16/QF
- Do NOT dark horse the Final unless your simulation gives >20% to a non-top-6 team

---

## 19. Common Pitfalls to Avoid

| Pitfall | Why It's Dangerous | Fix |
|---|---|---|
| Training on all-time data (1872–2025) | Teams from the 1990s are irrelevant. Old data adds noise. | Use 24-month window with decay. |
| Using domestic league results | National team style ≠ club style. Players play differently internationally. | Use international results only. |
| Ignoring FIFA tiebreaker rules | Wrong teams advance in simulation → all knockout matchups wrong | Implement exact FIFA rules (7-step tiebreaker) |
| Predicting red cards = 1 everywhere | EV is 7× lower than predicting 0 | Always predict 0 unless extreme outlier match |
| Same prediction for corners in every match | ~5 pts of expected value left on the table per match | Build per-team corners model |
| Predicting 0-0 draws for "uncertain" matches | 0-0 is ~5% of WC matches — you'll be wrong 95% of the time | Use 1-0 or 1-1 as uncertainty prediction |
| Forgetting extra time adjustment | Knockout λ/μ should be slightly lower (conservative play) | Apply -0.15 goal adjustment in knockout |
| Not checking for None values | Empty fields score 0 | Final validation sweep before publish |
| Over-trusting your model vs. market | Market has private information you don't | Blend model + market odds |
| Picking all chalk favorites in bracket | Everyone does this → zero relative gain | Strategic 1–2 dark horse picks |

---

## 🎯 Summary: The Winning Formula

```
1st Place = Great bracket simulation (multiplier points)
          + Calibrated scorelines for QF/SF/Final  
          + Consistent partial credit on corners & yellows  
          + Smart dark horse selection (1–2 upsets the field misses)  
          + Always 0 for red cards  
          + Betting market calibration to avoid systematic model bias
```

> **The competition is not about predicting football perfectly. It's about predicting it better than the other entrants — especially in the high-multiplier rounds.**

---

*Last updated: May 2026 | Competition deadline: June 11, 2026 09:00 UTC*
