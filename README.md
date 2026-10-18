# FIFA World Cup 2026: Tournament Simulation & Decision Optimization

A probabilistic tournament-simulation and decision-optimization project built around the 48-team, 104-match FIFA World Cup 2026 format. It models match-score distributions, auxiliary match statistics, rating updates, and tournament progression to explore how statistical assumptions affect simulated outcomes and bracket decisions.

---

## Project status and evaluation

The FIFA World Cup 2026 concluded on **19 July 2026** ([official FIFA results](https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/articles/match-schedule-fixtures-results-teams-stadiums)). This repository should now be read as a completed-tournament modeling case study, not a live predictor for upcoming fixtures.

A simulator, a generated bracket, or a runtime benchmark does not by itself demonstrate predictive accuracy. If archived pre-tournament probability outputs are available, evaluate them against observed results using appropriate metrics (such as log loss or the Brier score) and assess calibration before making claims about forecast quality.

---

## 🚀 Key Features

*   **Hierarchical Bayesian Dixon-Coles Model**: Models joint goal scoring probabilities in PyMC, correcting for low-score correlation ($\tau$). Includes squad value (Transfermarkt) and historical Elo rating covariates.
*   **Tactical Playstyle Corners Model**: Poisson corner predictions adjusted dynamically by coach playstyle matchups (`attacking`, `balanced`, `defensive`).
*   **Overdispersed Card Model**: Negative Binomial card regression scaled dynamically by live Elo differences and knockout stage multipliers.
*   **Dynamic Simulation Engine**: A parallelized Monte Carlo tournament loop simulating the 48-team, 12-group structure, 3rd place tiebreakers, and knockout stages, dynamically tracking:
    *   **Sequential FIFA Elo Updates**: Post-match rating updates ($K=50$ group, $K=60$ knockout) that dynamically shift expectations for future games.
    *   **Rest Day Disparity Penalties**: Expected goals adjustments based on the relative days of rest from the match schedule.
    *   **Geodesic Travel Fatigue**: Great-circle travel distance penalties (Haversine formula) tracked as teams move between the 16 host cities.
    *   **High-Altitude Adjustments**: 12% goal expectation penalty applied at high-altitude venues (Estadio Azteca, Mexico City).
*   **Expected Value (EV) Optimization**: Evaluates probability mass functions to select the highest-utility scorelines and stats.
*   **Consistent Bracket Generator**: Resolves knockout slots using a deterministic EV pass, outputting a physically valid, contradiction-free bracket.
*   **High-Performance Engineering**: Custom pure-Python recurrence-relation samplers bypass SciPy overheads, allowing **1,000 full tournament simulations to run in under 5 seconds**.

---

## 📂 Repository Structure

```
├── FIFA_WC2026_Predictor_Methodology.pdf  # Compiled PDF methodology report
├── WC2026_Prediction_Masterplan.md        # Initial strategy and design specs
├── README.md                              # Project overview (this file)
├── data/
│   ├── wc_2026_teams.json                 # Group assignments and base team properties
│   ├── team_overrides.json                # Manual offsets for dark horses and overrated squads
│   ├── tactical_styles.json               # Classification of team coach styles
│   ├── group_predictions.csv              # Output optimized group stage predictions
│   ├── knockout_predictions.csv           # Output optimized bracket predictions (with penalties=False)
│   ├── team_progression_probabilities.csv # Aggregate progression chances to each stage
│   └── match_slot_expectations.csv        # Average goals, corners, and cards per match
├── models_fit/                            # Pre-fitted PyMC and regression model weights
├── scratch/
│   └── test_dynamic_simulation.py         # Verification and performance profiling script
└── src/
    ├── models/                            # Model training and fitting logic
    ├── simulation/
    │   ├── core.py                        # Team, Match, Group representations
    │   ├── sim.py                         # Tournament structure and tiebreaker logic
    │   ├── match_predictor.py             # Main simulation engine and dynamic updates
    │   └── generate_predictions.py        # EV-optimization and consistent bracket builder
    └── data/
        ├── features.py                    # Data cleaning and prep helpers
        └── generate_methodology_pdf.py    # Methodology PDF generator script
```

---

## 🛠️ Getting Started & Usage

### Prerequisites
Make sure Python is installed along with the required libraries:
```bash
pip install numpy pandas scipy pymc tqdm fpdf duckdb
```

### 1. Verify Dynamic Features
Run the validation script to profile the execution speed and inspect dynamic Elo adjustments, rest day disparities, and travel fatigue calculations:
```bash
python scratch/test_dynamic_simulation.py
```

### 2. Run Tournament Simulations
Run the Monte Carlo simulator to aggregate probabilities and write team progression rates:
```bash
python src/simulation/simulator.py -n 10000
```
*Use `-n 100000` or higher to increase precision. The simulator automatically parallelizes across available CPU cores.*

### 3. Generate a Model Bracket
Generate the decision-optimized consistent bracket and output the final DataCamp-compliant prediction files:
```bash
python src/simulation/generate_predictions.py -n 10000
```
This updates:
*   `data/group_predictions.csv`
*   `data/knockout_predictions.csv` (includes the required `penalties = False` column for EV maximization)

---

## 📊 Performance Benchmarks

Using optimized recurrence relations in `match_predictor.py`:
*   **Precomputation step**: ~15 seconds to cache baseline parameters.
*   **Single-thread simulation**: ~200 full tournament simulations/second.
*   **Parallel execution (12 cores)**: ~2,400 simulations/second.
*   **Total time for 1,000,000 runs**: ~7 minutes.
