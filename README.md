# FIFA World Cup 2026 Prediction Engine & Decision Optimizer

A production-grade, mathematically rigorous predictive pipeline and decision-optimization engine for the 2026 FIFA World Cup. It models joint goal distributions, corner expectations, and booking rates across the 104-match tournament, incorporating real-world dynamic variables and maximizing expected points under pool tournament scoring rules.

---

## 🚀 Key Features

*   **Hierarchical Bayesian Dixon-Coles Model**: Models joint goal scoring probabilities in PyMC, correcting for low-score correlation ($\tau$). Includes squad value (Transfermarkt) and historical Elo rating covariates.
*   **Tactical Playstyle Corners Model**: Poisson corner predictions adjusted dynamically by coach playstyle matchups (`attacking`, `balanced`, `defensive`).
*   **Overdispersed Card Model**: Negative Binomial card regression scaled dynamically by live Elo differences and knockout stage multipliers.
*   **Dynamic Simulation Engine**: A parallelized Monte Carlo tournament loop simulating the 48-team, 12-group structure, 3rd place tiebreakers, and knockout stages, dynamically tracking:
    *   **Live FIFA Elo Tracking**: Post-match rating updates ($K=50$ group, $K=60$ knockout) that dynamically shift expectations for future games.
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

### 3. Generate Final Bracket Predictions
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
