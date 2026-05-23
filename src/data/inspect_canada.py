import pickle
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.dixon_coles import BayesianDixonColes

MODEL_FIT_DIR = "/home/abdullahkah/worldcup-2026-predictor/models_fit"
model_path = os.path.join(MODEL_FIT_DIR, "dixon_coles_fit.pkl")

with open(model_path, "rb") as f:
    data = pickle.load(f)

print("=== INSPECTING MODEL COVARIATES AND PARAMS FOR CANADA ===")
team_to_idx = data["team_to_idx"]

print("=== ALL TEAMS IN model's team_to_idx ===")
print(sorted(list(team_to_idx.keys())))
print("=" * 50)

# Check if Canada or other teams are in the index
for t in ["Canada", "South Korea", "Bosnia-Herzegovina", "Bosnia and Herzegovina", "Switzerland", "Algeria", "USA", "United States", "Turkey", "Turkiye", "DR Congo", "Congo DR", "Cabo Verde", "Cape Verde", "Curaçao", "Curacao"]:
    clean_t = t
    if clean_t in team_to_idx:
        idx = team_to_idx[clean_t]
        alpha = data["posterior_means"]["alpha"][idx]
        beta = data["posterior_means"]["beta"][idx]
        cov = data["latest_covariates"].get(clean_t, {})
        print(f"Team: {clean_t:20s} | Index: {idx:3d} | Alpha (Attack): {alpha:.4f} | Beta (Defense): {beta:.4f} | ELO: {cov.get('elo', 1500.0):.1f} | Squad Value: {cov.get('squad_value', 0)/1e6:.1f}M")
    else:
        # Check standard predictions from hyper-parameters
        print(f"Team: {clean_t:20s} | NOT in training set index")
        cov = data["latest_covariates"].get(clean_t, {})
        print(f"  Covariates: ELO={cov.get('elo', 1500.0):.1f}, Squad Value={cov.get('squad_value', 0)/1e6:.1f}M")

print("\nModel Global Parameters:")
print(f"Gamma (Home Adv): {data['posterior_means']['gamma']:.4f}")
print(f"Rho (Corr): {data['posterior_means']['rho']:.4f}")
print("Covariate Stats:")
print(data["covariate_stats"])
