import os
import json
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from dixon_coles import BayesianDixonColes
from data.features import clean_team_name

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
MODEL_FIT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_fit"))
CORNERS_FIT_JSON = os.path.join(MODEL_FIT_DIR, "corners_model.json")

def load_dixon_coles_params(model_name="dixon_coles_fit"):
    """Loads the posterior means of alpha and beta from the fitted Dixon-Coles model."""
    meta_path = os.path.join(MODEL_FIT_DIR, f"{model_name}_meta.json")
    # If JSON meta is missing, check if pickle exists
    pkl_path = os.path.join(MODEL_FIT_DIR, f"{model_name}.pkl")
    
    if os.path.exists(pkl_path):
        import pickle
        with open(pkl_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    return None

class CornersModel:
    # Corner offset by (attacking_team_style, defending_team_style) matchup
    # Based on WC data: high-press vs low-block generates fewer corners (ball is kept away)
    # Two high-press sides generate many corners; two defensive sides very few
    STYLE_OFFSET = {
        ("attacking",  "attacking"):  1.5,
        ("attacking",  "balanced"):   0.5,
        ("attacking",  "defensive"): -0.5,
        ("balanced",   "attacking"):  0.5,
        ("balanced",   "balanced"):   0.0,
        ("balanced",   "defensive"): -0.5,
        ("defensive",  "attacking"): -0.5,
        ("defensive",  "balanced"):  -0.5,
        ("defensive",  "defensive"): -1.5,
    }

    def __init__(self):
        self.coefficients = {}
        self.mean_corners = 4.75  # Default baseline corner rate per team
        # Load tactical styles
        styles_path = os.path.join(DATA_DIR, "tactical_styles.json")
        try:
            with open(styles_path, 'r') as f:
                raw = json.load(f)
            # Strip metadata keys starting with '_'
            self.tactical_styles = {k: v for k, v in raw.items() if not k.startswith('_')}
        except Exception:
            self.tactical_styles = {}

    def prepare_training_data(self, dc_model_name="test_dixon_coles"):
        """Reads 2018 and 2022 World Cup datasets and joins Dixon-Coles parameters."""
        dc_data = load_dixon_coles_params(dc_model_name)
        if not dc_data:
            raise FileNotFoundError(f"Could not load Dixon-Coles model: {dc_model_name}")
            
        team_to_idx = dc_data["team_to_idx"]
        alpha_means = np.array(dc_data["posterior_means"]["alpha"])
        beta_means = np.array(dc_data["posterior_means"]["beta"])
        
        # 1. Process 2018 World Cup data (long format)
        path_2018 = os.path.join(DATA_DIR, "wc2018_stats.csv")
        df_2018 = pd.read_csv(path_2018)
        
        records = []
        for idx, row in df_2018.iterrows():
            team = clean_team_name(row['Team'])
            opp = clean_team_name(row['Opponent'])
            corners = row['Corners']
            
            # Get attack and defense strengths
            alpha_t = alpha_means[team_to_idx[team]] if team in team_to_idx else 0.0
            beta_o = beta_means[team_to_idx[opp]] if opp in team_to_idx else 0.0
            
            records.append({
                "corners": corners,
                "att_strength": alpha_t,
                "def_strength_opp": beta_o,
                "is_knockout": 1 if row['Round'] != "Group Stage" else 0
            })
            
        # 2. Process 2022 World Cup data (wide format)
        path_2022 = os.path.join(DATA_DIR, "wc2022_stats.csv")
        df_2022 = pd.read_csv(path_2022, encoding='latin1')
        
        for idx, row in df_2022.iterrows():
            team1 = clean_team_name(row['1'])
            team2 = clean_team_name(row['2'])
            c1 = row['1_corners']
            c2 = row['2_corners']
            
            is_ko = 0 if "group" in str(row['group']).lower() else 1
            
            # Team 1 forcing corners
            a1 = alpha_means[team_to_idx[team1]] if team1 in team_to_idx else 0.0
            b2 = beta_means[team_to_idx[team2]] if team2 in team_to_idx else 0.0
            
            # Team 2 forcing corners
            a2 = alpha_means[team_to_idx[team2]] if team2 in team_to_idx else 0.0
            b1 = beta_means[team_to_idx[team1]] if team1 in team_to_idx else 0.0
            
            records.append({
                "corners": c1,
                "att_strength": a1,
                "def_strength_opp": b2,
                "is_knockout": is_ko
            })
            records.append({
                "corners": c2,
                "att_strength": a2,
                "def_strength_opp": b1,
                "is_knockout": is_ko
            })
            
        df_train = pd.DataFrame(records)
        return df_train

    def fit(self, df_train):
        """Fits Poisson Generalized Linear Model (GLM)."""
        print(f"Fitting Poisson corners regression on {len(df_train)} team-match observations...")
        
        # Fit GLM Poisson Model
        model = smf.glm("corners ~ att_strength + def_strength_opp", 
                        data=df_train, 
                        family=sm.families.Poisson()).fit()
        
        print(model.summary())
        
        self.coefficients = {
            "intercept": float(model.params["Intercept"]),
            "att_strength_coef": float(model.params["att_strength"]),
            "def_strength_opp_coef": float(model.params["def_strength_opp"])
        }
        
    def predict_corners(self, alpha_team, beta_opp, team_name=None, opp_name=None):
        """Predicts expected corners for a team against an opponent.
        Optionally applies tactical style offset if team names are provided.
        """
        c0 = self.coefficients.get("intercept", np.log(self.mean_corners))
        c1 = self.coefficients.get("att_strength_coef", 0.1)
        c2 = self.coefficients.get("def_strength_opp_coef", 0.05)
        
        log_lambda = c0 + c1 * alpha_team + c2 * beta_opp
        base_lambda = np.exp(log_lambda)
        
        # Apply tactical style offset if team names provided
        if team_name and opp_name and self.tactical_styles:
            atk_style = self.tactical_styles.get(team_name, "balanced")
            def_style = self.tactical_styles.get(opp_name, "balanced")
            offset = self.STYLE_OFFSET.get((atk_style, def_style), 0.0)
            base_lambda = max(1.0, base_lambda + offset)  # Floor at 1 corner
        
        return base_lambda

    def save_model(self):
        """Saves coefficients to JSON."""
        os.makedirs(MODEL_FIT_DIR, exist_ok=True)
        with open(CORNERS_FIT_JSON, 'w') as f:
            json.dump(self.coefficients, f)
        print(f"Corners model saved to {CORNERS_FIT_JSON}")

    def load_model(self):
        """Loads coefficients from JSON."""
        with open(CORNERS_FIT_JSON, 'r') as f:
            self.coefficients = json.load(f)
        print(f"Corners model loaded from {CORNERS_FIT_JSON}")

if __name__ == "__main__":
    # Test corners model fitting
    model = CornersModel()
    try:
        df_train = model.prepare_training_data("test_dixon_coles")
        model.fit(df_train)
        model.save_model()
        
        # Example prediction
        lam = model.predict_corners(0.5, -0.2)
        print(f"Expected Corners for team with alpha=0.5 against opponent with beta=-0.2: {lam:.2f}")
    except Exception as e:
        print(f"Error during training: {e}")
