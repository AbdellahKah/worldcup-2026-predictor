import os
import json
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.features import clean_team_name

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
MODEL_FIT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_fit"))
CARDS_FIT_JSON = os.path.join(MODEL_FIT_DIR, "cards_model.json")

def load_elo_history():
    history_path = os.path.join(DATA_DIR, "elo_history.json")
    with open(history_path, 'r') as f:
        return json.load(f)

def get_elo_on_date(team, date_str, elo_history):
    """Finds the team's Elo rating on a specific date from the history."""
    if team not in elo_history:
        return 1500.0
    history = elo_history[team]
    best_elo = 1500.0
    for d, elo in history:
        if d <= date_str:
            best_elo = elo
        else:
            break
    return best_elo

class CardsModel:
    def __init__(self):
        self.coefficients = {}
        self.dispersion = 1.0
        self.mean_cards = 1.75  # Baseline yellow cards per team per match

    def prepare_training_data(self, elo_history):
        """Prepares the training dataset using 2018 and 2022 WC stats."""
        # 1. Process 2018 data
        path_2018 = os.path.join(DATA_DIR, "wc2018_stats.csv")
        df_2018 = pd.read_csv(path_2018)
        
        records = []
        for idx, row in df_2018.iterrows():
            team = clean_team_name(row['Team'])
            opp = clean_team_name(row['Opponent'])
            cards = row['Yellow Card']
            
            # Format date: 14-06-2018 -> 2018-06-14
            raw_date = row['Date']
            try:
                date_str = pd.to_datetime(raw_date, format="%d-%m-%Y").strftime("%Y-%m-%d")
            except:
                date_str = "2018-06-15"
                
            elo_t = get_elo_on_date(team, date_str, elo_history)
            elo_o = get_elo_on_date(opp, date_str, elo_history)
            
            records.append({
                "cards": cards,
                "elo_diff": elo_o - elo_t,  # Opponent ELO - Team ELO
                "is_knockout": 1 if row['Round'] != "Group Stage" else 0
            })
            
        # 2. Process 2022 data
        path_2022 = os.path.join(DATA_DIR, "wc2022_stats.csv")
        df_2022 = pd.read_csv(path_2022, encoding='latin1')
        
        for idx, row in df_2022.iterrows():
            team1 = clean_team_name(row['1'])
            team2 = clean_team_name(row['2'])
            c1 = row['1_yellow_cards']
            c2 = row['2_yellow_cards']
            
            # Format date: 20-Nov-22 -> 2022-11-20
            raw_date = row['date']
            try:
                date_str = pd.to_datetime(raw_date, format="%d-%b-%y").strftime("%Y-%m-%d")
            except:
                date_str = "2022-11-20"
                
            elo1 = get_elo_on_date(team1, date_str, elo_history)
            elo2 = get_elo_on_date(team2, date_str, elo_history)
            
            is_ko = 0 if "group" in str(row['group']).lower() else 1
            
            # Team 1 cards
            records.append({
                "cards": c1,
                "elo_diff": elo2 - elo1,
                "is_knockout": is_ko
            })
            # Team 2 cards
            records.append({
                "cards": c2,
                "elo_diff": elo1 - elo2,
                "is_knockout": is_ko
            })
            
        df_train = pd.DataFrame(records)
        return df_train

    def fit(self, df_train):
        """Fits Negative Binomial regression."""
        print(f"Fitting Negative Binomial cards regression on {len(df_train)} team-match observations...")
        
        # Fit discrete Negative Binomial model
        # statsmodels uses log link by default
        model = NegativeBinomial.from_formula("cards ~ elo_diff + is_knockout", data=df_train).fit()
        print(model.summary())
        
        self.coefficients = {
            "intercept": float(model.params["Intercept"]),
            "elo_diff_coef": float(model.params["elo_diff"]),
            "is_knockout_coef": float(model.params["is_knockout"])
        }
        # Model parameter 'alpha' represents the dispersion parameter
        self.dispersion = float(model.params["alpha"])
        
    def predict_cards(self, elo_team, elo_opp, is_knockout=0):
        """Predicts expected cards for a team against an opponent."""
        c0 = self.coefficients.get("intercept", np.log(self.mean_cards))
        c1 = self.coefficients.get("elo_diff_coef", 0.001)
        c2 = self.coefficients.get("is_knockout_coef", 0.1)
        
        elo_diff = elo_opp - elo_team
        log_mu = c0 + c1 * elo_diff + c2 * is_knockout
        return np.exp(log_mu)

    def save_model(self):
        """Saves model parameters to JSON."""
        os.makedirs(MODEL_FIT_DIR, exist_ok=True)
        model_data = {
            "coefficients": self.coefficients,
            "dispersion": self.dispersion
        }
        with open(CARDS_FIT_JSON, 'w') as f:
            json.dump(model_data, f)
        print(f"Cards model saved to {CARDS_FIT_JSON}")

    def load_model(self):
        """Loads model parameters from JSON."""
        with open(CARDS_FIT_JSON, 'r') as f:
            model_data = json.load(f)
        self.coefficients = model_data["coefficients"]
        self.dispersion = model_data["dispersion"]
        print(f"Cards model loaded from {CARDS_FIT_JSON}")

if __name__ == "__main__":
    # Test cards model fitting
    model = CardsModel()
    elo_history = load_elo_history()
    try:
        df_train = model.prepare_training_data(elo_history)
        model.fit(df_train)
        model.save_model()
        
        # Example prediction
        mu = model.predict_cards(1700, 1900, is_knockout=1)
        print(f"Expected Yellow Cards for team (Elo 1700) against opponent (Elo 1900) in knockout: {mu:.2f}")
    except Exception as e:
        print(f"Error during training: {e}")
