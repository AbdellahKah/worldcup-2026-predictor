import os
import json
import pandas as pd
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.dixon_coles import BayesianDixonColes, TRAINING_FEATURES_CSV
from models.corners import CornersModel
from models.cards import CardsModel, load_elo_history

def train_production_models():
    print("=" * 60)
    print("STARTING PRODUCTION MODEL TRAINING")
    print("=" * 60)
    
    # 1. Train Dixon-Coles
    print("\n1. Training Hierarchical Bayesian Dixon-Coles Model...")
    df_features = pd.read_csv(TRAINING_FEATURES_CSV)
    dc_model = BayesianDixonColes(training_window_months=30)
    
    # Use May 1, 2026 as reference date for decay weights (right before World Cup 2026)
    data_dict = dc_model.prepare_data(df_features, "2026-05-01")
    dc_model.fit(data_dict, draws=1000, tune=1000, chains=2, random_seed=42)
    dc_model.save_model("dixon_coles_fit")
    
    # 2. Train Corners Model
    print("\n2. Training Poisson Corners Model...")
    corners_model = CornersModel()
    df_corners = corners_model.prepare_data_from_fits = corners_model.prepare_training_data("dixon_coles_fit")
    corners_model.fit(df_corners)
    corners_model.save_model()
    
    # 3. Train Cards Model
    print("\n3. Training Negative Binomial Cards Model...")
    cards_model = CardsModel()
    elo_history = load_elo_history()
    df_cards = cards_model.prepare_training_data(elo_history)
    cards_model.fit(df_cards)
    cards_model.save_model()
    
    print("\n" + "=" * 60)
    print("PRODUCTION TRAINING COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    train_production_models()
