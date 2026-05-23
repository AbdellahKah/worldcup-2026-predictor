import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import poisson, nbinom
import collections
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.dixon_coles import BayesianDixonColes
from models.corners import CornersModel
from models.cards import CardsModel, load_elo_history
from simulation.sim import Competition
from simulation.match_predictor import PredictedMatch, clean_team_name
from simulation.core import STAGE

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

def optimize_goals(prob_matrix):
    """Finds the scoreline (pred_x, pred_y) that maximizes expected points."""
    max_ev = -1
    best_score = (1, 1)
    
    for px in range(6):
        for py in range(6):
            ev = 0.0
            for ax in range(prob_matrix.shape[0]):
                for ay in range(prob_matrix.shape[1]):
                    p = prob_matrix[ax, ay]
                    if p <= 0:
                        continue
                    
                    pts = 0
                    # 1. Exact score (25 pts)
                    if px == ax and py == ay:
                        pts += 25
                    # 2. Correct GD (10 pts)
                    if (px - py) == (ax - ay):
                        pts += 10
                    # 3. Correct total goals (10 pts)
                    if (px + py) == (ax + ay):
                        pts += 10
                    # 4. Correct outcome (40 pts for win, 20 pts for draw)
                    actual_outcome = "H" if ax > ay else ("A" if ax < ay else "D")
                    pred_outcome = "H" if px > py else ("A" if px < py else "D")
                    if pred_outcome == actual_outcome:
                        pts += 20 if actual_outcome == "D" else 40
                        
                    ev += p * pts
            
            if ev > max_ev:
                max_ev = ev
                best_score = (px, py)
                
    return best_score

def optimize_corners(lam):
    """Finds corners value that maximizes expected points (Exact: 10, Off-by-2: 5)."""
    max_ev = -1
    best_c = 4
    
    # Compute probability distribution up to 30 corners
    c_probs = [poisson.pmf(c, lam) for c in range(31)]
    sum_p = sum(c_probs)
    if sum_p > 0:
        c_probs = [p / sum_p for p in c_probs]
        
    for pc in range(21):
        ev = 0.0
        for ac, p in enumerate(c_probs):
            pts = 0
            if pc == ac:
                pts += 10
            elif abs(pc - ac) <= 2:
                pts += 5
            ev += p * pts
            
        if ev > max_ev:
            max_ev = ev
            best_c = pc
            
    return best_c

def optimize_cards(mu, alpha):
    """Finds yellow cards value that maximizes expected points (Exact: 10, Off-by-1: 5)."""
    max_ev = -1
    best_y = 1
    
    if alpha <= 0:
        c_probs = [poisson.pmf(y, mu) for y in range(21)]
    else:
        n = 1.0 / alpha
        p = n / (n + mu)
        c_probs = [nbinom.pmf(y, n, p) for y in range(21)]
        
    sum_p = sum(c_probs)
    if sum_p > 0:
        c_probs = [x / sum_p for x in c_probs]
        
    for py in range(11):
        ev = 0.0
        for ay, p in enumerate(c_probs):
            pts = 0
            if py == ay:
                pts += 10
            elif abs(py - ay) <= 1:
                pts += 5
            ev += p * pts
            
        if ev > max_ev:
            max_ev = ev
            best_y = py
            
    return best_y


class DeterministicMatch(PredictedMatch):
    """
    Subclass of PredictedMatch that resolves outcomes deterministically 
    using decision-optimized expectations to generate a consistent bracket.
    """
    def play(self):
        h_name = clean_team_name(self.home_team.name)
        a_name = clean_team_name(self.away_team.name)
        
        # Host nations get home advantage (neutral=False)
        is_host_h = self.home_team.name in ["USA", "Canada", "Mexico", "United States"]
        neutral = False if is_host_h else True
        
        # 1. Look up goals probability matrix
        key = (h_name, a_name, neutral)
        scores, probs, kd_scores, kd_probs = self.match_lookup[key]
        
        prob_matrix = np.zeros((11, 11))
        if self.stage == STAGE.GROUP_STAGE:
            for (x, y), p in zip(scores, probs):
                prob_matrix[x, y] = p
        else:
            for (x, y), p in zip(kd_scores, kd_probs):
                prob_matrix[x, y] = p
                
        # Optimize goals
        self.home_score, self.away_score = optimize_goals(prob_matrix)
        
        # 2. Corners
        tup_h = self.corners_lookup.get((h_name, a_name))
        tup_a = self.corners_lookup.get((a_name, h_name))
        lam_h = tup_h[0] if tup_h is not None else 4.75
        lam_a = tup_a[0] if tup_a is not None else 4.75
        self.home_corners = optimize_corners(lam_h)
        self.away_corners = optimize_corners(lam_a)
        
        # 3. Cards
        is_ko = 1 if self.stage != STAGE.GROUP_STAGE else 0
        tup_card_h = self.cards_lookup.get((h_name, a_name, is_ko))
        tup_card_a = self.cards_lookup.get((a_name, h_name, is_ko))
        mu_h = tup_card_h[0] if tup_card_h is not None else 1.75
        mu_a = tup_card_a[0] if tup_card_a is not None else 1.75
        alpha_cards = self.cards_model.dispersion if self.cards_model else 0.0739
        self.home_yellow_cards = optimize_cards(mu_h, alpha_cards)
        self.away_yellow_cards = optimize_cards(mu_a, alpha_cards)
        
        return self.home_score, self.away_score


def generate_predictions(num_sims=10000):
    print("=" * 60)
    print("GENERATING DECISION-OPTIMIZED BRACKET AND PREDICTIONS")
    print("=" * 60)
    
    # 1. Load models
    print("\nLoading pre-fitted models...")
    dc_model = BayesianDixonColes()
    dc_model.load_model("dixon_coles_fit")
    
    corners_model = CornersModel()
    corners_model.load_model()
    
    cards_model = CardsModel()
    cards_model.load_model()
    
    elo_history = load_elo_history()
    
    # 2. Setup standard competition to run Monte Carlo
    print("\nRunning Monte Carlo simulations to calculate slot frequencies...")
    teams_json_path = os.path.join(DATA_DIR, "wc_2026_teams.json")
    comp_mc = Competition.from_json_file(
        teams_json_path,
        match_class=PredictedMatch,
        match_kwargs={
            "dc_model": dc_model,
            "corners_model": corners_model,
            "cards_model": cards_model,
            "elo_history": elo_history
        }
    )
    
    teams_list = [team.name for team in comp_mc.teams]
    PredictedMatch.precompute_all_matchups(
        teams_list, dc_model, corners_model, cards_model, elo_history
    )
    
    slot_home_teams = {m_num: collections.Counter() for m_num in range(73, 105)}
    slot_away_teams = {m_num: collections.Counter() for m_num in range(73, 105)}
    
    for sim_idx in tqdm(range(num_sims)):
        comp_mc.reset(new_seed=sim_idx)
        comp_mc.simulate()
        
        # Track who played in each knockout match
        for match in comp_mc.all_matches:
            if match.stage != STAGE.GROUP_STAGE:
                m_num = match.number
                slot_home_teams[m_num][match.home_team.name] += 1
                slot_away_teams[m_num][match.away_team.name] += 1
                
    # 3. Setup deterministic competition to build a consistent bracket
    print("\nRunning single deterministic simulation to generate consistent bracket...")
    # Share the same lookup tables (DeterministicMatch inherits from PredictedMatch)
    comp_det = Competition.from_json_file(
        teams_json_path,
        match_class=DeterministicMatch,
        match_kwargs={
            "dc_model": dc_model,
            "corners_model": corners_model,
            "cards_model": cards_model,
            "elo_history": elo_history
        }
    )
    
    comp_det.reset(new_seed=42)
    comp_det.simulate()
    
    # 4. Map and save group stage predictions
    print("\nProcessing Group Stage predictions...")
    group_preds = []
    for match in comp_det.all_matches:
        if match.stage == STAGE.GROUP_STAGE:
            m_id = match.number
            h_team = match.home_team.name
            a_team = match.away_team.name
            
            # Winner
            if match.home_score > match.away_score:
                winner = h_team
            elif match.away_score > match.home_score:
                winner = a_team
            else:
                winner = "Draw"
                
            group_preds.append({
                "match_id": m_id,
                "group": match.group.name if match.group else "",
                "home_team": h_team,
                "away_team": a_team,
                "home_score": match.home_score,
                "away_score": match.away_score,
                "home_corners": match.home_corners,
                "away_corners": match.away_corners,
                "home_yellow_cards": match.home_yellow_cards,
                "away_yellow_cards": match.away_yellow_cards,
                "home_red_cards": 0,
                "away_red_cards": 0,
                "winner": winner
            })
            
    df_group_preds = pd.DataFrame(group_preds)
    path_group_preds = os.path.join(DATA_DIR, "group_predictions.csv")
    df_group_preds.to_csv(path_group_preds, index=False)
    print(f"Saved optimized group stage predictions to {path_group_preds}")
    
    # 5. Map and save knockout stage predictions
    print("\nProcessing Knockout Stage predictions...")
    knockout_slots_path = os.path.join(DATA_DIR, "knockout_slots.csv")
    df_ko_template = pd.read_csv(knockout_slots_path)
    
    ko_preds = []
    for match in comp_det.all_matches:
        if match.stage != STAGE.GROUP_STAGE:
            m_id = match.number
            h_team = match.home_team.name
            a_team = match.away_team.name
            
            # Look up slot templates from the template
            row_temp = df_ko_template[df_ko_template["match_id"] == m_id].iloc[0]
            
            # Look up confidences from MC simulations
            h_freq = slot_home_teams[m_id]
            a_freq = slot_away_teams[m_id]
            
            h_prob = h_freq[h_team] / num_sims
            a_prob = a_freq[a_team] / num_sims
            
            winner = h_team if match.home_score > match.away_score else a_team
            
            ko_preds.append({
                "match_id": m_id,
                "round": row_temp["round"],
                "slot_home": row_temp["slot_home"],
                "slot_away": row_temp["slot_away"],
                "predicted_home_team": h_team,
                "predicted_away_team": a_team,
                "home_score": match.home_score,
                "away_score": match.away_score,
                "home_corners": match.home_corners,
                "away_corners": match.away_corners,
                "home_yellow_cards": match.home_yellow_cards,
                "away_yellow_cards": match.away_yellow_cards,
                "home_red_cards": 0,
                "away_red_cards": 0,
                "penalties": False,
                "winner": winner,
                "home_confidence": h_prob,
                "away_confidence": a_prob
            })
            
    df_ko_preds = pd.DataFrame(ko_preds)
    path_ko_preds = os.path.join(DATA_DIR, "knockout_predictions.csv")
    df_ko_preds.to_csv(path_ko_preds, index=False)
    print(f"Saved consistent optimized knockout stage predictions to {path_ko_preds}")
    
    # 6. Print Bracket Summary
    print("\n" + "=" * 60)
    print("DECISION-OPTIMIZED CONSISTENT BRACKET PATH")
    print("=" * 60)
    
    # Print SF & Final
    for idx, row in df_ko_preds[df_ko_preds["round"].isin(["Semi-final", "Final"])].iterrows():
        print(f"{row['round']}:")
        print(f"  Slot Home: {row['slot_home']} -> {row['predicted_home_team']} (MC Prob: {row['home_confidence']:.1%})")
        print(f"  Slot Away: {row['slot_away']} -> {row['predicted_away_team']} (MC Prob: {row['away_confidence']:.1%})")
        print(f"  Predicted Score: {row['predicted_home_team']} {row['home_score']} - {row['away_score']} {row['predicted_away_team']}")
        print(f"  Predicted Corners: H:{row['home_corners']} A:{row['away_corners']} | Yellows: H:{row['home_yellow_cards']} A:{row['away_yellow_cards']}")
        print(f"  Predicted Winner: {row['winner']}")
        print("-" * 40)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num-sims", type=int, default=10000, help="Number of simulations")
    args = parser.parse_args()
    
    generate_predictions(args.num_sims)
