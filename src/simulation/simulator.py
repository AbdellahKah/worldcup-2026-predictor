import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.dixon_coles import BayesianDixonColes
from models.corners import CornersModel
from models.cards import CardsModel, load_elo_history
from simulation.sim import Competition
from simulation.match_predictor import PredictedMatch, clean_team_name

MODEL_FIT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_fit"))
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

def run_chunk(args_tup):
    start_idx, chunk_size, teams_json_path = args_tup
    
    # Load inside worker to avoid multiprocessing sharing issues
    from models.dixon_coles import BayesianDixonColes
    from models.corners import CornersModel
    from models.cards import CardsModel, load_elo_history
    from simulation.sim import Competition
    from simulation.match_predictor import PredictedMatch
    from simulation.core import STAGE
    
    dc_model = BayesianDixonColes()
    dc_model.load_model("dixon_coles_fit")
    corners_model = CornersModel()
    corners_model.load_model()
    cards_model = CardsModel()
    cards_model.load_model()
    elo_history = load_elo_history()
    
    comp = Competition.from_json_file(
        teams_json_path,
        match_class=PredictedMatch,
        match_kwargs={
            "dc_model": dc_model,
            "corners_model": corners_model,
            "cards_model": cards_model,
            "elo_history": elo_history
        }
    )
    
    teams_list = [team.name for team in comp.teams]
    PredictedMatch.precompute_all_matchups(
        teams_list, dc_model, corners_model, cards_model, elo_history
    )
    
    progression_counts = {
        team.name: {
            "group_stage": 0, "round_of_32": 0, "round_of_16": 0,
            "quarter_final": 0, "semi_final": 0, "finalist": 0, "champion": 0
        }
        for team in comp.teams
    }
    
    match_stats = {
        m_num: {
            "home_goals_sum": 0.0, "away_goals_sum": 0.0,
            "home_corners_sum": 0.0, "away_corners_sum": 0.0,
            "home_cards_sum": 0.0, "away_cards_sum": 0.0,
            "count": 0
        }
        for m_num in range(1, 105)
    }
    
    for i in range(chunk_size):
        sim_idx = start_idx + i
        comp.reset(new_seed=sim_idx)
        comp.simulate()
        
        for team in comp.teams:
            progression_counts[team.name]["group_stage"] += 1
            
        for match in comp.all_matches:
            m_num = match.number
            match_stats[m_num]["home_goals_sum"] += match.home_score
            match_stats[m_num]["away_goals_sum"] += match.away_score
            match_stats[m_num]["home_corners_sum"] += match.home_corners
            match_stats[m_num]["away_corners_sum"] += match.away_corners
            match_stats[m_num]["home_cards_sum"] += match.home_yellow_cards
            match_stats[m_num]["away_cards_sum"] += match.away_yellow_cards
            match_stats[m_num]["count"] += 1
            
            h_team = match.home_team.name
            a_team = match.away_team.name
            stage = match.stage
            
            if stage == STAGE.ROUND_OF_32:
                progression_counts[h_team]["round_of_32"] += 1
                progression_counts[a_team]["round_of_32"] += 1
            elif stage == STAGE.ROUND_OF_16:
                progression_counts[h_team]["round_of_16"] += 1
                progression_counts[a_team]["round_of_16"] += 1
            elif stage == STAGE.QUARTER_FINALS:
                progression_counts[h_team]["quarter_final"] += 1
                progression_counts[a_team]["quarter_final"] += 1
            elif stage == STAGE.SEMI_FINALS:
                progression_counts[h_team]["semi_final"] += 1
                progression_counts[a_team]["semi_final"] += 1
            elif stage == STAGE.FINAL:
                progression_counts[h_team]["finalist"] += 1
                progression_counts[a_team]["finalist"] += 1
                
        if comp.champion:
            progression_counts[comp.champion.name]["champion"] += 1
            
    return progression_counts, match_stats


def run_monte_carlo(num_sims=10000):
    print("=" * 60)
    print(f"RUNNING {num_sims:,} MONTE CARLO SIMULATIONS")
    print("=" * 60)
    
    import multiprocessing
    num_workers = min(multiprocessing.cpu_count(), 12)
    chunk_size = num_sims // num_workers
    remainder = num_sims % num_workers
    
    chunks = []
    curr_idx = 0
    for i in range(num_workers):
        size = chunk_size + (1 if i < remainder else 0)
        chunks.append((curr_idx, size, os.path.join(DATA_DIR, "wc_2026_teams.json")))
        curr_idx += size
        
    print(f"Spawning {num_workers} processes to run {num_sims:,} simulations...")
    
    with multiprocessing.Pool(num_workers) as pool:
        results = []
        for res in tqdm(pool.imap_unordered(run_chunk, chunks), total=len(chunks)):
            results.append(res)
            
    print("\nAggregating results...")
    
    # Initialize aggregated counters
    first_res = results[0][0]
    progression_counts = {
        team: {stage: 0 for stage in stages}
        for team, stages in first_res.items()
    }
    match_stats = {
        m_num: {
            "home_goals_sum": 0.0, "away_goals_sum": 0.0,
            "home_corners_sum": 0.0, "away_corners_sum": 0.0,
            "home_cards_sum": 0.0, "away_cards_sum": 0.0,
            "count": 0
        }
        for m_num in range(1, 105)
    }
    
    for prog, m_stat in results:
        # Sum team progression
        for team, stages in prog.items():
            for stage, val in stages.items():
                progression_counts[team][stage] += val
        # Sum match stats
        for m_num, stats in m_stat.items():
            for key in stats:
                match_stats[m_num][key] += stats[key]
            
    # 6. Aggregate results
    print("\nAggregating results...")
    
    # Team progression table
    prog_rows = []
    for team, counts in progression_counts.items():
        row = {"team": team}
        for stage, val in counts.items():
            row[stage] = val / num_sims
        prog_rows.append(row)
        
    df_prog = pd.DataFrame(prog_rows)
    # Sort by Champion probability
    df_prog = df_prog.sort_values(by="champion", ascending=False)
    path_prog = os.path.join(DATA_DIR, "team_progression_probabilities.csv")
    df_prog.to_csv(path_prog, index=False)
    print(f"Saved team progression probabilities to {path_prog}")
    
    # Match slot expectations table
    match_rows = []
    for m_num, stats in match_stats.items():
        count = stats["count"]
        row = {
            "match_id": m_num,
            "expected_home_goals": stats["home_goals_sum"] / count,
            "expected_away_goals": stats["away_goals_sum"] / count,
            "expected_home_corners": stats["home_corners_sum"] / count,
            "expected_away_corners": stats["away_corners_sum"] / count,
            "expected_home_cards": stats["home_cards_sum"] / count,
            "expected_away_cards": stats["away_cards_sum"] / count
        }
        match_rows.append(row)
        
    df_match = pd.DataFrame(match_rows)
    path_match = os.path.join(DATA_DIR, "match_slot_expectations.csv")
    df_match.to_csv(path_match, index=False)
    print(f"Saved match slot expectations to {path_match}")
    
    # Print nice summary
    print("\n" + "=" * 50)
    print("SIMULATION SUMMARY")
    print("=" * 50)
    print("Top 10 Most Likely Champions:")
    for idx, row in df_prog.head(10).iterrows():
        print(f"  {row['team']:20s} Win Prob: {row['champion']:.2%} | Finalist: {row['finalist']:.2%} | SF: {row['semi_final']:.2%}")
        
    print("\nHost Nations Performance:")
    hosts = ["USA", "Canada", "Mexico", "United States"]
    for idx, row in df_prog[df_prog['team'].isin(hosts)].iterrows():
         print(f"  {row['team']:20s} Win Prob: {row['champion']:.2%} | SF: {row['semi_final']:.2%} | QF: {row['quarter_final']:.2%}")

if __name__ == "__main__":
    # Can run smaller size for validation if needed, or 10,000 for standard
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num-sims", type=int, default=10000, help="Number of simulations")
    args = parser.parse_args()
    
    run_monte_carlo(args.num_sims)
