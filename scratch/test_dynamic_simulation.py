import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from models.dixon_coles import BayesianDixonColes
from models.corners import CornersModel
from models.cards import CardsModel, load_elo_history
from simulation.sim import Competition
from simulation.match_predictor import PredictedMatch

def test_single_run():
    print("Loading models and data...")
    dc_model = BayesianDixonColes()
    dc_model.load_model("dixon_coles_fit")
    corners_model = CornersModel()
    corners_model.load_model()
    cards_model = CardsModel()
    cards_model.load_model()
    elo_history = load_elo_history()
    
    teams_json_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "wc_2026_teams.json"))
    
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
    
    print("\nRunning single simulation run...")
    comp.reset(new_seed=42)
    
    # Store initial Elo for a few teams
    mexico = next(t for t in comp.teams if t.name == "Mexico")
    usa = next(t for t in comp.teams if t.name == "USA")
    canada = next(t for t in comp.teams if t.name == "Canada")
    
    initial_mexico_elo = mexico.elo
    initial_usa_elo = usa.elo
    initial_canada_elo = canada.elo
    
    print(f"Initial Elos: Mexico={initial_mexico_elo:.2f}, USA={initial_usa_elo:.2f}, Canada={initial_canada_elo:.2f}")
    
    # Run the tournament
    comp.simulate()
    
    print("\nSimulation complete! Checking results:")
    print(f"Champion: {comp.champion.name}")
    print(f"Runner-up: {comp.runner_up.name}")
    print(f"Third place: {comp.third_place.name}")
    
    print(f"\nFinal Elos: Mexico={mexico.elo:.2f} (diff={mexico.elo - initial_mexico_elo:+.2f})")
    print(f"Final Elos: USA={usa.elo:.2f} (diff={usa.elo - initial_usa_elo:+.2f})")
    print(f"Final Elos: Canada={canada.elo:.2f} (diff={canada.elo - initial_canada_elo:+.2f})")
    
    print(f"\nTravel Distances:")
    print(f"Mexico total travel distance: {mexico.total_travel:.2f} km")
    print(f"USA total travel distance: {usa.total_travel:.2f} km")
    print(f"Canada total travel distance: {canada.total_travel:.2f} km")
    
    print("\nVerifying match records and rest days/cards:")
    for match in comp.all_matches[:5]:
        print(f"Match {match.number}: {match.home_team.name} vs {match.away_team.name}")
        print(f"  Score: {match.home_score} - {match.away_score}")
        print(f"  Yellow Cards: {match.home_yellow_cards} - {match.away_yellow_cards}")
        print(f"  Corners: {match.home_corners} - {match.away_corners}")
        print(f"  City: {match.city.name}")
        
    print("\nProfiling speed for 1,000 simulations...")
    start_time = time.time()
    for run in range(1000):
        comp.reset(new_seed=100 + run)
        comp.simulate()
    end_time = time.time()
    print(f"1,000 simulations finished in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    test_single_run()
