import os
import json
import numpy as np
import pandas as pd
from scipy.stats import nbinom
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from simulation.core import Match, STAGE
from data.features import clean_team_name

def weighted_choices(rng, seq, weights):
    """Samples one element from seq with given weights using the rng.random() method."""
    r = rng.random()
    cum_w = 0.0
    for item, w in zip(seq, weights):
        cum_w += w
        if r <= cum_w:
            return item
    return seq[-1]  # Fallback

def get_match_day(match_number: int, stage: STAGE) -> int:
    """Resolve the tournament day index (1 to 16) for a given match."""
    if stage == STAGE.GROUP_STAGE:
        from simulation.schedule import GROUP_STAGE_SCHEDULE
        if match_number in GROUP_STAGE_SCHEDULE:
            return GROUP_STAGE_SCHEDULE[match_number][1]
        return 1
    elif stage == STAGE.ROUND_OF_32:
        if match_number <= 77:
            return 4
        elif match_number <= 82:
            return 5
        else:
            return 6
    elif stage == STAGE.ROUND_OF_16:
        if match_number <= 90:
            return 7
        elif match_number <= 92:
            return 8
        elif match_number <= 94:
            return 9
        else:
            return 10
    elif stage == STAGE.QUARTER_FINALS:
        if match_number <= 98:
            return 11
        else:
            return 12
    elif stage == STAGE.SEMI_FINALS:
        if match_number == 101:
            return 13
        else:
            return 14
    elif stage == STAGE.THIRD_PLACE:
        return 15
    elif stage == STAGE.FINAL:
        return 16
    return 1

def get_geodesic_distance(city1_name: str, city2_name: str) -> float:
    """Calculate distance in kilometers between two host cities using Haversine formula."""
    coords = {
        "Mexico City": (19.4326, -99.1332),
        "Guadalajara": (20.6597, -103.3496),
        "Monterrey": (25.6866, -100.3161),
        "Toronto": (43.6532, -79.3832),
        "Vancouver": (49.2827, -123.1207),
        "Atlanta": (33.7490, -84.3880),
        "Boston": (42.0654, -71.2646),
        "Dallas": (32.7357, -97.1081),
        "Houston": (29.7604, -95.3698),
        "Kansas City": (39.0997, -94.5786),
        "Los Angeles": (33.9617, -118.3531),
        "Miami": (25.7617, -80.1918),
        "New York/New Jersey": (40.8126, -74.0743),
        "Philadelphia": (39.9526, -75.1652),
        "San Francisco": (37.3541, -121.9552),
        "Seattle": (47.6062, -122.3321)
    }
    if city1_name not in coords or city2_name not in coords:
        return 0.0
    lat1, lon1 = coords[city1_name]
    lat2, lon2 = coords[city2_name]
    
    from math import radians, sin, cos, sqrt, atan2
    R = 6371.0 # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

def sample_dixon_coles_fast(lam, mu, rho, rng):
    """Fast recursive sampling from Dixon-Coles bivariate Poisson distribution."""
    # Compute marginals up to 7 goals
    ex_l = np.exp(-lam)
    px = [ex_l]
    for x in range(1, 8):
        ex_l = ex_l * lam / x
        px.append(ex_l)
        
    ex_m = np.exp(-mu)
    py = [ex_m]
    for y in range(1, 8):
        ex_m = ex_m * mu / y
        py.append(ex_m)
        
    # Joint probabilities
    probs = []
    scores = []
    for x in range(8):
        for y in range(8):
            p = px[x] * py[y]
            if x == 0 and y == 0:
                p *= max(0.0001, 1.0 - lam * mu * rho)
            elif x == 1 and y == 0:
                p *= max(0.0001, 1.0 + mu * rho)
            elif x == 0 and y == 1:
                p *= max(0.0001, 1.0 + lam * rho)
            elif x == 1 and y == 1:
                p *= max(0.0001, 1.0 - rho)
            probs.append(p)
            scores.append((x, y))
            
    # Sample
    r = rng.random()
    cum_w = 0.0
    sum_w = sum(probs)
    for idx, w in enumerate(probs):
        cum_w += w / sum_w
        if r <= cum_w:
            return scores[idx]
    return scores[-1]

def sample_nbinom_fast(mu, alpha, rng):
    """Fast recursive sampling from Negative Binomial distribution without Scipy."""
    if alpha <= 0:
        p = np.exp(-mu)
        probs = [p]
        for k in range(1, 16):
            p = p * mu / k
            probs.append(p)
    else:
        n = 1.0 / alpha
        p_param = n / (n + mu)
        p = p_param**n
        probs = [p]
        one_minus_p = 1.0 - p_param
        for k in range(1, 16):
            p = p * (k + n - 1) / k * one_minus_p
            probs.append(p)
            
    r = rng.random()
    cum_w = 0.0
    sum_w = sum(probs)
    for idx, w in enumerate(probs):
        cum_w += w / sum_w
        if r <= cum_w:
            return idx
    return 15

class PredictedMatch(Match):
    """
    Subclass of Match that uses pre-computed lookup tables for Dixon-Coles goals, 
    Poisson corners, and Negative Binomial yellow cards models to simulate match outcomes.
    """
    # Class-level lookups for high-speed simulation
    match_lookup = {}
    altitude_lookup = {}  # separate lookup for high-altitude venues
    corners_lookup = {}
    cards_lookup = {}
    baseline_expected_goals = {}
    
    # Match IDs played at altitude (Mexico City — Estadio Azteca, 2,250m)
    ALTITUDE_MATCH_IDS = {1, 24, 53}
    
    def __init__(self, number: int, city, stage: STAGE, group=None, rng=None, **kwargs):
        super().__init__(number, city, stage, group, rng, **kwargs)
        
        self.dc_model = kwargs.get("dc_model")
        self.corners_model = kwargs.get("corners_model")
        self.cards_model = kwargs.get("cards_model")
        self.elo_history = kwargs.get("elo_history")
        
        # Simulated statistics
        self.home_corners = None
        self.away_corners = None
        self.home_yellow_cards = None
        self.away_yellow_cards = None

    @classmethod
    def precompute_all_matchups(cls, teams_list, dc_model, corners_model, cards_model, elo_history):
        """Populates class-level lookups for all pairs of teams."""
        print(f"Precomputing simulation tables for {len(teams_list)} teams...")
        from scipy.stats import poisson, nbinom
        
        # Clean all names first
        cleaned_teams = [clean_team_name(t) for t in teams_list]
        alpha_cards = cards_model.dispersion if cards_model else 0.0739
        
        # Load overrides once for efficiency
        overrides = {}
        overrides_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "team_overrides.json"))
        if os.path.exists(overrides_path):
            try:
                with open(overrides_path, 'r') as f:
                    overrides = json.load(f)
            except Exception:
                pass

        def get_team_params(team_name):
            if team_name in dc_model.team_to_idx:
                idx = dc_model.team_to_idx[team_name]
                return dc_model.posterior_means["alpha"][idx], dc_model.posterior_means["beta"][idx]
            else:
                cov = dc_model.latest_covariates.get(team_name, {"elo": 1500.0, "squad_value": 1_000_000.0})
                elo_std = (cov["elo"] - dc_model.covariate_stats["elo_mean"]) / dc_model.covariate_stats["elo_std"]
                log_sq_std = (np.log(cov["squad_value"]) - dc_model.covariate_stats["log_squad_mean"]) / dc_model.covariate_stats["log_squad_std"]
                
                def get_posterior_mean(var):
                    if hasattr(dc_model, "trace") and dc_model.trace is not None:
                        return float(dc_model.trace.posterior[var].mean())
                    else:
                        return float(dc_model.posterior_samples[var].mean())
                
                theta_a0 = get_posterior_mean("theta_a0")
                theta_a_elo = get_posterior_mean("theta_a_elo")
                theta_a_sq = get_posterior_mean("theta_a_sq")
                
                theta_b0 = get_posterior_mean("theta_b0")
                theta_b_elo = get_posterior_mean("theta_b_elo")
                theta_b_sq = get_posterior_mean("theta_b_sq")
                
                alpha_pred = theta_a0 + theta_a_elo * elo_std + theta_a_sq * log_sq_std
                beta_pred = theta_b0 + theta_b_elo * elo_std + theta_b_sq * log_sq_std
                return alpha_pred, beta_pred

        def apply_overrides(team_name, alpha_val, beta_val):
            if team_name in overrides:
                t_over = overrides[team_name]
                if "alpha_offset" in t_over:
                    alpha_val += t_over["alpha_offset"]
                if "beta_offset" in t_over:
                    beta_val += t_over["beta_offset"]
            return alpha_val, beta_val

        for t1 in cleaned_teams:
            for t2 in cleaned_teams:
                if t1 == t2:
                    continue
                
                # 1. Goals lookup (neutral = True and False)
                alpha_h_base, beta_h_base = get_team_params(t1)
                alpha_a_base, beta_a_base = get_team_params(t2)
                alpha_h_base, beta_h_base = apply_overrides(t1, alpha_h_base, beta_h_base)
                alpha_a_base, beta_a_base = apply_overrides(t2, alpha_a_base, beta_a_base)
                
                gamma = dc_model.posterior_means["gamma"]
                
                for neutral in [True, False]:
                    # Keep legacy tables populated for external lookup compatibility
                    prob_matrix = dc_model.predict_match_proba(t1, t2, neutral=neutral)
                    
                    scores = []
                    probs = []
                    for x in range(prob_matrix.shape[0]):
                        for y in range(prob_matrix.shape[1]):
                            scores.append((x, y))
                            probs.append(prob_matrix[x, y])
                    
                    sum_p = sum(probs)
                    if sum_p > 0:
                        probs = [p / sum_p for p in probs]
                    
                    kd_scores = []
                    kd_probs = []
                    for x in range(prob_matrix.shape[0]):
                        for y in range(prob_matrix.shape[1]):
                            if x != y:
                                kd_scores.append((x, y))
                                kd_probs.append(prob_matrix[x, y])
                    
                    sum_kd = sum(kd_probs)
                    if sum_kd > 0:
                        kd_probs = [p / sum_kd for p in kd_probs]
                    else:
                        kd_scores = [(1, 0)]
                        kd_probs = [1.0]
                    
                    cls.match_lookup[(t1, t2, neutral)] = (scores, probs, kd_scores, kd_probs)
                    
                    # Store baseline expectations for dynamic updates
                    home_adv = 0.0 if neutral else 1.0
                    lam_base = np.exp(alpha_h_base + beta_a_base + gamma * home_adv)
                    mu_base = np.exp(alpha_a_base + beta_h_base)
                    cls.baseline_expected_goals[(t1, t2, neutral)] = (lam_base, mu_base)
                
                # Also precompute altitude-adjusted version
                for neutral in [True, False]:
                    prob_matrix_alt = dc_model.predict_match_proba(t1, t2, neutral=neutral, altitude=True)
                    
                    scores_alt, probs_alt = [], []
                    for x in range(prob_matrix_alt.shape[0]):
                        for y in range(prob_matrix_alt.shape[1]):
                            scores_alt.append((x, y))
                            probs_alt.append(prob_matrix_alt[x, y])
                    sum_pa = sum(probs_alt)
                    if sum_pa > 0:
                        probs_alt = [p / sum_pa for p in probs_alt]
                    
                    cls.altitude_lookup[(t1, t2, neutral)] = (scores_alt, probs_alt, [], [])
                
                # 2. Corners lookup
                lam_c1 = corners_model.predict_corners(alpha_h_base, beta_a_base, team_name=t1, opp_name=t2)
                c_probs1 = [poisson.pmf(c, lam_c1) for c in range(26)]
                sum_c1 = sum(c_probs1)
                if sum_c1 > 0:
                    c_probs1 = [p / sum_c1 for p in c_probs1]
                cum_c1 = np.cumsum(c_probs1)
                cls.corners_lookup[(t1, t2)] = (lam_c1, cum_c1)
                
                # 3. Cards lookup
                def get_latest_elo(team_name):
                    if elo_history and team_name in elo_history:
                        return elo_history[team_name][-1][1]
                    return 1500.0
                
                elo1 = get_latest_elo(t1)
                elo2 = get_latest_elo(t2)
                
                for is_ko in [0, 1]:
                    mu_cards = cards_model.predict_cards(elo1, elo2, is_knockout=is_ko)
                    if alpha_cards <= 0:
                        card_probs = [poisson.pmf(y, mu_cards) for y in range(16)]
                    else:
                        n = 1.0 / alpha_cards
                        p_param = n / (n + mu_cards)
                        card_probs = [nbinom.pmf(y, n, p_param) for y in range(16)]
                    sum_y = sum(card_probs)
                    if sum_y > 0:
                        card_probs = [p / sum_y for p in card_probs]
                    cum_y = np.cumsum(card_probs)
                    cls.cards_lookup[(t1, t2, is_ko)] = (mu_cards, cum_y)
                    
        print(f"Precomputation complete! Precomputed matchups: {len(cls.match_lookup)}")

    def play(self):
        """Simulates match goals, corners, and yellow cards using fast lookups."""
        h_name = clean_team_name(self.home_team.name)
        a_name = clean_team_name(self.away_team.name)
        
        # Host nations get home advantage (neutral=False)
        is_host_h = self.home_team.name in ["USA", "Canada", "Mexico", "United States"]
        neutral = False if is_host_h else True
        
        # 1. Update team locations and travel distance
        if hasattr(self.home_team, 'current_city') and self.home_team.current_city is not None:
            if self.home_team.current_city != self.city.name:
                dist = get_geodesic_distance(self.home_team.current_city, self.city.name)
                self.home_team.total_travel += dist
        self.home_team.current_city = self.city.name
        
        if hasattr(self.away_team, 'current_city') and self.away_team.current_city is not None:
            if self.away_team.current_city != self.city.name:
                dist = get_geodesic_distance(self.away_team.current_city, self.city.name)
                self.away_team.total_travel += dist
        self.away_team.current_city = self.city.name

        # 2. Rest day calculation
        day = get_match_day(self.number, self.stage)
        
        rest_h = 4
        if hasattr(self.home_team, 'last_match_day') and self.home_team.last_match_day is not None:
            rest_h = day - self.home_team.last_match_day
            
        rest_a = 4
        if hasattr(self.away_team, 'last_match_day') and self.away_team.last_match_day is not None:
            rest_a = day - self.away_team.last_match_day
            
        rest_diff = rest_h - rest_a
        if rest_diff > 0:
            rest_factor_h = 1.0 + 0.02 * min(rest_diff, 3)
            rest_factor_a = 1.0 - 0.01 * min(rest_diff, 3)
        elif rest_diff < 0:
            rest_factor_h = 1.0 - 0.01 * min(abs(rest_diff), 3)
            rest_factor_a = 1.0 + 0.02 * min(abs(rest_diff), 3)
        else:
            rest_factor_h = 1.0
            rest_factor_a = 1.0
            
        # 3. Travel fatigue calculation
        travel_h = self.home_team.total_travel if hasattr(self.home_team, 'total_travel') else 0.0
        travel_a = self.away_team.total_travel if hasattr(self.away_team, 'total_travel') else 0.0
        travel_factor_h = max(0.95, 1.0 - 0.005 * (travel_h / 1000.0))
        travel_factor_a = max(0.95, 1.0 - 0.005 * (travel_a / 1000.0))
        
        # 4. ELO scaling factors
        elo_h = self.home_team.elo if hasattr(self.home_team, 'elo') else 1500.0
        elo_a = self.away_team.elo if hasattr(self.away_team, 'elo') else 1500.0
        init_elo_h = self.home_team.initial_elo if hasattr(self.home_team, 'initial_elo') else 1500.0
        init_elo_a = self.away_team.initial_elo if hasattr(self.away_team, 'initial_elo') else 1500.0
        
        elo_change_h = elo_h - init_elo_h
        elo_change_a = elo_a - init_elo_a
        
        elo_factor_h = np.exp(0.001828 * elo_change_h - 0.001734 * elo_change_a)
        elo_factor_a = np.exp(0.001828 * elo_change_a - 0.001734 * elo_change_h)
        
        # 5. Calculate expected goals dynamically
        key = (h_name, a_name, neutral)
        if key in self.baseline_expected_goals:
            lam_base, mu_base = self.baseline_expected_goals[key]
        else:
            lam_base, mu_base = 1.0, 1.0
            
        lam = lam_base * rest_factor_h * travel_factor_h * elo_factor_h
        mu = mu_base * rest_factor_a * travel_factor_a * elo_factor_a
        
        if self.number in self.ALTITUDE_MATCH_IDS:
            lam *= 0.88
            mu *= 0.88
            
        # 6. Sample goals
        rho = self.dc_model.posterior_means.get("rho", -0.0871) if self.dc_model else -0.0871
        
        if self.stage == STAGE.GROUP_STAGE:
            self.home_score, self.away_score = sample_dixon_coles_fast(lam, mu, rho, self._rng)
        else:
            while True:
                h, a = sample_dixon_coles_fast(lam, mu, rho, self._rng)
                if h != a:
                    self.home_score, self.away_score = h, a
                    break
                    
        # 7. Update Elo ratings after match resolution
        if self.home_score > self.away_score:
            W_h = 1.0
        elif self.home_score < self.away_score:
            W_h = 0.0
        else:
            W_h = 0.5
            
        K = 60 if self.stage != STAGE.GROUP_STAGE else 50
        neutral_adj = 0.0 if neutral else 100.0
        d_E = elo_h - elo_a + neutral_adj
        W_e_h = 1.0 / (10**(-d_E / 400.0) + 1.0)
        
        delta_elo = K * (W_h - W_e_h)
        
        if hasattr(self.home_team, 'elo'):
            self.home_team.elo += delta_elo
        if hasattr(self.away_team, 'elo'):
            self.away_team.elo -= delta_elo
            
        self.home_team.last_match_day = day
        self.away_team.last_match_day = day

        # Helper function for fast cumulative lookup sampling
        def sample_from_cum(cum_probs):
            r = self._rng.random()
            for idx, p in enumerate(cum_probs):
                if r <= p:
                    return idx
            return len(cum_probs) - 1

        # 8. Corners lookup
        tup_h = self.corners_lookup.get((h_name, a_name))
        tup_a = self.corners_lookup.get((a_name, h_name))
        self.home_corners = sample_from_cum(tup_h[1]) if tup_h is not None else 4
        self.away_corners = sample_from_cum(tup_a[1]) if tup_a is not None else 4

        # 9. Yellow Cards lookup (dynamically updated using current Elo values)
        is_ko = 1 if self.stage != STAGE.GROUP_STAGE else 0
        
        if self.cards_model:
            c0 = self.cards_model.coefficients.get("intercept", np.log(1.75))
            c1 = self.cards_model.coefficients.get("elo_diff_coef", -0.001)
            c2 = self.cards_model.coefficients.get("is_knockout_coef", 0.18)
            alpha_cards = self.cards_model.dispersion
            
            # Recalculate ELOs (as they were updated just above)
            new_elo_h = self.home_team.elo if hasattr(self.home_team, 'elo') else 1500.0
            new_elo_a = self.away_team.elo if hasattr(self.away_team, 'elo') else 1500.0
            
            elo_diff_h = new_elo_a - new_elo_h
            log_mu_h = c0 + c1 * elo_diff_h + c2 * is_ko
            mu_h = np.exp(log_mu_h)
            
            elo_diff_a = new_elo_h - new_elo_a
            log_mu_a = c0 + c1 * elo_diff_a + c2 * is_ko
            mu_a = np.exp(log_mu_a)
            
            self.home_yellow_cards = sample_nbinom_fast(mu_h, alpha_cards, self._rng)
            self.away_yellow_cards = sample_nbinom_fast(mu_a, alpha_cards, self._rng)
        else:
            self.home_yellow_cards = 1
            self.away_yellow_cards = 1

        return self.home_score, self.away_score
