import os
import json
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
TRAINING_FEATURES_CSV = os.path.join(DATA_DIR, "training_features.csv")
MODEL_FIT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_fit"))

# Dixon-Coles low score adjustment helper in PyTensor
def log_tau_pt(x, y, lam, mu, rho):
    tau = pt.ones_like(x, dtype='float64')
    
    is_00 = pt.and_(pt.eq(x, 0), pt.eq(y, 0))
    is_10 = pt.and_(pt.eq(x, 1), pt.eq(y, 0))
    is_01 = pt.and_(pt.eq(x, 0), pt.eq(y, 1))
    is_11 = pt.and_(pt.eq(x, 1), pt.eq(y, 1))
    
    tau = pt.switch(is_00, 1.0 - lam * mu * rho, tau)
    tau = pt.switch(is_10, 1.0 + mu * rho, tau)
    tau = pt.switch(is_01, 1.0 + lam * rho, tau)
    tau = pt.switch(is_11, 1.0 - rho, tau)
    
    tau = pt.clip(tau, 1e-10, 10.0)
    return pt.log(tau)

def calculate_time_decay_weights(dates, reference_date, half_life_days=180):
    """Calculates exponential time decay weights for matches."""
    days_ago = (pd.to_datetime(reference_date) - pd.to_datetime(dates)).dt.days
    weights = np.exp(-np.log(2) * days_ago / half_life_days)
    return weights

class BayesianDixonColes:
    def __init__(self, training_window_months=30):
        self.training_window_months = training_window_months
        self.team_to_idx = {}
        self.idx_to_team = {}
        self.covariate_stats = {}
        self.latest_covariates = {}
        self.trace = None
        self.posterior_means = {}

    def prepare_data(self, df, ref_date):
        """Filters matches, builds team index, and standardizes covariates."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        
        # Filter to training window
        start_date = pd.to_datetime(ref_date) - pd.DateOffset(months=self.training_window_months)
        df_train = df[(df['date'] >= start_date) & (df['date'] < pd.to_datetime(ref_date))].copy()
        
        # Clean missing values
        df_train = df_train.dropna(subset=['home_score', 'away_score'])
        
        # List of all teams
        all_teams = sorted(list(set(df_train['home_team'].tolist() + df_train['away_team'].tolist())))
        self.team_to_idx = {team: idx for idx, team in enumerate(all_teams)}
        self.idx_to_team = {idx: team for team, idx in self.team_to_idx.items()}
        
        # Calculate latest ELO and Squad Values for standardization
        elo_vals = []
        squad_vals = []
        
        for team in all_teams:
            # Find latest match of the team in the training set
            team_matches = df_train[(df_train['home_team'] == team) | (df_train['away_team'] == team)]
            if len(team_matches) > 0:
                latest_match = team_matches.iloc[-1]
                if latest_match['home_team'] == team:
                    elo = latest_match['home_elo']
                    sq = latest_match['home_squad_value']
                else:
                    elo = latest_match['away_elo']
                    sq = latest_match['away_squad_value']
            else:
                elo = 1500.0
                sq = 1_000_000.0
                
            self.latest_covariates[team] = {"elo": elo, "squad_value": sq}
            elo_vals.append(elo)
            squad_vals.append(np.log(sq))
            
        # Compute standardization stats
        self.covariate_stats = {
            "elo_mean": float(np.mean(elo_vals)),
            "elo_std": float(np.std(elo_vals)) if np.std(elo_vals) > 0 else 1.0,
            "log_squad_mean": float(np.mean(squad_vals)),
            "log_squad_std": float(np.std(squad_vals)) if np.std(squad_vals) > 0 else 1.0
        }
        
        # Map matches to training arrays
        home_idx = df_train['home_team'].map(self.team_to_idx).values
        away_idx = df_train['away_team'].map(self.team_to_idx).values
        
        # Covariates matrices for the PyMC model
        elo_cov = np.array([self.latest_covariates[t]["elo"] for t in all_teams])
        log_sq_cov = np.array([np.log(self.latest_covariates[t]["squad_value"]) for t in all_teams])
        
        # Standardize
        elo_std = (elo_cov - self.covariate_stats["elo_mean"]) / self.covariate_stats["elo_std"]
        log_sq_std = (log_sq_cov - self.covariate_stats["log_squad_mean"]) / self.covariate_stats["log_squad_std"]
        
        # Time decay weights
        weights = calculate_time_decay_weights(df_train['date'], ref_date).values
        
        # Neutral venue indicator
        home_adv = (~df_train['neutral']).astype(float).values
        
        return {
            "home_idx": home_idx,
            "away_idx": away_idx,
            "home_goals": df_train['home_score'].values.astype(float),
            "away_goals": df_train['away_score'].values.astype(float),
            "elo_std": elo_std,
            "log_sq_std": log_sq_std,
            "weights": weights,
            "home_adv": home_adv,
            "n_teams": len(all_teams)
        }

    def fit(self, data_dict, draws=1000, tune=1000, chains=2, random_seed=42):
        """Builds and samples the PyMC Hierarchical Dixon-Coles model."""
        n_teams = data_dict["n_teams"]
        
        print(f"Building PyMC model for {n_teams} teams and {len(data_dict['home_goals'])} matches...")
        
        with pm.Model() as model:
            # Global hyper-priors for regression coefficients
            theta_a0 = pm.Normal("theta_a0", mu=0.0, sigma=1.0)
            theta_a_elo = pm.Normal("theta_a_elo", mu=0.5, sigma=1.0)
            theta_a_sq = pm.Normal("theta_a_sq", mu=0.2, sigma=1.0)
            
            theta_b0 = pm.Normal("theta_b0", mu=0.0, sigma=1.0)
            theta_b_elo = pm.Normal("theta_b_elo", mu=-0.5, sigma=1.0)
            theta_b_sq = pm.Normal("theta_b_sq", mu=-0.2, sigma=1.0)
            
            sigma_a = pm.HalfNormal("sigma_a", sigma=0.5)
            sigma_b = pm.HalfNormal("sigma_b", sigma=0.5)
            
            # Team latent parameters
            mu_a = theta_a0 + theta_a_elo * data_dict["elo_std"] + theta_a_sq * data_dict["log_sq_std"]
            mu_b = theta_b0 + theta_b_elo * data_dict["elo_std"] + theta_b_sq * data_dict["log_sq_std"]
            
            # Non-centered parameterization for stable sampling
            a_offset = pm.Normal("a_offset", mu=0, sigma=1, shape=n_teams)
            b_offset = pm.Normal("b_offset", mu=0, sigma=1, shape=n_teams)
            
            alpha = pm.Deterministic("alpha", mu_a + a_offset * sigma_a)
            beta = pm.Deterministic("beta", mu_b + b_offset * sigma_b)
            
            # Sum-to-zero constraint (optional but standard to make parameters identifiable)
            # Instead, we identify them by anchoring them to covariates, which resolves identifiability.
            
            # Global home advantage & Dixon-Coles dependency parameter
            gamma = pm.Normal("gamma", mu=0.3, sigma=0.1)
            rho = pm.Uniform("rho", lower=-0.25, upper=0.25)
            
            # Expectations for each match
            h_idx = data_dict["home_idx"]
            a_idx = data_dict["away_idx"]
            
            log_lambda = alpha[h_idx] + beta[a_idx] + gamma * data_dict["home_adv"]
            log_mu = alpha[a_idx] + beta[h_idx]
            
            lambda_ = pm.math.exp(log_lambda)
            mu_ = pm.math.exp(log_mu)
            
            # Log-likelihood of independent Poissons
            log_lik_home = data_dict["home_goals"] * log_lambda - lambda_ - pt.gammaln(data_dict["home_goals"] + 1)
            log_lik_away = data_dict["away_goals"] * log_mu - mu_ - pt.gammaln(data_dict["away_goals"] + 1)
            
            # Dixon-Coles low-score correction log-likelihood
            log_lik_corr = log_tau_pt(data_dict["home_goals"], data_dict["away_goals"], lambda_, mu_, rho)
            
            # Sum log-likelihood weighted by time decay
            total_log_lik = log_lik_home + log_lik_away + log_lik_corr
            weighted_log_lik = total_log_lik * data_dict["weights"]
            
            pm.Potential("weighted_likelihood", pt.sum(weighted_log_lik))
            
            # Fit model
            print("Sampling posterior trace...")
            self.trace = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                random_seed=random_seed,
                return_inferencedata=True
            )
            
        print("Sampling complete. Extracting posterior means...")
        self.posterior_means = {
            "alpha": self.trace.posterior["alpha"].mean(dim=("chain", "draw")).values,
            "beta": self.trace.posterior["beta"].mean(dim=("chain", "draw")).values,
            "gamma": float(self.trace.posterior["gamma"].mean()),
            "rho": float(self.trace.posterior["rho"].mean())
        }
        
    def predict_match_proba(self, home_team, away_team, neutral=True, max_goals=10, altitude=False):
        """
        Calculates the joint score probability matrix for a matchup.
        Returns a 2D numpy array of shape (max_goals+1, max_goals+1).
        """
        # Resolve team indexes
        h_idx = self.team_to_idx.get(home_team)
        a_idx = self.team_to_idx.get(away_team)
        
        # Default parameters if team is not in training set (uses hierarchical group-level parameters)
        def get_team_params(team):
            if team in self.team_to_idx:
                idx = self.team_to_idx[team]
                return self.posterior_means["alpha"][idx], self.posterior_means["beta"][idx]
            else:
                # Calculate from latest ELO and Squad Value
                cov = self.latest_covariates.get(team, {"elo": 1500.0, "squad_value": 1_000_000.0})
                elo_std = (cov["elo"] - self.covariate_stats["elo_mean"]) / self.covariate_stats["elo_std"]
                log_sq_std = (np.log(cov["squad_value"]) - self.covariate_stats["log_squad_mean"]) / self.covariate_stats["log_squad_std"]
                
                # Get hyper-parameters
                def get_posterior_mean(var):
                    if hasattr(self, "trace") and self.trace is not None:
                        return float(self.trace.posterior[var].mean())
                    else:
                        return float(self.posterior_samples[var].mean())
                
                theta_a0 = get_posterior_mean("theta_a0")
                theta_a_elo = get_posterior_mean("theta_a_elo")
                theta_a_sq = get_posterior_mean("theta_a_sq")
                
                theta_b0 = get_posterior_mean("theta_b0")
                theta_b_elo = get_posterior_mean("theta_b_elo")
                theta_b_sq = get_posterior_mean("theta_b_sq")
                
                alpha_pred = theta_a0 + theta_a_elo * elo_std + theta_a_sq * log_sq_std
                beta_pred = theta_b0 + theta_b_elo * elo_std + theta_b_sq * log_sq_std
                return alpha_pred, beta_pred
                
        alpha_h, beta_h = get_team_params(home_team)
        alpha_a, beta_a = get_team_params(away_team)
        
        # Load overrides if available
        overrides = {}
        overrides_path = os.path.join(DATA_DIR, "team_overrides.json")
        if os.path.exists(overrides_path):
            try:
                with open(overrides_path, 'r') as f:
                    overrides = json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load team overrides: {e}")

        # Apply overrides to parameters
        def apply_overrides(team_name, alpha_val, beta_val):
            if team_name in overrides:
                t_over = overrides[team_name]
                if "alpha_offset" in t_over:
                    alpha_val += t_over["alpha_offset"]
                if "beta_offset" in t_over:
                    beta_val += t_over["beta_offset"]
            return alpha_val, beta_val

        alpha_h, beta_h = apply_overrides(home_team, alpha_h, beta_h)
        alpha_a, beta_a = apply_overrides(away_team, alpha_a, beta_a)

        gamma = self.posterior_means["gamma"]
        rho = self.posterior_means["rho"]
        
        # Calculate expectations
        home_adv = 0.0 if neutral else 1.0
        lam = np.exp(alpha_h + beta_a + gamma * home_adv)
        mu = np.exp(alpha_a + beta_h)
        
        # Altitude adjustment: Mexico City (2,250m) reduces goals ~12%
        # Scientific basis: reduced oxygen at altitude impairs aerobic performance
        if altitude:
            lam *= 0.88
            mu  *= 0.88
        
        # Compute Poisson probabilities
        from scipy.stats import poisson
        prob_matrix = np.zeros((max_goals + 1, max_goals + 1))
        
        for x in range(max_goals + 1):
            for y in range(max_goals + 1):
                p_x = poisson.pmf(x, lam)
                p_y = poisson.pmf(y, mu)
                
                # Dixon-Coles correction factor
                tau = 1.0
                if x == 0 and y == 0:
                    tau = 1.0 - lam * mu * rho
                elif x == 1 and y == 0:
                    tau = 1.0 + mu * rho
                elif x == 0 and y == 1:
                    tau = 1.0 + lam * rho
                elif x == 1 and y == 1:
                    tau = 1.0 - rho
                    
                prob_matrix[x, y] = max(tau * p_x * p_y, 0.0)
                
        # Normalize matrix to sum to 1
        total_p = prob_matrix.sum()
        if total_p > 0:
            prob_matrix /= total_p
            
        return prob_matrix

    def save_model(self, model_name="dixon_coles_fit"):
        """Saves posterior trace and dictionary configuration to disk using pickle."""
        os.makedirs(MODEL_FIT_DIR, exist_ok=True)
        
        # Extract posterior samples as a dictionary of numpy arrays
        posterior_samples = {}
        for var in self.trace.posterior.data_vars:
            posterior_samples[var] = self.trace.posterior[var].values
            
        model_data = {
            "posterior_samples": posterior_samples,
            "team_to_idx": self.team_to_idx,
            "covariate_stats": self.covariate_stats,
            "latest_covariates": self.latest_covariates,
            "posterior_means": {
                "alpha": self.posterior_means["alpha"].tolist(),
                "beta": self.posterior_means["beta"].tolist(),
                "gamma": self.posterior_means["gamma"],
                "rho": self.posterior_means["rho"]
            }
        }
        
        data_path = os.path.join(MODEL_FIT_DIR, f"{model_name}.pkl")
        import pickle
        with open(data_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"Model saved successfully to {data_path}")

    def load_model(self, model_name="dixon_coles_fit"):
        """Loads a pre-fitted model from disk using pickle."""
        data_path = os.path.join(MODEL_FIT_DIR, f"{model_name}.pkl")
        
        import pickle
        with open(data_path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.team_to_idx = model_data["team_to_idx"]
        self.idx_to_team = {int(idx): team for team, idx in self.team_to_idx.items()}
        self.covariate_stats = model_data["covariate_stats"]
        self.latest_covariates = model_data["latest_covariates"]
        
        self.posterior_means = {
            "alpha": np.array(model_data["posterior_means"]["alpha"]),
            "beta": np.array(model_data["posterior_means"]["beta"]),
            "gamma": model_data["posterior_means"]["gamma"],
            "rho": model_data["posterior_means"]["rho"]
        }
        
        self.posterior_samples = model_data["posterior_samples"]
        print(f"Model loaded successfully from {data_path}")

if __name__ == "__main__":
    # Test execution
    df = pd.read_csv(TRAINING_FEATURES_CSV)
    model = BayesianDixonColes(training_window_months=30)
    data_dict = model.prepare_data(df, "2026-05-01")
    # Quick fit check (small sample size for validation speed)
    model.fit(data_dict, draws=200, tune=200, chains=1)
    model.save_model("test_dixon_coles")
    
    # Check predictions
    prob = model.predict_match_proba("Morocco", "France", neutral=True)
    print(f"Prob Morocco vs France (Neutral): Win={prob.sum(axis=1)[1:].sum():.2f}, Draw={np.diag(prob).sum():.2f}, Loss={prob.sum(axis=0)[1:].sum():.2f}")
