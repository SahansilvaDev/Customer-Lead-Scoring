"""
Generate Synthetic Customer Lead Scoring Dataset
=================================================
Creates a realistic dataset of 5,500 customer leads with features
that influence conversion probability. The data includes:
- Numerical features: budget, previous_interaction_count, lead_age_days,
  website_visits, email_open_rate
- Categorical features: industry, country, inquiry_type, lead_source, company_size
- Target: converted (0 or 1)
- Realistic missing values (~5% across select columns)
- Realistic class imbalance (~30% conversion rate)
"""

import numpy as np
import pandas as pd
import os

SEED = 42


def generate_leads(n_samples: int = 5500, seed: int = SEED) -> pd.DataFrame:
    """Generate a synthetic lead-scoring dataset."""
    rng = np.random.default_rng(seed)

    # ---- Categorical features ----
    industries = [
        "Technology", "Healthcare", "Finance", "Education",
        "Retail", "Manufacturing", "Travel", "Real Estate",
    ]
    countries = [
        "USA", "UK", "India", "Germany", "Canada",
        "Australia", "UAE", "Singapore",
    ]
    inquiry_types = [
        "Product Demo", "Pricing", "Partnership",
        "Support", "General Inquiry",
    ]
    lead_sources = ["Website", "Referral", "Social Media", "Event", "Cold Call"]
    company_sizes = ["1-10", "11-50", "51-200", "201-500", "500+"]

    industry = rng.choice(industries, n_samples)
    country = rng.choice(countries, n_samples)
    inquiry_type = rng.choice(inquiry_types, n_samples)
    lead_source = rng.choice(lead_sources, n_samples)
    company_size = rng.choice(company_sizes, n_samples)

    # ---- Numerical features ----
    budget = rng.lognormal(mean=9.5, sigma=1.2, size=n_samples).round(2)
    budget = np.clip(budget, 500, 500_000)

    previous_interaction_count = rng.poisson(lam=3, size=n_samples)
    lead_age_days = rng.integers(1, 365, size=n_samples)
    website_visits = rng.poisson(lam=5, size=n_samples)
    email_open_rate = rng.beta(a=2, b=5, size=n_samples).round(4)

    # ---- Build conversion probability from features ----
    # Higher budget, more interactions, demo/pricing inquiry, referral → more likely
    score = np.zeros(n_samples, dtype=float)

    # Budget influence (log-scaled)
    score += 1.5 * (np.log1p(budget) - np.log1p(budget).mean()) / np.log1p(budget).std()

    # Previous interactions
    score += 1.8 * (previous_interaction_count - previous_interaction_count.mean()) / (previous_interaction_count.std() + 1e-6)

    # Inquiry type
    inquiry_weights = {
        "Product Demo": 1.8, "Pricing": 1.0, "Partnership": 0.1,
        "Support": -1.2, "General Inquiry": -1.5,
    }
    score += np.array([inquiry_weights[i] for i in inquiry_type])

    # Lead source
    source_weights = {
        "Referral": 1.5, "Event": 0.7, "Website": 0.1,
        "Social Media": -0.6, "Cold Call": -1.3,
    }
    score += np.array([source_weights[s] for s in lead_source])

    # Industry influence
    industry_weights = {
        "Technology": 0.8, "Finance": 0.5, "Healthcare": 0.3,
        "Travel": 0.05, "Education": 0.0, "Real Estate": -0.2,
        "Retail": -0.4, "Manufacturing": -0.6,
    }
    score += np.array([industry_weights[i] for i in industry])

    # Website visits
    score += 1.0 * (website_visits - website_visits.mean()) / (website_visits.std() + 1e-6)

    # Email open rate
    score += 1.2 * (email_open_rate - email_open_rate.mean()) / (email_open_rate.std() + 1e-6)

    # Company size
    size_weights = {"500+": 0.9, "201-500": 0.4, "51-200": 0.0, "11-50": -0.3, "1-10": -0.7}
    score += np.array([size_weights[s] for s in company_size])

    # Lead age (older leads less likely to convert)
    score -= 0.9 * (lead_age_days - lead_age_days.mean()) / (lead_age_days.std() + 1e-6)

    # Add noise
    score += rng.normal(0, 0.4, n_samples)

    # Convert to probability via sigmoid, shifted for ~30% conversion
    prob = 1 / (1 + np.exp(-(score - 0.4)))
    converted = rng.binomial(1, prob)

    df = pd.DataFrame({
        "industry": industry,
        "country": country,
        "inquiry_type": inquiry_type,
        "lead_source": lead_source,
        "company_size": company_size,
        "budget": budget,
        "previous_interaction_count": previous_interaction_count,
        "lead_age_days": lead_age_days,
        "website_visits": website_visits,
        "email_open_rate": email_open_rate,
        "converted": converted,
    })

    # ---- Inject realistic missing values (~5%) ----
    cols_with_missing = ["budget", "industry", "email_open_rate", "previous_interaction_count", "company_size"]
    for col in cols_with_missing:
        mask = rng.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(project_root, "data", "raw", "leads.csv")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)

    df = generate_leads()
    df.to_csv(raw_path, index=False)
    print(f"Dataset generated: {raw_path}")
    print(f"Shape: {df.shape}")
    print(f"Conversion rate: {df['converted'].mean():.2%}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
