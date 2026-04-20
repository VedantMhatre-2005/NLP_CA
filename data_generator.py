"""
data_generator.py
-----------------
Generates realistic synthetic training data for SafeLabs NeuralGuard.
Uses calibration.json ranges + domain-aware labeling rules.

Features: [temperature, humidity, gas_level, occupancy, time_of_day_enc,
           avg_temp_delta, avg_humidity_delta]

Labels: 0=LOW, 1=MEDIUM, 2=HIGH, 3=CRITICAL
"""

import numpy as np
import json
import os

CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")


def load_calibration():
    with open(CALIBRATION_PATH, "r") as f:
        return json.load(f)


def assign_label(temp, humidity, gas, occupancy, time_enc, temp_delta):
    """
    Domain-expert labeling rules for lab safety:
    - Gas levels are the primary driver (fire/chemical hazard).
    - Temperature extremes are secondary.
    - Occupancy + night-time raises danger.
    - Humidity extremes (condensation / dryness) contribute.
    """
    score = 0

    # Gas level (primary hazard)
    if gas > 250:
        score += 4
    elif gas > 150:
        score += 3
    elif gas > 80:
        score += 2
    elif gas > 40:
        score += 1

    # Temperature
    if temp > 58:
        score += 3
    elif temp > 48:
        score += 2
    elif temp > 38:
        score += 1

    # Humidity extremes
    if humidity > 85 or humidity < 25:
        score += 1

    # Occupancy at night → more dangerous
    if occupancy == 1 and time_enc == 1:
        score += 1

    # Rapid temperature change
    if abs(temp_delta) > 3.0:
        score += 1

    # Map score to label
    if score >= 7:
        return 3  # CRITICAL
    elif score >= 5:
        return 2  # HIGH
    elif score >= 3:
        return 1  # MEDIUM
    else:
        return 0  # LOW


def generate_training_data(n_samples: int = 2000, random_seed: int = 42):
    """
    Returns:
        X : np.ndarray of shape (n_samples, 7)  — feature matrix
        y : np.ndarray of shape (n_samples,)    — labels (0-3)
        feature_names : list[str]
    """
    rng = np.random.default_rng(random_seed)
    cal = load_calibration()

    temp_min, temp_max = cal["temperature"]["min"], cal["temperature"]["max"]
    hum_min, hum_max = cal["humidity"]["min"], cal["humidity"]["max"]
    gas_min, gas_max = cal["gas_level"]["min"], cal["gas_level"]["max"]

    # Use stratified sampling: 40% low, 25% medium, 20% high, 15% critical
    strata = {
        "low":      int(0.40 * n_samples),
        "medium":   int(0.25 * n_samples),
        "high":     int(0.20 * n_samples),
        "critical": n_samples - int(0.40 * n_samples) - int(0.25 * n_samples) - int(0.20 * n_samples),
    }

    samples = []

    def sample_from_range(lo, hi, n, noise_std=None):
        vals = rng.uniform(lo, hi, n)
        if noise_std:
            vals += rng.normal(0, noise_std, n)
        return np.clip(vals, lo, hi)

    # --- LOW RISK ---
    n = strata["low"]
    temp  = sample_from_range(temp_min, 36.0, n, noise_std=2.0)
    hum   = sample_from_range(hum_min, 75.0, n, noise_std=3.0)
    gas   = sample_from_range(gas_min, 39.0, n, noise_std=3.0)
    occ   = rng.integers(0, 2, n)
    time  = rng.integers(0, 2, n)
    delta = rng.normal(0, 0.8, n)
    hum_delta = rng.normal(0, 1.0, n)
    for i in range(n):
        samples.append([temp[i], hum[i], gas[i], occ[i], time[i], delta[i], hum_delta[i]])

    # --- MEDIUM RISK ---
    n = strata["medium"]
    temp  = sample_from_range(34.0, 48.0, n, noise_std=2.5)
    hum   = sample_from_range(65.0, 85.0, n, noise_std=3.0)
    gas   = sample_from_range(38.0, 85.0, n, noise_std=5.0)
    occ   = rng.integers(0, 2, n)
    time  = rng.integers(0, 2, n)
    delta = rng.normal(0.5, 1.2, n)
    hum_delta = rng.normal(0.5, 1.5, n)
    for i in range(n):
        samples.append([temp[i], hum[i], gas[i], occ[i], time[i], delta[i], hum_delta[i]])

    # --- HIGH RISK ---
    n = strata["high"]
    temp  = sample_from_range(44.0, 58.0, n, noise_std=2.0)
    hum   = sample_from_range(75.0, hum_max, n, noise_std=2.0)
    gas   = sample_from_range(80.0, 180.0, n, noise_std=10.0)
    occ   = rng.integers(0, 2, n)
    time  = rng.integers(0, 2, n)
    delta = rng.normal(1.5, 1.5, n)
    hum_delta = rng.normal(1.0, 2.0, n)
    for i in range(n):
        samples.append([temp[i], hum[i], gas[i], occ[i], time[i], delta[i], hum_delta[i]])

    # --- CRITICAL RISK ---
    n = strata["critical"]
    temp  = sample_from_range(55.0, temp_max, n, noise_std=2.0)
    hum   = sample_from_range(80.0, hum_max, n, noise_std=2.0)
    gas   = sample_from_range(160.0, gas_max, n, noise_std=15.0)
    occ   = rng.choice([0, 1], n, p=[0.3, 0.7])
    time  = rng.choice([0, 1], n, p=[0.4, 0.6])
    delta = rng.normal(3.5, 2.0, n)
    hum_delta = rng.normal(2.0, 2.0, n)
    for i in range(n):
        samples.append([temp[i], hum[i], gas[i], occ[i], time[i], delta[i], hum_delta[i]])

    X = np.array(samples, dtype=np.float32)
    y = np.array([
        assign_label(row[0], row[1], row[2], int(row[3]), int(row[4]), row[5])
        for row in X
    ], dtype=np.int64)

    feature_names = [
        "Temperature", "Humidity", "Gas Level",
        "Occupancy", "Night Time", "Temp Δ (1h)", "Humid Δ (1h)"
    ]

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx], feature_names


if __name__ == "__main__":
    X, y, names = generate_training_data()
    counts = {i: int((y == i).sum()) for i in range(4)}
    print(f"Generated {len(X)} samples")
    print(f"Class distribution: {counts}")
    print(f"Features: {names}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
