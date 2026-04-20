"""
risk_engine.py  — SafeLabs NeuralGuard Core
============================================
Implements an FT-Transformer (Feature Tokenizer + Transformer) from scratch
in PyTorch for tabular lab-safety risk classification.

NLP Concepts Used:
  - Feature Tokenization  : each numeric/categorical feature → learned embedding
  - Positional Encoding   : sinusoidal over feature positions (like word positions)
  - Multi-Head Attention  : cross-feature attention, weights are exposed for XAI
  - Feed-Forward Sublayer : per-token MLP like standard Transformer block
  - Layer Normalization   : Pre-LN (GPT-style)
  - CLS token             : appended like BERT CLS for classification head

XAI Stack:
  - SHAP  KernelExplainer → model-agnostic, wraps transformer forward()
  - LIME  TabularExplainer → local linear approximation
  - Attention weights      → direct visual introspection
  - Counterfactuals        → gradient-based perturbation toward decision boundary
"""

import os
import warnings
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1.  FEATURE TOKENIZER
#     Converts each scalar feature into a learned d-dim embedding.
#     Analogous to a word embedding layer in NLP.
# ─────────────────────────────────────────────────────────────
class FeatureTokenizer(nn.Module):
    """
    Projects each of the F input features to a d_model-dim vector.
    Supports:
      - Numeric features   → linear projection
      - CLS token          → learnable [CLS] prepended (BERT-style)
    """
    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        # One linear weight+bias per feature (feature-specific projection)
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.bias   = nn.Parameter(torch.zeros(n_features, d_model))
        # Learnable CLS token (classification token, like BERT)
        self.cls_token  = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, F) float tensor
        returns: (B, F+1, d_model)  — CLS token prepended
        """
        # (B, F) → (B, F, 1) * (F, d_model) + (F, d_model) = (B, F, d_model)
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        # Prepend CLS token: (1, 1, d_model) → (B, 1, d_model)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat([cls, tokens], dim=1)   # (B, F+1, d_model)


# ─────────────────────────────────────────────────────────────
# 2.  POSITIONAL ENCODING (Sinusoidal)
# ─────────────────────────────────────────────────────────────
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


# ─────────────────────────────────────────────────────────────
# 3.  TRANSFORMER ENCODER BLOCK  (Pre-LN, GPT-style)
#     Multi-Head Self-Attention + FFN sublayer.
#     Attention weights stored for XAI visualization.
# ─────────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.d_model = d_model

        # Pre-LN layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Attention projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

        # Store for XAI
        self.last_attn_weights: torch.Tensor = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, S, d_model)"""
        B, S, D = x.shape

        # ---- Self-Attention (Pre-LN) ----
        h = self.norm1(x)
        Q = self.q_proj(h).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(h).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(h).view(B, S, self.n_heads, self.d_head).transpose(1, 2)

        scale = self.d_head ** -0.5
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # (B, H, S, S)
        attn_weights = F.softmax(attn_scores, dim=-1)                # (B, H, S, S)

        # Store attention weights (detached, mean over batch)
        self.last_attn_weights = attn_weights.detach().mean(dim=0)   # (H, S, S)

        attn_out = torch.matmul(self.dropout(attn_weights), V)       # (B, H, S, d_head)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        attn_out = self.out_proj(attn_out)
        x = x + self.dropout(attn_out)

        # ---- Feed-Forward (Pre-LN) ----
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────
# 4.  FT-TRANSFORMER  (Full Model)
# ─────────────────────────────────────────────────────────────
class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer for tabular classification.
    """
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tokenizer   = FeatureTokenizer(n_features, d_model)
        self.pos_enc     = SinusoidalPositionalEncoding(d_model, max_len=n_features + 1)
        self.blocks      = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm        = nn.LayerNorm(d_model)
        self.head        = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, F) → logits: (B, n_classes)"""
        tokens = self.tokenizer(x)     # (B, F+1, d_model)
        tokens = self.pos_enc(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        cls_out = tokens[:, 0, :]     # take CLS token representation
        return self.head(cls_out)

    def get_attention_weights(self):
        """Returns list of attention tensors per layer. Shape: (H, S, S)"""
        return [block.last_attn_weights for block in self.blocks]


# ─────────────────────────────────────────────────────────────
# 5.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train_model(model, X_t, y_t, epochs=60, lr=5e-3, batch_size=64):
    device = next(model.parameters()).device
    dataset = TensorDataset(X_t.to(device), y_t.to(device))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────
# 6.  BUILD & CACHE THE ENGINE  (runs once at module import)
# ─────────────────────────────────────────────────────────────
from data_generator import generate_training_data

RISK_LEVELS  = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
N_CLASSES    = 4
DEVICE       = torch.device("cpu")

# --- Generate data ---
X_np, y_np, FEATURE_NAMES = generate_training_data(n_samples=2000)

# --- Normalize ---
SCALER = StandardScaler()
X_scaled = SCALER.fit_transform(X_np).astype(np.float32)
X_train_np = X_scaled

# --- Tensors ---
X_t = torch.tensor(X_scaled)
y_t = torch.tensor(y_np)

# --- Build & train ---
N_FEATURES = X_t.shape[1]
MODEL = FTTransformer(
    n_features=N_FEATURES,
    n_classes=N_CLASSES,
    d_model=64,
    n_heads=4,
    n_layers=3,
    d_ff=128,
    dropout=0.1,
).to(DEVICE)

print("[NeuralGuard] Training FT-Transformer on 2,000 synthetic samples...")
MODEL = train_model(MODEL, X_t, y_t, epochs=60)
print("[NeuralGuard] Training complete. OK")

# ─────────────────────────────────────────────────────────────
# 7.  SHAP  (KernelExplainer wrapping transformer predict_proba)
# ─────────────────────────────────────────────────────────────
def _transformer_predict_proba(x_raw: np.ndarray) -> np.ndarray:
    """SHAP-compatible wrapper: raw numpy → softmax probabilities."""
    x_t = torch.tensor(x_raw.astype(np.float32))
    with torch.no_grad():
        logits = MODEL(x_t)
        probs  = F.softmax(logits, dim=-1).numpy()
    return probs

# Use a background subset for SHAP (50 samples → fast)
SHAP_BACKGROUND = X_train_np[np.random.choice(len(X_train_np), 50, replace=False)]
SHAP_EXPLAINER  = shap.KernelExplainer(_transformer_predict_proba, SHAP_BACKGROUND)

# ─────────────────────────────────────────────────────────────
# 8.  LIME  (TabularExplainer)
# ─────────────────────────────────────────────────────────────
# Raw-space explainer (matches the scaler-then-model pipeline)
def _lime_predict(x_raw: np.ndarray) -> np.ndarray:
    x_scaled = SCALER.transform(x_raw.astype(np.float32))
    x_t      = torch.tensor(x_scaled.astype(np.float32))
    with torch.no_grad():
        logits = MODEL(x_t)
        probs  = F.softmax(logits, dim=-1).numpy()
    return probs

LIME_EXPLAINER = LimeTabularExplainer(
    training_data    = SCALER.inverse_transform(X_train_np),
    feature_names    = FEATURE_NAMES,
    class_names      = RISK_LEVELS,
    mode             = "classification",
    discretize_continuous=True,
    random_state     = 42,
)


# ─────────────────────────────────────────────────────────────
# 9.  PUBLIC API
# ─────────────────────────────────────────────────────────────
def _payload_to_raw(payload) -> np.ndarray:
    """Convert API payload to raw (unscaled) feature vector."""
    time_enc   = 1.0 if str(payload.time_of_day).lower() == "night" else 0.0
    avg_temp   = payload.avg_temperature_last_1h if payload.avg_temperature_last_1h is not None else payload.temperature
    avg_hum    = payload.avg_humidity_last_1h    if payload.avg_humidity_last_1h    is not None else payload.humidity
    temp_delta = payload.temperature - avg_temp
    hum_delta  = payload.humidity    - avg_hum

    return np.array([[
        payload.temperature,
        payload.humidity,
        payload.gas_level,
        float(payload.occupancy),
        time_enc,
        temp_delta,
        hum_delta,
    ]], dtype=np.float32)


def analyze(payload) -> dict:
    """
    Full inference pipeline.
    Returns: risk_level, confidence, class_probs,
             shap_values (per-class), attention_weights, model_metadata.
    """
    raw   = _payload_to_raw(payload)
    scaled = SCALER.transform(raw).astype(np.float32)
    x_t   = torch.tensor(scaled)

    with torch.no_grad():
        logits = MODEL(x_t)
        probs  = F.softmax(logits, dim=-1).numpy()[0]   # shape (4,)
        _      = MODEL(x_t)                              # trigger attn storage

    pred_class = int(np.argmax(probs))

    # SHAP values — KernelExplainer with multi-output returns:
    #   list of length n_classes, each (1, n_features)
    #   OR a single ndarray of shape (1, n_features, n_classes)
    shap_vals_raw = SHAP_EXPLAINER.shap_values(scaled, nsamples=50)
    shap_per_class = {}
    if isinstance(shap_vals_raw, list):
        # list-of-arrays: one per class, each shape (n_samples, n_features)
        for cls_idx, cls_name in enumerate(RISK_LEVELS):
            if cls_idx < len(shap_vals_raw):
                sv = np.array(shap_vals_raw[cls_idx]).ravel()[:len(FEATURE_NAMES)]
            else:
                sv = np.zeros(len(FEATURE_NAMES))
            shap_per_class[cls_name] = dict(zip(FEATURE_NAMES, sv.tolist()))
    else:
        # single ndarray: shape (n_samples, n_features, n_classes) or (n_features, n_classes)
        arr = np.array(shap_vals_raw)
        if arr.ndim == 3:
            arr = arr[0]  # → (n_features, n_classes)
        elif arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]  # → (n_features,) or expand
        for cls_idx, cls_name in enumerate(RISK_LEVELS):
            if arr.ndim == 2 and cls_idx < arr.shape[1]:
                sv = arr[:, cls_idx]
            elif arr.ndim == 1:
                sv = arr
            else:
                sv = np.zeros(len(FEATURE_NAMES))
            shap_per_class[cls_name] = dict(zip(FEATURE_NAMES, sv[:len(FEATURE_NAMES)].tolist()))

    # Attention weights
    attn_layers = MODEL.get_attention_weights()   # list of (H, S, S) tensors
    attn_data = []
    token_labels = ["[CLS]"] + FEATURE_NAMES
    for layer_idx, attn in enumerate(attn_layers):
        if attn is None:
            continue
        mean_attn = attn.mean(dim=0).numpy().tolist()  # average over heads → (S, S)
        attn_data.append({
            "layer":  layer_idx + 1,
            "labels": token_labels,
            "matrix": mean_attn,
        })

    return {
        "risk_level":       RISK_LEVELS[pred_class],
        "predicted_class":  pred_class,
        "confidence":       float(probs[pred_class]),
        "class_probs":      {RISK_LEVELS[i]: float(probs[i]) for i in range(4)},
        "shap_values":      shap_per_class,
        "attention_layers": attn_data,
        "feature_names":    FEATURE_NAMES,
    }


def explain_lime(payload) -> dict:
    """Run LIME to get local linear explanation for the predicted class."""
    raw    = _payload_to_raw(payload).ravel()
    scaled_raw = SCALER.inverse_transform(SCALER.transform(raw.reshape(1,-1))).ravel()  # keep in raw space for LIME

    pred_class = _lime_predict(raw.reshape(1,-1)).argmax()

    exp = LIME_EXPLAINER.explain_instance(
        data_row       = scaled_raw,
        predict_fn     = _lime_predict,
        num_features   = len(FEATURE_NAMES),
        labels         = (pred_class,),
        num_samples    = 500,
    )
    lime_vals = exp.as_list(label=pred_class)
    return {
        "predicted_class": int(pred_class),
        "risk_level":      RISK_LEVELS[int(pred_class)],
        "lime_explanation": [
            {"feature_rule": rule, "weight": float(weight)}
            for rule, weight in lime_vals
        ],
    }


def generate_counterfactuals(payload) -> dict:
    """
    Gradient-based counterfactual: find the smallest perturbation
    from the current input that flips the prediction toward LOW risk.
    Returns top-5 most impactful feature changes.
    """
    raw    = _payload_to_raw(payload)
    scaled = torch.tensor(SCALER.transform(raw).astype(np.float32), requires_grad=False)

    # Target: class 0 (LOW)
    x_cf = scaled.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x_cf], lr=0.05)
    target    = torch.tensor([0])  # LOW

    for _ in range(300):
        optimizer.zero_grad()
        logits    = MODEL(x_cf)
        task_loss = F.cross_entropy(logits, target)
        prox_loss = torch.norm(x_cf - scaled.detach(), p=2)
        loss      = task_loss + 0.3 * prox_loss
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        x_cf_np  = x_cf.numpy()
        x_raw_cf = SCALER.inverse_transform(x_cf_np)[0]
        x_raw_or = raw[0]

        deltas = []
        for i, fname in enumerate(FEATURE_NAMES):
            delta = float(x_raw_cf[i] - x_raw_or[i])
            if abs(delta) > 0.01:
                deltas.append({
                    "feature":         fname,
                    "current_value":   round(float(x_raw_or[i]), 2),
                    "suggested_value": round(float(x_raw_cf[i]), 2),
                    "delta":           round(delta, 2),
                    "direction":       "decrease" if delta < 0 else "increase",
                })

        # Sort by absolute delta
        deltas.sort(key=lambda d: abs(d["delta"]), reverse=True)

        cf_probs = F.softmax(MODEL(x_cf), dim=-1).numpy()[0]
        cf_pred  = int(cf_probs.argmax())

    return {
        "original_class":          payload.__class__.__name__,
        "counterfactual_class":    RISK_LEVELS[cf_pred],
        "counterfactual_confidence": round(float(cf_probs[cf_pred]), 3),
        "suggested_changes":       deltas[:5],
    }
