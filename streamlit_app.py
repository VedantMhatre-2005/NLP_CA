"""
streamlit_app.py  — SafeLabs NeuralGuard  |  Academic Dashboard
================================================================
Professional, publication-quality interface.
Design language: clean white, structured grid, academic typography,
muted colour palette, LaTeX-style labelling, figure captions.
"""

import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeuralGuard — Lab Safety Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND = "http://127.0.0.1:8000"

# ════════════════════════════════════════════════════════════
# ACADEMIC CSS  — clean white, structured, no flashy effects
# ════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,300;0,400;0,600;0,700;1,400&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
:root {
  --white:     #ffffff;
  --off-white: #f8f9fa;
  --gray-50:   #f1f3f5;
  --gray-100:  #e9ecef;
  --gray-200:  #dee2e6;
  --gray-400:  #868e96;
  --gray-600:  #495057;
  --gray-800:  #212529;
  --navy:      #1a3a5c;
  --navy-mid:  #2c5282;
  --blue:      #1d6fa4;
  --blue-lt:   #ebf5fb;
  --red:       #c0392b;
  --red-lt:    #fdf2f0;
  --amber:     #b7791f;
  --amber-lt:  #fffbeb;
  --green:     #276749;
  --green-lt:  #f0fff4;
  --border:    #ced4da;
  --shadow:    0 1px 4px rgba(0,0,0,0.10);
  --shadow-md: 0 2px 10px rgba(0,0,0,0.12);
}

/* Force light background */
.stApp, .main { background: var(--white) !important; }
.block-container { padding: 1.5rem 2.5rem 2rem 2.5rem !important; max-width: 1280px !important; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--off-white) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.2rem 1rem !important; }

/* Global font */
html, body, .stApp, p, div, span, label {
  font-family: 'Inter', -apple-system, sans-serif !important;
  color: var(--gray-800) !important;
}

/* Ensure inputs are light */
.stTextInput input, .stSelectbox [data-baseweb="select"] {
  background-color: white !important;
  color: var(--gray-800) !important;
}

/* Headings */
h1, h2, h3, h4 { font-family: 'Source Serif 4', Georgia, serif !important; }
h1 { font-size: 1.75rem !important; font-weight: 700 !important; color: var(--navy) !important; letter-spacing: -0.3px !important; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; color: var(--navy) !important; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; color: var(--gray-800) !important; }

/* ── Section heading style ── */
.section-label {
  font-family: 'Inter', sans-serif;
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 1.8px;
  text-transform: uppercase;
  color: var(--blue);
  border-bottom: 2px solid var(--blue);
  padding-bottom: 4px;
  margin-bottom: 12px;
  display: block;
}

/* Figure number */
.fig-caption {
  font-family: 'Inter', sans-serif;
  font-size: 0.78rem;
  color: var(--gray-400);
  text-align: center;
  margin-top: 4px;
}

/* ── Cards / Panels ── */
.panel {
  background: var(--white);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1.1rem 1.3rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow);
}
.panel-blue  { border-left: 4px solid var(--blue); }
.panel-red   { border-left: 4px solid var(--red); }
.panel-amber { border-left: 4px solid var(--amber); }
.panel-green { border-left: 4px solid var(--green); }

/* ── Risk classification tag ── */
.risk-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 3px;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.6px;
  text-transform: uppercase;
  border: 1px solid currentColor;
}
.tag-LOW      { color: var(--green); background: var(--green-lt); }
.tag-MEDIUM   { color: var(--amber); background: var(--amber-lt); }
.tag-HIGH     { color: var(--red);   background: var(--red-lt);   }
.tag-CRITICAL { color: #7b1d1d;      background: #fff5f5; border-color: #7b1d1d; }

/* ── Abstract / Alert boxes ── */
.abstract-box {
  background: var(--blue-lt);
  border: 1px solid #bee3f8;
  border-radius: 4px;
  padding: 0.85rem 1.1rem;
  font-size: 0.88rem;
  line-height: 1.7;
  color: var(--navy);
  margin-bottom: 1rem;
}
.finding-box {
  background: var(--gray-50);
  border: 1px solid var(--gray-200);
  border-radius: 4px;
  padding: 0.6rem 0.9rem;
  font-size: 0.84rem;
  color: var(--gray-600);
  line-height: 1.65;
  margin-bottom: 0.5rem;
}

/* ── Metrics row ── */
.metric-row { display: flex; gap: 0.8rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-cell {
  flex: 1;
  min-width: 110px;
  background: var(--white);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.75rem 1rem;
  text-align: center;
  box-shadow: var(--shadow);
}
.metric-cell .val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.65rem;
  font-weight: 600;
  color: var(--navy);
  line-height: 1.1;
}
.metric-cell .lbl {
  font-size: 0.72rem;
  color: var(--gray-400);
  font-weight: 500;
  letter-spacing: 0.4px;
  margin-top: 3px;
}

/* ── Sidebar inputs ── */
.stSlider label, .stRadio label, .stSelectbox label, .stTextInput label {
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--gray-600) !important;
}

/* ── Button ── */
.stButton > button {
  background-color: var(--navy) !important;
  color: white !important;
  border: none !important;
  border-radius: 4px !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  padding: 0.55rem 1.5rem !important;
  width: 100% !important;
  letter-spacing: 0.3px !important;
  transition: background-color 0.15s !important;
  box-shadow: var(--shadow) !important;
}
.stButton > button p {
  color: white !important;
}
.stButton > button:hover {
  background-color: var(--navy-mid) !important;
  color: white !important;
}

/* Dividers */
hr { border: none; border-top: 1px solid var(--gray-200) !important; margin: 1.2rem 0 !important; }

/* Dataframe table */
[data-testid="stDataFrame"] table {
  font-size: 0.82rem !important;
  border-collapse: collapse !important;
}
[data-testid="stDataFrame"] th {
  background: var(--gray-50) !important;
  color: var(--navy) !important;
  font-weight: 600 !important;
  font-size: 0.76rem !important;
  letter-spacing: 0.4px !important;
  text-transform: uppercase !important;
  border-bottom: 2px solid var(--border) !important;
  padding: 6px 10px !important;
}
[data-testid="stDataFrame"] td {
  padding: 5px 10px !important;
  border-bottom: 1px solid var(--gray-100) !important;
  color: var(--gray-800) !important;
}

/* Tab styling */
[data-baseweb="tab-list"] { border-bottom: 2px solid var(--border) !important; background: transparent !important; }
[data-baseweb="tab"] { font-size: 0.82rem !important; font-weight: 500 !important; color: var(--gray-600) !important; padding: 0.45rem 1rem !important; }
[aria-selected="true"] { color: var(--navy) !important; border-bottom-color: var(--navy) !important; font-weight: 600 !important; }

/* Spinner */
.stSpinner > div { border-top-color: var(--navy) !important; }

/* Hide branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# COLOUR PALETTE
# ════════════════════════════════════════════════════════════
RISK_COLORS = {
    "LOW":      {"bar": "#276749", "bg": "#f0fff4", "border": "#9ae6b4"},
    "MEDIUM":   {"bar": "#b7791f", "bg": "#fffbeb", "border": "#f6e05e"},
    "HIGH":     {"bar": "#c05621", "bg": "#fff8f1", "border": "#fbd38d"},
    "CRITICAL": {"bar": "#c0392b", "bg": "#fff5f5", "border": "#feb2b2"},
}

ACADEMIC_PALETTE = ["#1d6fa4", "#276749", "#b7791f", "#c0392b", "#553c9a", "#2c7a7b"]

def pt(template="plotly_white", **kwargs):
    """Common Plotly academic layout defaults."""
    defaults = dict(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=11, color="#212529"),
        margin=dict(l=10, r=10, t=42, b=10),
        showlegend=False,
        template=template,
    )
    defaults.update(kwargs)
    return defaults


# ════════════════════════════════════════════════════════════
# CHARTS
# ════════════════════════════════════════════════════════════

def make_gauge(risk_score: int, risk_level: str, conf: float) -> go.Figure:
    rc = RISK_COLORS[risk_level]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        number={"suffix": "%", "font": {"size": 44, "family": "JetBrains Mono", "color": rc["bar"]}},
        title={
            "text": f"<b>Risk Index</b><br><sup style='font-size:11px;color:#868e96;'>Confidence: {conf*100:.1f}%</sup>",
            "font": {"size": 13, "color": "#1a3a5c", "family": "Inter"},
        },
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ced4da",
                     "nticks": 6, "tickfont": {"size": 10, "color": "#868e96"}},
            "bar":  {"color": rc["bar"], "thickness": 0.22},
            "bgcolor": "#f8f9fa",
            "borderwidth": 1,
            "bordercolor": "#ced4da",
            "steps": [
                {"range": [0,  25],  "color": "#f0fff4"},
                {"range": [25, 50],  "color": "#fffbeb"},
                {"range": [50, 75],  "color": "#fff8f1"},
                {"range": [75, 100], "color": "#fff5f5"},
            ],
            "threshold": {"line": {"color": rc["bar"], "width": 3},
                          "thickness": 0.75, "value": risk_score},
        },
    ))
    fig.update_layout(**pt(height=270, margin=dict(l=20, r=20, t=50, b=15)))
    return fig


def make_donut(class_probs: dict) -> go.Figure:
    labels = list(class_probs.keys())
    values = [v * 100 for v in class_probs.values()]
    colors = [RISK_COLORS[l]["bar"] for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.58,
        marker=dict(colors=colors, line=dict(color="white", width=2)),
        textinfo="percent",
        textfont=dict(size=11, family="JetBrains Mono"),
        hovertemplate="<b>%{label}</b><br>P = %{value:.2f}%<extra></extra>",
        pull=[0.03 if l == max(class_probs, key=class_probs.get) else 0 for l in labels],
    ))
    fig.update_layout(
        **pt(height=260, showlegend=True,
             legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05,
                         font=dict(size=10))),
        annotations=[dict(text="Class<br>Softmax", x=0.5, y=0.50,
                          font=dict(size=10, color="#868e96", family="Inter"),
                          showarrow=False)],
    )
    return fig


def make_shap_bar(shap_vals: dict, pred_class: str) -> go.Figure:
    items  = sorted(shap_vals.items(), key=lambda kv: kv[1])
    feats  = [i[0] for i in items]
    vals   = [i[1] for i in items]
    colors = [RISK_COLORS["LOW"]["bar"] if v < 0 else RISK_COLORS["CRITICAL"]["bar"]
              for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h",
        marker=dict(color=colors, opacity=0.80,
                    line=dict(color="white", width=0.8)),
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=10, color="#495057"),
        hovertemplate="<b>%{y}</b><br>φ = %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#868e96", line_width=1.2, line_dash="solid")
    fig.update_layout(
        **pt(height=290,
             title=dict(text=f"SHAP Attribution  (class: <i>{pred_class}</i>)",
                        font=dict(size=12, color="#1a3a5c"), x=0),
             xaxis=dict(title=dict(text="φᵢ  (Shapley value)", font=dict(size=10)),
                        showgrid=True, gridcolor="#e9ecef", zeroline=False,
                        tickfont=dict(size=9, family="JetBrains Mono")),
             yaxis=dict(showgrid=False, tickfont=dict(size=10)),
        ),
    )
    return fig


def make_attention_heatmap(layer_data: dict, layer_idx: int) -> go.Figure:
    matrix = np.array(layer_data["matrix"])
    labels = layer_data["labels"]
    colorscale = [
        [0.00, "#f8f9fa"],
        [0.30, "#d0e8f5"],
        [0.65, "#1d6fa4"],
        [1.00, "#1a3a5c"],
    ]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=labels, y=labels,
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(thickness=10, tickfont=dict(size=9, color="#868e96"),
                      len=0.8, y=0.5),
        hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>α = %{z:.4f}<extra></extra>",
        zmin=0, zmax=float(matrix.max()),
    ))
    fig.update_layout(
        **pt(height=310,
             title=dict(
                 text=f"Attention Matrix — Layer {layer_idx}  (mean over heads)",
                 font=dict(size=12, color="#1a3a5c"), x=0),
             xaxis=dict(tickangle=-40, tickfont=dict(size=9), showgrid=False),
             yaxis=dict(tickfont=dict(size=9), showgrid=False, autorange="reversed"),
        ),
    )
    return fig


def make_lime_bar(lime_data: list, pred_class: str) -> go.Figure:
    rules   = [d["feature_rule"] for d in lime_data]
    weights = [d["weight"] for d in lime_data]
    colors  = [RISK_COLORS["LOW"]["bar"] if w < 0 else RISK_COLORS["CRITICAL"]["bar"]
               for w in weights]
    rules_short = [r[:42] + "…" if len(r) > 44 else r for r in rules]

    fig = go.Figure(go.Bar(
        x=weights, y=rules_short, orientation="h",
        marker=dict(color=colors, opacity=0.78,
                    line=dict(color="white", width=0.8)),
        text=[f"{w:+.4f}" for w in weights],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=10, color="#495057"),
        hovertemplate="<b>%{y}</b><br>w = %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#868e96", line_width=1.2)
    fig.update_layout(
        **pt(height=295,
             title=dict(text=f"LIME Local Approximation  (class: <i>{pred_class}</i>)",
                        font=dict(size=12, color="#1a3a5c"), x=0),
             xaxis=dict(title=dict(text="Local weight  (wᵢ)", font=dict(size=10)),
                        showgrid=True, gridcolor="#e9ecef", zeroline=False,
                        tickfont=dict(size=9, family="JetBrains Mono")),
             yaxis=dict(showgrid=False, autorange="reversed",
                        tickfont=dict(size=9)),
        ),
    )
    return fig


def make_cf_chart(cf_data: dict) -> go.Figure:
    changes = cf_data.get("suggested_changes", [])
    if not changes:
        return None
    feats    = [c["feature"] for c in changes]
    currents = [c["current_value"] for c in changes]
    targets  = [c["suggested_value"] for c in changes]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Observed", x=feats, y=currents,
        marker=dict(color="#1d6fa4", opacity=0.75,
                    line=dict(color="white", width=1.2)),
        hovertemplate="<b>%{x}</b><br>Observed: %{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Counterfactual", x=feats, y=targets,
        marker=dict(color="#868e96", opacity=0.65,
                    line=dict(color="white", width=1.2)),
        hovertemplate="<b>%{x}</b><br>Counterfactual: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        **pt(height=270, showlegend=True, barmode="group",
             title=dict(text="Counterfactual Analysis  (Observed vs. Target)",
                        font=dict(size=12, color="#1a3a5c"), x=0),
             legend=dict(orientation="h", x=0, y=-0.18,
                         font=dict(size=10)),
             xaxis=dict(tickangle=-25, tickfont=dict(size=10), showgrid=False),
             yaxis=dict(showgrid=True, gridcolor="#e9ecef",
                        tickfont=dict(size=9, family="JetBrains Mono")),
        ),
    )
    return fig


# ════════════════════════════════════════════════════════════
# SIDEBAR — INPUT PANEL
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:0.6rem 0 1rem 0; border-bottom:1px solid #ced4da; margin-bottom:1rem;">
      <div style="font-family:'Source Serif 4',serif; font-size:1.05rem; font-weight:700;
                  color:#1a3a5c; margin-bottom:2px;">NeuralGuard</div>
      <div style="font-size:0.72rem; color:#868e96; letter-spacing:0.3px;">
        FT-Transformer · SHAP · LIME · Attention
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<span class="section-label">Sensor Readings</span>', unsafe_allow_html=True)
    temperature   = st.slider("Temperature (°C)",      10.0, 70.0, 45.0, 0.5)
    avg_temp_1h   = st.slider("Avg. Temperature — 1 h", 10.0, 70.0, 42.0, 0.5)
    humidity      = st.slider("Relative Humidity (%)", 10.0, 100.0, 75.0, 0.5)
    avg_hum_1h    = st.slider("Avg. Humidity — 1 h",   10.0, 100.0, 70.0, 0.5)
    gas_level     = st.slider("Gas Concentration (ppm)", 0.0, 400.0, 30.0, 1.0)

    st.markdown('<span class="section-label" style="margin-top:0.8rem; display:block;">Environment</span>', unsafe_allow_html=True)
    occupancy   = st.radio("Occupancy", [0, 1], horizontal=True,
                           format_func=lambda x: "Unoccupied" if x == 0 else "Occupied")
    time_of_day = st.selectbox("Period", ["day", "night"])
    timestamp   = st.text_input("Timestamp (ISO 8601)", "2024-12-27T10:00:00")

    st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
    run_btn = st.button("Run Analysis")


# ════════════════════════════════════════════════════════════
# PAGE HEADER
# ════════════════════════════════════════════════════════════
st.markdown("""
<div style="border-bottom:2px solid #1a3a5c; padding-bottom:0.6rem; margin-bottom:1.2rem;">
  <h1 style="margin:0; font-size:1.6rem;">
    SafeLabs NeuralGuard
    <span style="font-size:0.8rem; font-weight:400; font-family:Inter,sans-serif;
                 color:#868e96; margin-left:12px;">
      Lab Environment Risk Assessment System
    </span>
  </h1>
  <p style="margin:4px 0 0 0; font-size:0.82rem; color:#868e96;">
    Feature Tokenizer + Transformer (PyTorch) &nbsp;·&nbsp;
    SHAP &amp; LIME Explainability &nbsp;·&nbsp;
    Gradient-Based Counterfactual Inference &nbsp;·&nbsp;
    Zero External API Calls
  </p>
</div>
""", unsafe_allow_html=True)

# ── Idle state ───────────────────────────────────────────────
if not run_btn:
    st.markdown("""
    <div class="abstract-box">
      <strong>System Overview.</strong>&nbsp;
      This dashboard presents the output of a <em>Feature Tokenizer + Transformer</em> (FT-Transformer)
      model trained on 2,000 synthetically generated sensor observations. The model performs
      four-class risk classification (LOW / MEDIUM / HIGH / CRITICAL) and is explained via three
      complementary XAI methods: <strong>SHAP</strong> (global feature attribution), <strong>LIME</strong>
      (local linear approximation), and <strong>Multi-Head Attention</strong> introspection. Counterfactual
      recommendations are produced via gradient-based perturbation. Configure sensor inputs in the
      left panel and press <em>Run Analysis</em> to generate results.
    </div>
    """, unsafe_allow_html=True)

    # Architecture table
    st.markdown('<span class="section-label">Model Specification</span>', unsafe_allow_html=True)
    arch_df = pd.DataFrame({
        "Parameter":        ["Architecture", "Embedding Dim (d_model)", "Attention Heads", "Encoder Layers",
                             "FFN Hidden Dim", "Activation", "Optimizer", "LR Schedule",
                             "Training Samples", "Input Features", "Output Classes"],
        "Value":            ["FT-Transformer (PyTorch)", "64", "4", "3",
                             "128", "GELU", "AdamW (wd=1e-4)", "Cosine Annealing",
                             "2,000", "7", "4  (LOW · MEDIUM · HIGH · CRITICAL)"],
    })
    st.dataframe(arch_df, hide_index=True, use_container_width=True)

    st.markdown('<span class="section-label" style="margin-top:1rem; display:block;">XAI Stack</span>',
                unsafe_allow_html=True)
    xai_df = pd.DataFrame({
        "Method":       ["SHAP (KernelExplainer)", "LIME (TabularExplainer)",
                         "Attention Weights", "Gradient Counterfactuals"],
        "Category":     ["Global / Local attribution", "Local linear approximation",
                         "Model introspection", "Contrastive explanation"],
        "Output":       ["Shapley values φᵢ per feature per class",
                         "Local weights wᵢ around query point",
                         "Per-layer cross-feature attention matrix αᵢⱼ",
                         "Minimum-perturbation input to change prediction"],
        "Reference":    ["Lundberg & Lee (2017)", "Ribeiro et al. (2016)",
                         "Vaswani et al. (2017)", "Wachter et al. (2017)"],
    })
    st.dataframe(xai_df, hide_index=True, use_container_width=True)
    st.stop()


# ════════════════════════════════════════════════════════════
# ANALYSIS — FIRE REQUESTS
# ════════════════════════════════════════════════════════════
payload = {
    "timestamp":               timestamp,
    "temperature":             temperature,
    "avg_temperature_last_1h": avg_temp_1h,
    "humidity":                humidity,
    "avg_humidity_last_1h":    avg_hum_1h,
    "gas_level":               gas_level,
    "occupancy":               occupancy,
    "time_of_day":             time_of_day,
}

with st.spinner("Running inference — please wait (SHAP sampling may take 20–60 s)…"):
    try:
        r_main = requests.post(f"{BACKEND}/analyze",        json=payload, timeout=120)
        r_lime = requests.post(f"{BACKEND}/lime",           json=payload, timeout=120)
        r_cf   = requests.post(f"{BACKEND}/counterfactual", json=payload, timeout=120)
    except requests.exceptions.ConnectionError:
        st.error("Connection refused. Ensure the backend is running: `python main.py`")
        st.stop()

if r_main.status_code != 200:
    st.error(f"Backend returned HTTP {r_main.status_code}.\n\n```\n{r_main.text[:1500]}\n```")
    st.stop()

result      = r_main.json()
lime_result = r_lime.json() if r_lime.status_code == 200 else None
cf_result   = r_cf.json()  if r_cf.status_code  == 200 else None

rl = result["risk_level"]
rc = RISK_COLORS[rl]


# ════════════════════════════════════════════════════════════
# SECTION 1 — CLASSIFICATION RESULT
# ════════════════════════════════════════════════════════════
st.markdown('<span class="section-label">§1 &nbsp; Classification Result</span>',
            unsafe_allow_html=True)

st.markdown(f"""
<div class="panel panel-{'red' if rl in ('CRITICAL','HIGH') else ('amber' if rl=='MEDIUM' else 'green')}">
  <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
    <div>
      <div style="font-size:0.7rem; color:#868e96; letter-spacing:1px;
                  text-transform:uppercase; margin-bottom:4px;">Predicted Risk Class</div>
      <span class="risk-tag tag-{rl}">{rl}</span>
    </div>
    <div style="border-left:1px solid #ced4da; padding-left:14px;">
      <div style="font-size:0.7rem; color:#868e96; letter-spacing:1px;
                  text-transform:uppercase; margin-bottom:3px;">Posterior Confidence</div>
      <div style="font-family:'JetBrains Mono'; font-size:1.4rem; font-weight:600;
                  color:{rc['bar']};">{result['confidence']*100:.2f} %</div>
    </div>
    <div style="border-left:1px solid #ced4da; padding-left:14px;">
      <div style="font-size:0.7rem; color:#868e96; letter-spacing:1px;
                  text-transform:uppercase; margin-bottom:3px;">Risk Index</div>
      <div style="font-family:'JetBrains Mono'; font-size:1.4rem; font-weight:600;
                  color:{rc['bar']};">{result['risk_score']} / 100</div>
    </div>
    <div style="border-left:1px solid #ced4da; padding-left:14px; flex:1; min-width:200px;">
      <div style="font-size:0.7rem; color:#868e96; letter-spacing:1px;
                  text-transform:uppercase; margin-bottom:4px;">Model Rationale</div>
      <div style="font-size:0.83rem; color:#495057; line-height:1.55;">
        {result.get('explanation','')}
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 2 — QUANTITATIVE OVERVIEW
# ════════════════════════════════════════════════════════════
st.markdown('<span class="section-label">§2 &nbsp; Quantitative Overview</span>',
            unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.plotly_chart(make_gauge(result["risk_score"], rl, result["confidence"]),
                    use_container_width=True)
    st.markdown('<p class="fig-caption">Figure 1. Risk Index gauge. Threshold bands '
                'correspond to LOW (0–25), MEDIUM (25–50), HIGH (50–75), and '
                'CRITICAL (75–100) regions.</p>', unsafe_allow_html=True)

with col2:
    st.plotly_chart(make_donut(result["class_probabilities"]),
                    use_container_width=True)
    st.markdown('<p class="fig-caption">Figure 2. Posterior class probability distribution '
                'p(y | x) produced by the softmax output layer.</p>', unsafe_allow_html=True)

    # Probability table
    prob_df = pd.DataFrame([
        {"Class": k, "Probability": f"{v:.4f}", "Probability (%)": f"{v*100:.2f}"}
        for k, v in result["class_probabilities"].items()
    ])
    st.dataframe(prob_df, hide_index=True, use_container_width=True)
    st.markdown('<p class="fig-caption">Table 1. Predicted posterior probabilities per class.</p>',
                unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# SECTION 3 — SHAP & LIME EXPLANATIONS
# ════════════════════════════════════════════════════════════
st.markdown('<span class="section-label">§3 &nbsp; Explainability Analysis</span>',
            unsafe_allow_html=True)

col3, col4 = st.columns([1, 1], gap="medium")

with col3:
    shap_vals = result.get("shap_values", {})
    if shap_vals:
        st.plotly_chart(make_shap_bar(shap_vals, rl), use_container_width=True)
        st.markdown(
            '<p class="fig-caption">Figure 3. SHAP Shapley values φᵢ for the predicted class. '
            'Red bars indicate features that increase risk; green bars indicate features that '
            'decrease estimated risk.</p>', unsafe_allow_html=True)

        contrib_rows = []
        for feat, val in sorted(shap_vals.items(), key=lambda kv: abs(kv[1]), reverse=True):
            contrib_rows.append({
                "Feature":      feat,
                "φᵢ (SHAP)":   f"{val:+.4f}",
                "Direction":   "↑ Increases risk" if val > 0 else "↓ Decreases risk",
                "Magnitude":   "High" if abs(val) > 0.15 else ("Medium" if abs(val) > 0.07 else "Low"),
            })
        st.dataframe(pd.DataFrame(contrib_rows), hide_index=True, use_container_width=True)
        st.markdown('<p class="fig-caption">Table 2. SHAP attribution ranked by absolute magnitude.</p>',
                    unsafe_allow_html=True)

with col4:
    if lime_result and lime_result.get("lime_explanation"):
        st.plotly_chart(make_lime_bar(lime_result["lime_explanation"], lime_result["risk_level"]),
                        use_container_width=True)
        st.markdown(
            '<p class="fig-caption">Figure 4. LIME local linear approximation weights wᵢ. '
            'Positive weights support the predicted class; negative weights oppose it. '
            'LIME samples a neighbourhood around the query point using n=500 perturbations.</p>',
            unsafe_allow_html=True)

        lime_df = pd.DataFrame([
            {"Feature Condition": d["feature_rule"],
             "wᵢ (LIME)":       f"{d['weight']:+.4f}",
             "Effect":          "Supports class" if d["weight"] > 0 else "Opposes class"}
            for d in lime_result["lime_explanation"]
        ])
        st.dataframe(lime_df, hide_index=True, use_container_width=True)
        st.markdown('<p class="fig-caption">Table 3. LIME feature conditions and local weights.</p>',
                    unsafe_allow_html=True)
    else:
        st.info("LIME explanation not available.")


# ════════════════════════════════════════════════════════════
# SECTION 4 — ATTENTION ANALYSIS
# ════════════════════════════════════════════════════════════
st.markdown('<span class="section-label">§4 &nbsp; Multi-Head Attention Introspection</span>',
            unsafe_allow_html=True)

st.markdown("""
<div class="finding-box">
  <strong>Interpretation.</strong>&nbsp;
  Each cell α<sub><i>ij</i></sub> represents the mean attention weight (averaged across all 4 heads)
  that token <em>i</em> assigns to token <em>j</em>. The <code>[CLS]</code> token aggregates information
  from all feature tokens before passing to the classification head. Darker cells indicate stronger
  attention relationships and may highlight inter-feature dependencies leveraged by the model.
</div>
""", unsafe_allow_html=True)

attn_layers = result.get("attention_layers", [])
if attn_layers:
    tabs = st.tabs([f"Layer {d['layer']}" for d in attn_layers])
    for tab, layer_data in zip(tabs, attn_layers):
        with tab:
            st.plotly_chart(
                make_attention_heatmap(layer_data, layer_data["layer"]),
                use_container_width=True,
            )
            st.markdown(
                f'<p class="fig-caption">Figure 5.{layer_data["layer"]}. Attention matrix for '
                f'encoder layer {layer_data["layer"]}. Rows = query tokens, Columns = key tokens. '
                f'Values are mean attention weights across 4 heads.</p>',
                unsafe_allow_html=True,
            )
else:
    st.info("Attention weights not available.")


# ════════════════════════════════════════════════════════════
# SECTION 5 — COUNTERFACTUAL ANALYSIS
# ════════════════════════════════════════════════════════════
st.markdown('<span class="section-label">§5 &nbsp; Counterfactual Recommendation</span>',
            unsafe_allow_html=True)

st.markdown("""
<div class="finding-box">
  <strong>Method.</strong>&nbsp;
  Counterfactual inputs were generated via gradient descent on the scaled feature space,
  minimising a combined objective of cross-entropy loss (targeting class LOW) and L2 proximity
  to the observed input (λ = 0.3, T = 300 steps, η = 0.05, Adam optimizer).
  Shown below are the top-5 features requiring the largest adjustment to shift the prediction.
</div>
""", unsafe_allow_html=True)

if cf_result:
    changes = cf_result.get("suggested_changes", [])
    cf_target = cf_result.get("counterfactual_class", "—")
    cf_conf   = cf_result.get("counterfactual_confidence", 0)

    info_col, chart_col = st.columns([0.4, 0.6], gap="medium")

    with info_col:
        st.markdown(f"""
        <div class="panel panel-blue">
          <div style="font-size:0.7rem; color:#868e96; letter-spacing:1px;
                      text-transform:uppercase; margin-bottom:6px;">Counterfactual Class</div>
          <span class="risk-tag tag-{cf_target}">{cf_target}</span>
          <div style="margin-top:10px; font-size:0.7rem; color:#868e96; letter-spacing:1px;
                      text-transform:uppercase;">Achievable Confidence</div>
          <div style="font-family:'JetBrains Mono'; font-size:1.3rem; font-weight:600;
                      color:#1d6fa4;">{cf_conf*100:.1f} %</div>
        </div>
        """, unsafe_allow_html=True)

        if changes:
            cf_df = pd.DataFrame([{
                "Feature":   c["feature"],
                "Observed":  c["current_value"],
                "Target":    c["suggested_value"],
                "Δ":         f"{c['delta']:+.2f}",
                "Direction": "Decrease" if c["direction"] == "decrease" else "Increase",
            } for c in changes])
            st.dataframe(cf_df, hide_index=True, use_container_width=True)
            st.markdown('<p class="fig-caption">Table 4. Recommended feature adjustments to '
                        'achieve LOW risk classification.</p>', unsafe_allow_html=True)
        else:
            st.success("No significant changes required; current state is near-optimal.")

    with chart_col:
        cf_fig = make_cf_chart(cf_result)
        if cf_fig:
            st.plotly_chart(cf_fig, use_container_width=True)
            st.markdown(
                '<p class="fig-caption">Figure 6. Observed vs. counterfactual feature values. '
                'The counterfactual represents the minimum-perturbation input sufficient '
                'to reclassify the observation as LOW risk.</p>',
                unsafe_allow_html=True,
            )
else:
    st.info("Counterfactual analysis not available.")


# ════════════════════════════════════════════════════════════
# SECTION 6 — KEY FINDINGS SUMMARY
# ════════════════════════════════════════════════════════════
xai = result.get("xai_explanation", {})
key_contributors = xai.get("key_contributors", [])

st.markdown('<span class="section-label">§6 &nbsp; Summary of Findings</span>',
            unsafe_allow_html=True)

if key_contributors:
    top3 = sorted(key_contributors, key=lambda x: abs(x["shap"]), reverse=True)[:3]
    top3_text = "; ".join([
        f"{c['feature']} (φ = {c['shap']:+.3f})"
        for c in top3
    ])
    rec = xai.get("recommended_action_justification", "")

    st.markdown(f"""
    <div class="abstract-box">
      <strong>Classification:</strong> The FT-Transformer assigned the observation to risk category
      <strong>{rl}</strong> with posterior confidence {result['confidence']*100:.1f}%.
      The three most influential features (by SHAP magnitude) were: {top3_text}.
      {rec}
    </div>
    """, unsafe_allow_html=True)

    # Structured findings
    for c in sorted(key_contributors, key=lambda x: abs(x["shap"]), reverse=True):
        arrow = "↑" if c["sign"] == "positive" else "↓"
        st.markdown(f"""
        <div class="finding-box">
          <strong>{c['feature']}</strong> &nbsp;
          <span style="color:{'#c0392b' if c['sign']=='positive' else '#276749'};">{arrow}</span> &nbsp;
          SHAP φ = <code>{c['shap']:+.4f}</code> &nbsp;·&nbsp; Impact level: {c['impact']}
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# FOOTER / CITATION
# ════════════════════════════════════════════════════════════
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:flex-start;
            font-size:0.76rem; color:#868e96; flex-wrap:wrap; gap:0.5rem;">
  <div>
    <strong style="color:#1a3a5c;">SafeLabs NeuralGuard v2.0</strong> &nbsp;·&nbsp;
    Feature Tokenizer + Transformer (PyTorch) &nbsp;·&nbsp;
    SHAP · LIME · Attention · Counterfactuals &nbsp;·&nbsp;
    Fully local inference — no external API calls
  </div>
  <div style="text-align:right;">
    <em>References:</em>
    Gorishniy et al. (2021); Lundberg &amp; Lee (2017); Ribeiro et al. (2016); Vaswani et al. (2017)
  </div>
</div>
""", unsafe_allow_html=True)
