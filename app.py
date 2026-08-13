import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PokéType Oracle",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Pokemon type colour map ─────────────────────────────────────────────────────
TYPE_COLORS = {
    "fire":     ("#FF6B35", "#FF9A5C"),
    "water":    ("#0099FF", "#66CCFF"),
    "grass":    ("#38A832", "#7BD974"),
    "electric": ("#FFD700", "#FFE84D"),
    "psychic":  ("#FF69B4", "#FF9ED3"),
    "ice":      ("#96E0F5", "#C3EFFA"),
    "dragon":   ("#6C35DE", "#9B6FEF"),
    "dark":     ("#2E2040", "#6B547A"),
    "fairy":    ("#FF9CCC", "#FFCCE5"),
    "normal":   ("#A8A878", "#D0D0A8"),
    "fighting": ("#C03028", "#E05848"),
    "flying":   ("#A890F0", "#CBBCF8"),
    "poison":   ("#A040A0", "#D06ED0"),
    "ground":   ("#E0C068", "#F0D898"),
    "rock":     ("#B8A038", "#D0B858"),
    "bug":      ("#A8B820", "#C6D830"),
    "ghost":    ("#705898", "#9878C0"),
    "steel":    ("#B8B8D0", "#D8D8E8"),
}

def get_type_colors(pokemon_type: str):
    key = pokemon_type.lower()
    return TYPE_COLORS.get(key, ("#E63946", "#FF6B7A"))

# ── Inject CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bangers&family=Nunito:wght@400;600;700;800&display=swap');

/* ── Root & Background ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0D0D1A !important;
}

[data-testid="stAppViewContainer"] > .main {
    background: radial-gradient(ellipse at 20% 0%, #1a0a3a 0%, #0D0D1A 55%),
                radial-gradient(ellipse at 80% 100%, #0a1f3a 0%, transparent 60%);
    min-height: 100vh;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Global font ── */
* { font-family: 'Nunito', sans-serif !important; }

/* ── Hero banner ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1rem;
    position: relative;
}
.hero-eyebrow {
    font-size: 0.75rem;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: #FFD700;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-family: 'Bangers', cursive !important;
    font-size: clamp(3rem, 10vw, 5.5rem);
    letter-spacing: 0.06em;
    line-height: 1;
    background: linear-gradient(135deg, #FFD700 0%, #FF6B35 50%, #FF2D7A 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-shadow: none;
    margin: 0;
}
.hero-sub {
    color: #8A90B8;
    font-size: 1rem;
    margin-top: 0.75rem;
    font-weight: 600;
}
.pokeball-deco {
    font-size: 5rem;
    line-height: 1;
    margin-bottom: 0.5rem;
    animation: floatBall 3s ease-in-out infinite;
    display: block;
}
@keyframes floatBall {
    0%, 100% { transform: translateY(0px) rotate(0deg); }
    50%       { transform: translateY(-12px) rotate(8deg); }
}

/* ── Divider ── */
.fancy-divider {
    width: 80px;
    height: 3px;
    background: linear-gradient(90deg, #FFD700, #FF6B35);
    border-radius: 99px;
    margin: 1.5rem auto;
}

/* ── Stat cards ── */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 1rem;
    margin: 1.5rem 0;
}
.stat-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    transition: border-color 0.2s, transform 0.2s;
}
.stat-card:hover {
    border-color: rgba(255, 215, 0, 0.35);
    transform: translateY(-2px);
}
.stat-label {
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #8A90B8;
    margin-bottom: 0.35rem;
}
.stat-icon { font-size: 1.4rem; display: block; margin-bottom: 0.2rem; }

/* ── Streamlit number_input tweaks ── */
[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.06) !important;
    border: 1.5px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    padding: 0.5rem 0.75rem !important;
    transition: border-color 0.2s !important;
}
[data-testid="stNumberInput"] input:focus {
    border-color: #FFD700 !important;
    box-shadow: 0 0 0 3px rgba(255,215,0,0.15) !important;
    outline: none !important;
}
[data-testid="stNumberInput"] label {
    color: #C0C6E8 !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}

/* ── Predict button ── */
[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #FFD700 0%, #FF6B35 100%) !important;
    color: #0D0D1A !important;
    font-family: 'Bangers', cursive !important;
    font-size: 1.4rem !important;
    letter-spacing: 0.1em !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.75rem 2rem !important;
    cursor: pointer !important;
    box-shadow: 0 8px 30px rgba(255, 107, 53, 0.35) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    margin-top: 0.5rem !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-3px) scale(1.01) !important;
    box-shadow: 0 14px 40px rgba(255, 107, 53, 0.5) !important;
}
[data-testid="stButton"] > button:active {
    transform: translateY(0px) scale(0.99) !important;
}

/* ── Result banner ── */
.result-card {
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    margin-top: 1.5rem;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    inset: 0;
    background: inherit;
    filter: blur(40px);
    opacity: 0.4;
    z-index: -1;
    transform: scale(1.2);
}
.result-eyebrow {
    font-size: 0.7rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
    opacity: 0.75;
}
.result-type {
    font-family: 'Bangers', cursive !important;
    font-size: clamp(2.8rem, 9vw, 5rem);
    letter-spacing: 0.08em;
    line-height: 1;
}
.result-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border-radius: 99px;
    padding: 0.3rem 1.2rem;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin-top: 0.75rem;
}
.confidence-bar-wrap {
    margin-top: 1.25rem;
}
.confidence-label {
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    opacity: 0.7;
    margin-bottom: 0.4rem;
}
.confidence-bar-bg {
    background: rgba(0,0,0,0.25);
    border-radius: 99px;
    height: 8px;
    overflow: hidden;
}
.confidence-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: rgba(255,255,255,0.85);
    transition: width 0.8s ease;
}

/* ── Stat preview bars ── */
.preview-section { margin: 1.5rem 0 0.5rem; }
.preview-title {
    font-size: 0.7rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #8A90B8;
    margin-bottom: 0.85rem;
}
.pbar-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}
.pbar-name {
    width: 80px;
    font-size: 0.72rem;
    font-weight: 700;
    color: #C0C6E8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    flex-shrink: 0;
}
.pbar-track {
    flex: 1;
    background: rgba(255,255,255,0.07);
    border-radius: 99px;
    height: 7px;
    overflow: hidden;
}
.pbar-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #FFD700, #FF6B35);
}
.pbar-val {
    width: 30px;
    font-size: 0.72rem;
    font-weight: 800;
    color: #E0E4FF;
    text-align: right;
    flex-shrink: 0;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #3A3F5C;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    margin-top: 3rem;
    padding-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ── Load model & preprocessing objects ────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    model  = tf.keras.models.load_model("pokemon_model.h5")
    scaler = joblib.load("scaler.pkl")
    le     = joblib.load("label_encoder.pkl")
    return model, scaler, le

try:
    model, scaler, label_encoder = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error   = str(e)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <span class="pokeball-deco">⚡</span>
    <p class="hero-eyebrow">AI-Powered Analysis</p>
    <h1 class="hero-title">PokéType Oracle</h1>
    <p class="hero-sub">Feed it stats. Receive the truth.</p>
</div>
<div class="fancy-divider"></div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️ Could not load model artifacts: {load_error}")
    st.stop()

# ── Stat inputs ────────────────────────────────────────────────────────────────
st.markdown('<p style="color:#8A90B8;font-size:0.78rem;letter-spacing:0.2em;text-transform:uppercase;font-weight:700;margin-bottom:0.5rem">Pokémon Battle Statistics</p>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    hp         = st.number_input("❤️  HP",             min_value=1, max_value=300, value=65,  step=1)
    defense    = st.number_input("🛡️  Defense",        min_value=1, max_value=300, value=60,  step=1)
    sp_attack  = st.number_input("✨  Special Attack",  min_value=1, max_value=300, value=65,  step=1)
with col2:
    attack     = st.number_input("⚔️  Attack",         min_value=1, max_value=300, value=52,  step=1)
    speed      = st.number_input("💨  Speed",           min_value=1, max_value=300, value=65,  step=1)
    sp_defense = st.number_input("🔮  Special Defense", min_value=1, max_value=300, value=65,  step=1)

# ── Live stat preview bars ─────────────────────────────────────────────────────
MAX_STAT = 300
stats_map = [
    ("HP",       hp,         "❤️"),
    ("Attack",   attack,     "⚔️"),
    ("Defense",  defense,    "🛡️"),
    ("Sp. Atk",  sp_attack,  "✨"),
    ("Sp. Def",  sp_defense, "🔮"),
    ("Speed",    speed,      "💨"),
]

bars_html = '<div class="preview-section"><p class="preview-title">Live Stat Visualiser</p>'
for name, val, _ in stats_map:
    pct = int(val / MAX_STAT * 100)
    bars_html += f"""
    <div class="pbar-row">
        <span class="pbar-name">{name}</span>
        <div class="pbar-track"><div class="pbar-fill" style="width:{pct}%"></div></div>
        <span class="pbar-val">{val}</span>
    </div>"""
bars_html += "</div>"
st.markdown(bars_html, unsafe_allow_html=True)

st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)

# ── Predict ────────────────────────────────────────────────────────────────────
if st.button("⚡ REVEAL TYPE ⚡"):
    features = np.array([[hp, attack, defense, speed, sp_attack, sp_defense]], dtype=float)
    features_scaled = scaler.transform(features)

    with st.spinner("Consulting the Oracle…"):
        prediction = model.predict(features_scaled)

    predicted_class = int(np.argmax(prediction))
    confidence      = float(prediction[0][predicted_class]) * 100
    predicted_type  = label_encoder.inverse_transform([predicted_class])[0]

    c1, c2 = get_type_colors(predicted_type)

    # Type emoji mapping
    TYPE_EMOJI = {
        "fire":"🔥","water":"💧","grass":"🌿","electric":"⚡","psychic":"🔮",
        "ice":"❄️","dragon":"🐉","dark":"🌑","fairy":"🌸","normal":"⭐",
        "fighting":"👊","flying":"🦅","poison":"☠️","ground":"🏔️","rock":"💎",
        "bug":"🐛","ghost":"👻","steel":"⚙️",
    }
    emoji = TYPE_EMOJI.get(predicted_type.lower(), "✨")
    conf_bar = min(int(confidence), 100)

    st.markdown(f"""
    <div class="result-card" style="background: linear-gradient(135deg, {c1}22 0%, {c2}15 100%);
         border: 1.5px solid {c1}55;">
        <p class="result-eyebrow" style="color:{c1}">Oracle Speaks</p>
        <div class="result-type" style="color:{c1}">{emoji} {predicted_type.upper()}</div>
        <span class="result-badge" style="color:{c1}">Confidence: {confidence:.1f}%</span>
        <div class="confidence-bar-wrap">
            <p class="confidence-label" style="color:{c1}">Certainty Level</p>
            <div class="confidence-bar-bg">
                <div class="confidence-bar-fill" style="width:{conf_bar}%;
                     background: linear-gradient(90deg, {c1}, {c2});"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top-3 predictions
    top3_idx   = np.argsort(prediction[0])[::-1][:3]
    top3_types = label_encoder.inverse_transform(top3_idx)
    top3_probs = prediction[0][top3_idx] * 100

    st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<p style="color:#8A90B8;font-size:0.72rem;letter-spacing:0.2em;text-transform:uppercase;font-weight:700">Runner-up Predictions</p>', unsafe_allow_html=True)

    cols = st.columns(3)
    for i, (t, p) in enumerate(zip(top3_types, top3_probs)):
        tc1, tc2 = get_type_colors(t)
        rank_emoji = ["🥇","🥈","🥉"][i]
        te = TYPE_EMOJI.get(t.lower(), "✨")
        with cols[i]:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,{tc1}1A,{tc2}0D);
                        border:1px solid {tc1}44;border-radius:14px;
                        padding:0.9rem 0.75rem;text-align:center;">
                <div style="font-size:1.5rem;margin-bottom:0.25rem">{te}</div>
                <div style="font-family:'Bangers',cursive;font-size:1.1rem;
                            letter-spacing:0.08em;color:{tc1}">{t.upper()}</div>
                <div style="font-size:0.78rem;color:#8A90B8;font-weight:700;margin-top:0.2rem">
                    {rank_emoji} {p:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    POKÉTYPE ORACLE &nbsp;·&nbsp; NEURAL NETWORK POWERED &nbsp;·&nbsp; ⚡
</div>
""", unsafe_allow_html=True)