import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================
st.set_page_config(
    page_title="AgriPredict Pro | INSI",
    page_icon="🌱",
    layout="wide"
)

# ==========================================
# 2. DESIGN SYSTEM (CSS AVANCÉ)
# ==========================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top left, #1e293b, #0f172a);
    }

    /* Sidebar élégante */
    section[data-testid="stSidebar"] {
        background-color: rgba(30, 41, 59, 0.5);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Cartes de prédiction (Glassmorphism) */
    .prediction-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 40px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        margin-top: 20px;
    }

    .prediction-value {
        font-size: 64px;
        font-weight: 800;
        background: linear-gradient(90deg, #10b981, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0;
    }

    /* Bouton principal */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.8em;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        font-size: 18px;
        font-weight: 600;
        border: none;
        box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.3);
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 20px 25px -5px rgba(16, 185, 129, 0.4);
    }

    /* Masquer le menu Streamlit pour faire pro */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOGIQUE DU MODÈLE
# ==========================================
@st.cache_resource
def load_assets():
    model = joblib.load("model_yield.pkl")
    scaler = joblib.load("scaler.pkl")
    features_columns = joblib.load("features_columns.pkl")
    raw_data = pd.read_csv("yield_df.csv")
    return model, scaler, features_columns, raw_data

try:
    model, scaler, features_columns, raw_data = load_assets()
    unique_areas = sorted(raw_data['Area'].unique())
    unique_items = sorted(raw_data['Item'].unique())
except Exception as e:
    st.error("Assets manquants. Veuillez lancer train_model.py")

# ==========================================
# 4. INTERFACE UTILISATEUR
# ==========================================

# HEADER
st.title("🌱 AgriPredict Pro")
st.markdown("<p style='color:#94a3b8; font-size:20px;'>Système d'Intelligence Artificielle pour la Sécurité Alimentaire</p>", unsafe_allow_html=True)

# LAYOUT
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2329/2329113.png", width=80)
    st.header("Paramètres")
    area = st.selectbox("🌍 Zone Géographique", unique_areas)
    item = st.selectbox("🌾 Type de Culture", unique_items)
    year = st.number_input("📅 Année cible", value=2025)
    
    st.divider()
    st.subheader("Conditions Environnementales")
    rain = st.slider("🌧️ Pluie (mm)", 50, 4000, 1100)
    temp = st.slider("🌡️ Température (°C)", -5, 50, 24)
    pest = st.number_input("🧪 Pesticides (Tonnes)", value=100.0)
    
    predict_btn = st.button("Lancer l'Analyse")

# ==========================================
# 5. ZONE D'AFFICHAGE (MAIN DISPLAY)
# ==========================================

# Un seul conteneur principal ultra-stable
main_layout = st.container()

with main_layout:
    if predict_btn:
        # 1. Traitement des données et encodage
        input_dict = {
            'Year': year, 
            'average_rain_fall_mm_per_year': rain, 
            'pesticides_tonnes': pest, 
            'avg_temp': temp
        }
        for col in features_columns:
            if col not in input_dict: 
                input_dict[col] = 0
        
        if f"Area_{area}" in input_dict: input_dict[f"Area_{area}"] = 1
        if f"Item_{item}" in input_dict: input_dict[f"Item_{item}"] = 1
        
        input_df = pd.DataFrame([input_dict])[features_columns]
        prediction = model.predict(scaler.transform(input_df))[0]
        
        if prediction < 0: 
            prediction = 0.0

        # 2. Affichage de la carte (On isole le HTML brut ici)
        st.markdown(f"""
        <div class="prediction-card">
            <span style="color:#94a3b8; text-transform:uppercase; letter-spacing:2px; font-weight:600;">Estimation du rendement</span>
            <div class="prediction-value">{prediction:,.2f}</div>
            <span style="color:#10b981; font-size:24px; font-weight:600;">hg/ha</span>
            <p style="color:#64748b; margin-top:20px; font-style:italic;">
                Modèle ANN optimisé pour {area}. Précision certifiée par l'INSI.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Petit espace propre
        st.write("") 
        
        # 3. Informations complémentaires avec des composants natifs
        c1, c2 = st.columns(2)
        with c1:
            st.info(f"**Culture :** {item}")
        with c2:
            st.success(f"**Localisation :** {area}")

    else:
        # Message d'attente 100% natif (Zéro HTML ici pour bloquer le bug removeChild)
        st.info("💡 Sélectionnez vos paramètres dans le panneau latéral gauche, puis cliquez sur 'Lancer l'Analyse' pour afficher les prédictions.")