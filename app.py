import streamlit as st
import pandas as pd
import numpy as np
import requests
import airportsdata
from math import radians, sin, cos, sqrt, atan2
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import plotly.express as px

# ---------------------------------------------------------
# 1. PAGE SETUP (WEATHER-FOCUSED)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Live Aviation Weather & Financial Risk Analyzer",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ Live Aviation Weather & Airline Financial Impact Analyzer")
st.markdown(
    "Analyze **real-time meteorological conditions (Open-Meteo Weather API)** across **9,000+ global airports** "
    "to evaluate weather-induced operational risk, extra fuel burn, and airline financial exposure."
)

# ---------------------------------------------------------
# 2. LOAD ALL GLOBAL AIRPORTS (9,000+ IATA AIRPORTS)
# ---------------------------------------------------------
@st.cache_resource
def load_global_airports():
    iata_db = airportsdata.load("IATA")
    airport_dict = {}
    for code, info in iata_db.items():
        if info.get("iata") and info.get("lat") and info.get("lon"):
            label = f"{code} — {info['name']} ({info['city']}, {info['country']})"
            airport_dict[label] = {
                "iata": code,
                "city": info["city"],
                "country": info["country"],
                "lat": info["lat"],
                "lon": info["lon"]
            }
    return dict(sorted(airport_dict.items()))

GLOBAL_AIRPORTS = load_global_airports()
AIRPORT_LABELS = list(GLOBAL_AIRPORTS.keys())

default_orig = next((i for i, k in enumerate(AIRPORT_LABELS) if k.startswith("MAA —")), 0)
default_dest = next((i for i, k in enumerate(AIRPORT_LABELS) if k.startswith("DEL —")), 1)

# ---------------------------------------------------------
# 3. HAVERSINE DISTANCE & LIVE WEATHER API HELPER
# ---------------------------------------------------------
def calculate_distance_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return int(round(R * c))

@st.cache_data(ttl=600)
def fetch_live_airport_weather(lat, lon):
    url = (
        f"https://open-meteo.com?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,precipitation,weather_code,wind_speed_10m,visibility"
    )
    try:
        res = requests.get(url, timeout=5)
        res.raise_for_status()
        current = res.json().get("current", {})
        return {
            "temp": current.get("temperature_2m", 26.0),
            "precip": current.get("precipitation", 0.0),
            "wind": current.get("wind_speed_10m", 10.0),
            "visibility": current.get("visibility", 10000.0),
            "code": current.get("weather_code", 0),
            "status": "Live"
        }
    except Exception:
        return {
            "temp": 27.0, "precip": 0.0, "wind": 12.0,
            "visibility": 8000.0, "code": 0, "status": "Fallback"
        }

def classify_weather_severity(orig_w, dest_w):
    min_vis = min(orig_w["visibility"], dest_w["visibility"])
    max_precip = max(orig_w["precip"], dest_w["precip"])
    max_wind = max(orig_w["wind"], dest_w["wind"])
    codes = {orig_w["code"], dest_w["code"]}

    if min_vis < 1000 or 45 in codes or 48 in codes:
        return "Dense Fog / Low Visibility (<1km)"
    elif max_precip > 2.5 or any(c in codes for c in [63, 65, 80, 81, 82, 95, 96, 99]):
        return "Heavy Rain / Convective Storm"
    elif max_wind > 28 or min_vis < 3500:
        return "Strong Crosswinds / ATC Spacing"
    else:
        return "Clear VFR Conditions"

# ---------------------------------------------------------
# 4. AI WEATHER IMPACT MODEL TRAINING
# ---------------------------------------------------------
@st.cache_resource
def train_ai_models():
    np.random.seed(42)
    n_samples = 3000

    haul_types = ["Short-Haul (<1,500 km)", "Medium-Haul (1,500–4,000 km)", "Long-Haul (>4,000 km)"]
    aircrafts = ["Airbus A320", "Boeing 737", "ATR 72", "Boeing 777", "Airbus A350"]
    weathers = [
        "Clear VFR Conditions",
        "Strong Crosswinds / ATC Spacing",
        "Heavy Rain / Convective Storm",
        "Dense Fog / Low Visibility (<1km)"
    ]
    times = ["Afternoon", "Late Night", "Morning Peak", "Evening Peak"]

    data = pd.DataFrame({
        "haul_type": np.random.choice(haul_types, n_samples),
        "aircraft": np.random.choice(aircrafts, n_samples),
        "weather": np.random.choice(weathers, n_samples, p=[0.45, 0.25, 0.20, 0.10]),
        "time_of_day": np.random.choice(times, n_samples),
        "passengers": np.random.randint(50, 350, n_samples)
    })

    base_impact = np.random.normal(10, 6, n_samples)
    weather_impact = data["weather"].map({
        "Clear VFR Conditions": 0,
        "Strong Crosswinds / ATC Spacing": 45,
        "Heavy Rain / Convective Storm": 115,
        "Dense Fog / Low Visibility (<1km)": 210
    })
    time_impact = data["time_of_day"].map({
        "Late Night": 0,
        "Afternoon": 15,
        "Morning Peak": 35,
        "Evening Peak": 50
    })
    haul_impact = data["haul_type"].map({
        "Short-Haul (<1,500 km)": 0,
        "Medium-Haul (1,500–4,000 km)": 10,
        "Long-Haul (>4,000 km)": 20
    })

    noise = np.random.normal(0, 18, n_samples)
    disruption_mins = np.clip(base_impact + weather_impact + time_impact + haul_impact + noise, 0, 480)
    high_risk = (disruption_mins >= 30).astype(int)

    X = pd.get_dummies(data[["haul_type", "aircraft", "weather", "time_of_day", "passengers"]])

    clf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X, high_risk)
    reg = RandomForestRegressor(n_estimators=80, random_state=42).fit(X, disruption_mins)

    return clf, reg, X.columns.tolist()

clf_model, reg_model, feature_cols = train_ai_models()

# ---------------------------------------------------------
# 5. SIDEBAR INPUTS (GLOBAL AIRPORTS & WEATHER API)
# ---------------------------------------------------------
st.sidebar.header("🌍 Airport & Flight Setup")

AIRLINES_LIST = sorted([
    "IndiGo (6E)", "Air India (AI)", "Air India Express (IX)", "Akasa Air (QP)",
    "SpiceJet (SG)", "Alliance Air (9I)", "Star Air (S5)", "Fly91 (IC)",
    "Emirates (EK)", "Etihad Airways (EY)", "Qatar Airways (QR)", "flydubai (FZ)",
    "Air Arabia (G9)", "Saudia (SV)", "Gulf Air (GF)", "Oman Air (WY)", "Kuwait Airways (KU)",
    "Singapore Airlines (SQ)", "Scoot (TR)", "Malaysia Airlines (MH)", "AirAsia (AK)",
    "Batik Air Malaysia (OD)", "Thai Airways (TG)", "SriLankan Airlines (UL)",
    "Cathay Pacific (CX)", "Japan Airlines (JL)", "ANA All Nippon Airways (NH)",
    "Korean Air (KE)", "British Airways (BA)", "Virgin Atlantic (VS)", "Lufthansa (LH)",
    "Air France (AF)", "KLM Royal Dutch Airlines (KL)", "Turkish Airlines (TK)",
    "Swiss International Air Lines (SWISS)", "Finnair (AY)", "ITA Airways (AZ)",
    "United Airlines (UA)", "Delta Air Lines (DL)", "American Airlines (AA)",
    "Air Canada (AC)", "Qantas (QF)", "Ethiopian Airlines (ET)", "Kenya Airways (KQ)",
    "Other / Custom Airline"
])

airline_choice = st.sidebar.selectbox(
    "Airline Carrier (Type name or IATA code)",
    AIRLINES_LIST,
    index=AIRLINES_LIST.index("IndiGo (6E)")
)

if airline_choice == "Other / Custom Airline":
    airline_name = st.sidebar.text_input("Enter Custom Airline Name", value="Charter / Cargo")
else:
    airline_name = airline_choice

orig_label = st.sidebar.selectbox(
    "Departure Airport (IATA or City)",
    AIRPORT_LABELS,
    index=default_orig
)
dest_label = st.sidebar.selectbox(
    "Arrival Airport (IATA or City)",
    AIRPORT_LABELS,
    index=default_dest
)

orig_info = GLOBAL_AIRPORTS[orig_label]
dest_info = GLOBAL_AIRPORTS[dest_label]

distance_km = calculate_distance_km(
    orig_info["lat"], orig_info["lon"],
    dest_info["lat"], dest_info["lon"]
)
is_international = orig_info["country"] != dest_info["country"]

if distance_km < 1500:
    haul_type = "Short-Haul (<1,500 km)"
elif distance_km <= 4000:
    haul_type = "Medium-Haul (1,500–4,000 km)"
else:
    haul_type = "Long-Haul (>4,000 km)"

aircraft = st.sidebar.selectbox(
    "Aircraft Type",
    ["Airbus A320", "Boeing 737", "ATR 72", "Boeing 777", "Airbus A350"]
)
passengers = st.sidebar.slider("Passenger Load", min_value=40, max_value=380, value=180)
time_of_day = st.sidebar.selectbox(
    "Traffic Window",
    ["Morning Peak", "Afternoon", "Evening Peak", "Late Night"]
)

orig_weather = fetch_live_airport_weather(orig_info["lat"], orig_info["lon"])
dest_weather = fetch_live_airport_weather(dest_info["lat"], dest_info["lon"])
detected_weather = classify_weather_severity(orig_weather, dest_weather)

st.sidebar.divider()
st.sidebar.subheader("🛰️ Live Weather API Control")
use_live_weather = st.sidebar.toggle("Use Real-Time Weather API", value=True)

if use_live_weather:
    weather = detected_weather
    st.sidebar.success(f"Live API Classification:\n**{weather}**")
else:
    weather = st.sidebar.selectbox(
        "Simulate Weather Condition",
        [
            "Clear VFR Conditions",
            "Strong Crosswinds / ATC Spacing",
            "Heavy Rain / Convective Storm",
            "Dense Fog / Low Visibility (<1km)"
        ]
    )

# ---------------------------------------------------------
# 6. LIVE AIRPORT METEOROLOGICAL TELEMETRY PANEL
# ---------------------------------------------------------
route_badge = "🌍 International Sector" if is_international else "🇮🇳 Domestic Sector"
st.subheader(
    f"📡 Live Airport Weather Telemetry: {orig_info['iata']} ➔ {dest_info['iata']} "
    f"({distance_km:,} km | {route_badge})"
)

w_col1, w_col2, w_col3 = st.columns([1, 1, 1.2])
with w_col1:
    st.markdown(f"**Departure: {orig_info['iata']} ({orig_info['city']})**")
    st.write(
        f"🌡️ Temp: **{orig_weather['temp']}°C** | 💨 Wind: **{orig_weather['wind']} km/h**\n\n"
        f"🌧️ Precip: **{orig_weather['precip']} mm** | 👁️ Visibility: **{orig_weather['visibility']/1000:.1f} km**"
    )
with w_col2:
    st.markdown(f"**Arrival: {dest_info['iata']} ({dest_info['city']})**")
    st.write(
        f"🌡️ Temp: **{dest_weather['temp']}°C** | 💨 Wind: **{dest_weather['wind']} km/h**\n\n"
        f"🌧️ Precip: **{dest_weather['precip']} mm** | 👁️ Visibility: **{dest_weather['visibility']/1000:.1f} km**"
    )
with w_col3:
    st.markdown("**Meteorological Risk Classification**")
    st.info(
        f"**{weather}**\n\n"
        f"Source: {'Live Open-Meteo API' if use_live_weather else 'Manual Weather Stress-Test'}"
    )

st.divider()

# ---------------------------------------------------------
# 7. AI WEATHER IMPACT & FINANCIAL COST ENGINE (INR)
# ---------------------------------------------------------
input_df = pd.DataFrame([{
    "haul_type": haul_type,
    "aircraft": aircraft,
    "weather": weather,
    "time_of_day": time_of_day,
    "passengers": passengers
}])

input_encoded = pd.get_dummies(input_df).reindex(columns=feature_cols, fill_value=0)
weather_risk_prob = clf_model.predict_proba(input_encoded)[0][1] * 100
holding_minutes = int(round(reg_model.predict(input_encoded)[0]))

aircraft_burn_rate = {
    "ATR 72": 1100,
    "Airbus A320": 1850,
    "Boeing 737": 1950,
    "Boeing 777": 4200,
    "Airbus A350": 4500
}[aircraft]

fuel_crew_cost = holding_minutes * aircraft_burn_rate
ripple_cost = fuel_crew_cost * 0.30 if time_of_day in ["Morning Peak", "Evening Peak"] else 0

meal_rate = 750 if is_international else 350
comp_rate = 18000 if is_international else 4500
hotel_rate = 11000 if is_international else 5000

meal_cost = (passengers * meal_rate) if holding_minutes >= 120 else 0
compensation_cost = (passengers * comp_rate) if holding_minutes >= 180 else 0
hotel_cost = (passengers * hotel_rate) if holding_minutes >= 360 else 0

total_financial_loss = fuel_crew_cost + ripple_cost + meal_cost + compensation_cost + hotel_cost

# ---------------------------------------------------------
# 8. KPI METRICS & VISUALIZATIONS
# ---------------------------------------------------------
col1, col2, col3 = st.columns(3)

col1.metric(
    label="Weather Disruption Risk",
    value=f"{weather_risk_prob:.1f}%",
    delta="Severe Weather Alert" if weather_risk_prob >= 65 else "Low Weather Risk",
    delta_color="inverse"
)

col2.metric(
    label="Est. Holding / Turnaround Impact",
    value=f"{holding_minutes} mins",
    delta="CAT-III / Diversion Risk" if holding_minutes >= 120 else "Normal Spacing",
    delta_color="inverse"
)

col3.metric(
    label="Weather-Induced Financial Exposure",
    value=f"₹ {total_financial_loss:,.0f}",
    delta="Passenger Care Triggered" if holding_minutes >= 120 else "Fuel & Crew Only",
    delta_color="inverse"
)

st.divider()

left_col, right_col = st.columns([1.4, 1])

with left_col:
    st.subheader("📊 Weather Impact Cost Breakdown")
    cost_df = pd.DataFrame({
        "Expense Category": [
            "Holding Fuel & Crew Burn",
            "Hub Schedule Ripple",
            "Passenger Meals (2+ Hrs)",
            "Rebooking / Diversion (3+ Hrs)",
            "Overnight Hotel Care (6+ Hrs)"
        ],
        "Cost (INR)": [fuel_crew_cost, ripple_cost, meal_cost, compensation_cost, hotel_cost]
    })

    fig = px.bar(
        cost_df,
        x="Expense Category",
        y="Cost (INR)",
        text_auto=".2s",
        color="Expense Category",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig.update_layout(showlegend=False, yaxis_title="Estimated Cost (₹ INR)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("🧠 AI Dispatch & Business Recommendation")
    if holding_minutes < 60:
        st.success(
            f"**Favorable Weather ({airline_name}):** Standard fuel uplift and flight plan approved for "
            f"**{orig_info['iata']}–{dest_info['iata']}**. Minimal weather cost exposure."
        )
    elif holding_minutes < 120:
        st.warning(
            "**Moderate Weather Advisory:** Carry extra contingency holding fuel (ATF). "
            "Expedite gate turnaround to avoid crossing the **120-minute passenger care threshold** "
            f"(+₹ {passengers * meal_rate:,.0f})."
        )
    elif holding_minutes < 180:
        st.error(
            "**Adverse Weather Alert:** High probability of ATC holding or low-visibility approach delays. "
            "Pre-book alternate airport fuel and prepare passenger vouchers before hitting the "
            f"**180-minute rebooking penalty** (+₹ {passengers * comp_rate:,.0f})."
        )
    else:
        st.error(
            "**Severe Weather Disruption:** High risk of airport closure or diversion. "
            "Operations Control should proactively delay departure at origin (ground-stop) to save "
            "airborne holding fuel and arrange hotel blocks early."
        )

    st.info(
        f"**Aviation Fuel & Ops Benchmark:** Holding or idling a **{aircraft}** on a "
        f"**{distance_km:,} km** sector costs **₹ {aircraft_burn_rate:,}/min** in extra ATF fuel and crew hours."
    )
