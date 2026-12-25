import streamlit as st
import pandas as pd
import numpy as np
import requests
import airportsdata
from math import radians, sin, cos, sqrt, atan2
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE SETUP & AVIATION COCKPIT / OCC CUSTOM CSS THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="AeroWeather OCC | Live Aviation Weather & Cost Analyzer",
    page_icon="🛫",
    layout="wide"
)

st.markdown("""
<style>
    /* Deep Night-Sky & Radar Backdrop */
    .stApp {
        background: radial-gradient(circle at top right, #0D1F3C 0%, #060D1A 60%, #040811 100%);
        color: #E6F1FF;
    }

    /* Sidebar Flight Deck Styling */
    section[data-testid="stSidebar"] {
        background-color: #081224;
        border-right: 1px solid rgba(0, 212, 255, 0.25);
    }

    /* Aviation Telemetry Header Banner */
    .occ-banner {
        background: linear-gradient(90deg, rgba(13, 35, 68, 0.92) 0%, rgba(8, 22, 46, 0.95) 100%);
        border: 1px solid rgba(0, 212, 255, 0.4);
        border-left: 6px solid #00D4FF;
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.12);
    }
    .occ-title {
        font-size: 28px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: 0.5px;
        margin: 0;
    }
    .occ-subtitle {
        font-size: 14px;
        color: #93C5FD;
        margin-top: 6px;
        margin-bottom: 0;
    }

    /* Glass Telemetry Cards */
    .telemetry-card {
        background: rgba(11, 27, 52, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    }
    .telemetry-label {
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #38BDF8;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .telemetry-value {
        font-size: 20px;
        font-weight: 700;
        color: #F8FAFC;
    }
    .telemetry-sub {
        font-size: 13px;
        color: #94A3B8;
        margin-top: 4px;
    }

    /* KPI Metric Boxes */
    div[data-testid="stMetric"] {
        background: rgba(11, 27, 52, 0.9);
        border: 1px solid rgba(0, 212, 255, 0.35);
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetricLabel"] {
        color: #7DD3FC !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="occ-banner">
    <p class="occ-title">🛫 AEROWEATHER OCC — LIVE AVIATION WEATHER & DISRUPTION COST ANALYZER</p>
    <p class="occ-subtitle">
        REAL-TIME METAR / OPEN-METEO TELEMETRY • 9,000+ GLOBAL AIRPORTS • AI HOLDING & DGCA FINANCIAL EXPOSURE ENGINE
    </p>
</div>
""", unsafe_allow_html=True)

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
                "name": info["name"],
                "city": info["city"],
                "country": info["country"],
                "lat": info["lat"],
                "lon": info["lon"]
            }
    return dict(sorted(airport_dict.items()))

GLOBAL_AIRPORTS = load_global_airports()
AIRPORT_LABELS = list(GLOBAL_AIRPORTS.keys())

default_orig = next((i for i, k in enumerate(AIRPORT_LABELS) if k.startswith("MAA —")), 0)
default_dest = next((i for i, k in enumerate(AIRPORT_LABELS) if k.startswith("DXB —")), 1)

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
@st.cache_data(ttl=300)
def fetch_live_airport_weather(lat, lon):
    base = "https://" + "api." + "open-meteo.com" + "/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,precipitation,weather_code,wind_speed_10m,cloud_cover"
    }
    try:
        res = requests.get(base, params=params, timeout=10)
        res.raise_for_status()
        current = res.json().get("current", {})

        # Estimate runway visibility from live cloud cover & precipitation
        precip = float(current.get("precipitation") or 0.0)
        clouds = float(current.get("cloud_cover") or 20.0)
        est_vis = 800.0 if precip > 5.0 else (2800.0 if precip > 1.0 else (6000.0 if clouds > 85 else 10000.0))

        return {
            "temp": float(current.get("temperature_2m") or 26.0),
            "precip": precip,
            "wind": float(current.get("wind_speed_10m") or 10.0),
            "visibility": est_vis,
            "code": int(current.get("weather_code") or 0),
            "status": "LIVE METEO FEED"
        }
    except Exception as e:
        st.warning(f"Weather API error: {e}")
        return {
            "temp": 27.0, "precip": 0.0, "wind": 12.0,
            "visibility": 8000.0, "code": 0, "status": "STANDBY METEO"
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

    clf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X, is_delayed := high_risk)
    reg = RandomForestRegressor(n_estimators=80, random_state=42).fit(X, disruption_mins)

    return clf, reg, X.columns.tolist()

clf_model, reg_model, feature_cols = train_ai_models()

# ---------------------------------------------------------
# 5. SIDEBAR FLIGHT DISPATCH CONSOLE
# ---------------------------------------------------------
st.sidebar.markdown("### 🎛️ FLIGHT DISPATCH CONSOLE")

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
    "Airline Carrier (Search Name or IATA)",
    AIRLINES_LIST,
    index=AIRLINES_LIST.index("IndiGo (6E)")
)

if airline_choice == "Other / Custom Airline":
    airline_name = st.sidebar.text_input("Enter Custom Airline Name", value="Charter / Cargo")
else:
    airline_name = airline_choice

orig_label = st.sidebar.selectbox(
    "Departure Airport (DEP)",
    AIRPORT_LABELS,
    index=default_orig
)
dest_label = st.sidebar.selectbox(
    "Arrival Airport (ARR)",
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
    "Aircraft Equipment",
    ["Airbus A320", "Boeing 737", "ATR 72", "Boeing 777", "Airbus A350"]
)
passengers = st.sidebar.slider("PAX Load (Booked Seats)", min_value=40, max_value=380, value=180)
time_of_day = st.sidebar.selectbox(
    "ATC Slot / Traffic Window",
    ["Morning Peak", "Afternoon", "Evening Peak", "Late Night"]
)

orig_weather = fetch_live_airport_weather(orig_info["lat"], orig_info["lon"])
dest_weather = fetch_live_airport_weather(dest_info["lat"], dest_info["lon"])
detected_weather = classify_weather_severity(orig_weather, dest_weather)

st.sidebar.divider()
st.sidebar.markdown("### 🛰️ WEATHER TELEMETRY SOURCE")
use_live_weather = st.sidebar.toggle("Live Open-Meteo API Feed", value=True)

if use_live_weather:
    weather = detected_weather
    st.sidebar.success(f"ACTIVE WX: **{weather}**")
else:
    weather = st.sidebar.selectbox(
        "Simulate Adverse Weather",
        [
            "Clear VFR Conditions",
            "Strong Crosswinds / ATC Spacing",
            "Heavy Rain / Convective Storm",
            "Dense Fog / Low Visibility (<1km)"
        ]
    )

# ---------------------------------------------------------
# 6. LIVE AIRCRAFT RADAR API + METAR TELEMETRY + ROUTE MAP
# ---------------------------------------------------------
@st.cache_data(ttl=60)
def fetch_live_aircraft_in_corridor(lat1, lon1, lat2, lon2):
    # Create a bounding box around the route (clamped to max 18 deg span for fast API response)
    mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    lat_span = min(max(abs(lat1 - lat2) / 2 + 2.5, 3.0), 9.0)
    lon_span = min(max(abs(lon1 - lon2) / 2 + 2.5, 3.0), 9.0)

    lamin, lamax = round(mid_lat - lat_span, 3), round(mid_lat + lat_span, 3)
    lomin, lomax = round(mid_lon - lon_span, 3), round(mid_lon + lon_span, 3)

    url = "https://" + "opensky-network.org" + "/api/states/all"
    params = {"lamin": lamin, "lomin": lomin, "lamax": lamax, "lomax": lomax}

    try:
        res = requests.get(url, params=params, timeout=10)
        res.raise_for_status()
        states = res.json().get("states") or []
        aircraft_list = []
        for s in states[:40]:  # Limit to 40 live aircraft for smooth rendering
            callsign = (s[1] or "").strip() or s[0].upper()
            lon, lat = s[5], s[6]
            on_ground = s[8]
            if lat is not None and lon is not None and not on_ground:
                alt_ft = int(round((s[7] or 0) * 3.28084))
                speed_kts = int(round((s[9] or 0) * 1.94384))
                heading = int(round(s[10] or 0))
                aircraft_list.append({
                    "icao24": s[0],
                    "callsign": callsign,
                    "origin_country": s[2],
                    "lon": lon,
                    "lat": lat,
                    "alt_ft": alt_ft,
                    "speed_kts": speed_kts,
                    "heading": heading
                })
        return pd.DataFrame(aircraft_list), "LIVE ADS-B RADAR"
    except Exception:
        return pd.DataFrame(), "RADAR STANDBY"

live_planes_df, radar_status = fetch_live_aircraft_in_corridor(
    orig_info["lat"], orig_info["lon"], dest_info["lat"], dest_info["lon"]
)

sector_type = "INTERNATIONAL SECTOR" if is_international else "DOMESTIC SECTOR"
st.markdown(
    f"#### 📡 FLIGHT PLAN, LIVE ADS-B RADAR & METAR TELEMETRY: `{orig_info['iata']}` ➔ `{dest_info['iata']}` "
    f"• `{distance_km:,} KM` • `{sector_type}`"
)

t_col1, t_col2, t_col3 = st.columns([1, 1, 1.1])

with t_col1:
    st.markdown(f"""
    <div class="telemetry-card">
        <div class="telemetry-label">🛫 DEPARTURE ({orig_info['iata']}) — {orig_weather['status']}</div>
        <div class="telemetry-value">{orig_info['city']}, {orig_info['country']}</div>
        <div class="telemetry-sub">
            🌡️ {orig_weather['temp']}°C &nbsp;|&nbsp; 💨 {orig_weather['wind']} km/h &nbsp;|&nbsp;
            🌧️ {orig_weather['precip']} mm &nbsp;|&nbsp; 👁️ {orig_weather['visibility']/1000:.1f} km VIS
        </div>
    </div>
    """, unsafe_allow_html=True)

with t_col2:
    st.markdown(f"""
    <div class="telemetry-card">
        <div class="telemetry-label">🛬 ARRIVAL ({dest_info['iata']}) — {dest_weather['status']}</div>
        <div class="telemetry-value">{dest_info['city']}, {dest_info['country']}</div>
        <div class="telemetry-sub">
            🌡️ {dest_weather['temp']}°C &nbsp;|&nbsp; 💨 {dest_weather['wind']} km/h &nbsp;|&nbsp;
            🌧️ {dest_weather['precip']} mm &nbsp;|&nbsp; 👁️ {dest_weather['visibility']/1000:.1f} km VIS
        </div>
    </div>
    """, unsafe_allow_html=True)

with t_col3:
    mode_tag = "LIVE OPEN-METEO API" if use_live_weather else "SIMULATED STRESS-TEST"
    st.markdown(f"""
    <div class="telemetry-card" style="border-color: #38BDF8;">
        <div class="telemetry-label">🌩️ ACTIVE ROUTE WX • {radar_status}</div>
        <div class="telemetry-value" style="color: #38BDF8;">{weather}</div>
        <div class="telemetry-sub">Carrier: <b>{airline_name}</b> • {len(live_planes_df)} Airborne Flights</div>
    </div>
    """, unsafe_allow_html=True)

# Interactive Flight Route + Live Airborne Aircraft Radar Map
mid_lat = (orig_info["lat"] + dest_info["lat"]) / 2
mid_lon = (orig_info["lon"] + dest_info["lon"]) / 2
zoom_level = 4.2 if distance_km < 1600 else (2.5 if distance_km < 4500 else 1.6)

map_fig = go.Figure()

# 1. Planned Route Line & Airport Endpoints
map_fig.add_trace(go.Scattermap(
    mode="lines+markers",
    lon=[orig_info["lon"], dest_info["lon"]],
    lat=[orig_info["lat"], dest_info["lat"]],
    marker=dict(size=13, color=["#00D4FF", "#F59E0B"]),
    line=dict(width=3, color="#00D4FF"),
    name="Planned Sector",
    text=[f"DEP: {orig_info['iata']} ({orig_info['city']})", f"ARR: {dest_info['iata']} ({dest_info['city']})"],
    hoverinfo="text"
))

# 2. Live Airborne Aircraft Blips from OpenSky ADS-B
if not live_planes_df.empty:
    hover_labels = [
        f"✈️ {row['callsign']} ({row['origin_country']})<br>"
        f"Alt: {row['alt_ft']:,} ft | Speed: {row['speed_kts']} kts | Hdg: {row['heading']}°"
        for _, row in live_planes_df.iterrows()
    ]
    map_fig.add_trace(go.Scattermap(
        mode="markers+text",
        lon=live_planes_df["lon"],
        lat=live_planes_df["lat"],
        marker=dict(size=10, color="#10B981"),
        text=live_planes_df["callsign"],
        textposition="top center",
        textfont=dict(size=10, color="#A7F3D0"),
        name="Live Airborne Traffic",
        hovertext=hover_labels,
        hoverinfo="text"
    ))

map_fig.update_layout(
    map=dict(
        style="carto-darkmatter",
        center=dict(lat=mid_lat, lon=mid_lon),
        zoom=zoom_level
    ),
    margin=dict(l=0, r=0, t=8, b=0),
    height=320,
    paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="bottom", y=0.02, xanchor="left", x=0.01, font=dict(color="#E6F1FF"))
)
st.plotly_chart(map_fig, use_container_width=True)

# Live Aircraft Inspector Bar
if not live_planes_df.empty:
    selected_callsign = st.selectbox(
        "🛰️ Inspect Live Airborne Aircraft in Sector (Real-Time ADS-B Transponder):",
        live_planes_df["callsign"].tolist()
    )
    ac_row = live_planes_df[live_planes_df["callsign"] == selected_callsign].iloc[0]
    ac_weather = fetch_live_airport_weather(ac_row["lat"], ac_row["lon"])
    st.info(
        f"**LIVE TRANSPONDER `{ac_row['callsign']}` (ICAO24: `{ac_row['icao24']}` | {ac_row['origin_country']})** — "
        f"Position: `{ac_row['lat']:.2f}°, {ac_row['lon']:.2f}°` | Altitude: **`{ac_row['alt_ft']:,} ft`** | "
        f"Ground Speed: **`{ac_row['speed_kts']} kts`** | Heading: **`{ac_row['heading']}°`** | "
        f"En-Route Weather Below: **`{ac_weather['temp']}°C, Wind {ac_weather['wind']} km/h`**"
    )
else:
    st.caption("ℹ️ No active ADS-B transponders returned in this sector right now (or OpenSky anonymous rate limit reached—refreshes every 60s).")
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
    delta="Severe Weather Alert" if weather_risk_prob >= 65 else "Normal WX Risk",
    delta_color="inverse"
)

col2.metric(
    label="Est. Holding / Turnaround Impact",
    value=f"{holding_minutes} mins",
    delta="CAT-III / Diversion Risk" if holding_minutes >= 120 else "Standard Spacing",
    delta_color="inverse"
)

col3.metric(
    label="Weather-Induced Financial Exposure",
    value=f"₹ {total_financial_loss:,.0f}",
    delta="Passenger Care Active" if holding_minutes >= 120 else "Fuel & Crew Only",
    delta_color="inverse"
)

st.divider()

left_col, right_col = st.columns([1.4, 1])

with left_col:
    st.markdown("#### 📊 FINANCIAL EXPOSURE BY AVIATION COST CATEGORY")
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
        color_discrete_sequence=["#00D4FF", "#38BDF8", "#F59E0B", "#F97316", "#EF4444"]
    )
    fig.update_layout(
        showlegend=False,
        yaxis_title="Estimated Loss (₹ INR)",
        xaxis_title="",
        paper_bgcolor="rgba(11, 27, 52, 0.6)",
        plot_bgcolor="rgba(11, 27, 52, 0.6)",
        font=dict(color="#E6F1FF")
    )
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.markdown("#### 🧠 OCC DISPATCH & EXECUTIVE ADVISORY")
    if holding_minutes < 60:
        st.success(
            f"**CLEAR DISPATCH ({airline_name}):** Standard ATF fuel uplift and flight plan approved for "
            f"**{orig_info['iata']}–{dest_info['iata']}**. Minimal weather cost exposure."
        )
    elif holding_minutes < 120:
        st.warning(
            "**MODERATE WX ADVISORY:** Carry contingency holding fuel (ATF). "
            "Expedite gate turnaround to avoid crossing the **120-minute passenger care threshold** "
            f"(+₹ {passengers * meal_rate:,.0f})."
        )
    elif holding_minutes < 180:
        st.error(
            "**ADVERSE WX ALERT:** High probability of airborne holding or low-visibility approach delays. "
            "Load alternate airport diversion fuel and prepare vouchers before hitting the "
            f"**180-minute rebooking penalty** (+₹ {passengers * comp_rate:,.0f})."
        )
    else:
        st.error(
            "**CRITICAL DISRUPTION / GROUND STOP:** High risk of runway closure or diversion. "
            "OCC should delay pushback at origin (ground-stop) to save airborne holding fuel "
            "and block crew/passenger hotels early."
        )

    st.info(
        f"**AIRCRAFT UNIT ECONOMICS:** Holding or idling a **{aircraft}** on a "
        f"**{distance_km:,} km** sector burns **₹ {aircraft_burn_rate:,}/min** in extra ATF fuel and crew hours."
    )
