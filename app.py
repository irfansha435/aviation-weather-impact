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
# 6. FLIGHTRADAR24-STYLE LIVE MOVING RADAR & CLICKABLE PLANES
# ---------------------------------------------------------
def project_future_position(lat, lon, speed_kts, heading_deg, minutes_ahead):
    if speed_kts <= 0:
        return lat, lon
    dist_km = (speed_kts * 1.852) * (minutes_ahead / 60.0)
    R = 6371.0
    brng = radians(heading_deg)
    lat1 = radians(lat)
    lon1 = radians(lon)
    lat2 = np.arcsin(
        sin(lat1) * cos(dist_km / R) +
        cos(lat1) * sin(dist_km / R) * cos(brng)
    )
    lon2 = lon1 + atan2(
        sin(brng) * sin(dist_km / R) * cos(lat1),
        cos(dist_km / R) - sin(lat1) * sin(lat2)
    )
    return float(np.degrees(lat2)), float(np.degrees(lon2))

@st.cache_data(ttl=8)  # 8-second live refresh for smooth movement
def fetch_live_aircraft_adsb(lat1, lon1, lat2, lon2):
    mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    query_points = [(lat1, lon1), (mid_lat, mid_lon), (lat2, lon2)]
    seen_hex = set()
    aircraft_list = []

    endpoints = [
        "https://" + "api." + "adsb.lol" + "/v2/point",
        "https://" + "api." + "adsb.one" + "/v2/point"
    ]

    for base_ep in endpoints:
        for qlat, qlon in query_points:
            url = f"{base_ep}/{qlat:.4f}/{qlon:.4f}/250"
            try:
                res = requests.get(url, timeout=6)
                if res.status_code != 200:
                    continue
                ac_data = res.json().get("ac") or []
                for a in ac_data:
                    hex_id = a.get("hex")
                    lat = a.get("lat")
                    lon = a.get("lon")
                    alt = a.get("alt_baro")
                    if not hex_id or hex_id in seen_hex or lat is None or lon is None:
                        continue
                    if alt == "ground" or alt is None:
                        continue
                    seen_hex.add(hex_id)
                    callsign = (a.get("flight") or "").strip() or hex_id.upper()
                    aircraft_list.append({
                        "hex": hex_id.upper(),
                        "callsign": callsign,
                        "reg": a.get("r") or "N/A",
                        "type_code": a.get("t") or "UNK",
                        "lat": float(lat),
                        "lon": float(lon),
                        "alt_ft": int(float(alt)),
                        "speed_kts": int(round(float(a.get("gs") or 0))),
                        "heading": int(round(float(a.get("track") or 0)))
                    })
            except Exception:
                continue
        if aircraft_list:
            return pd.DataFrame(aircraft_list[:65]), "LIVE ADS-B RADAR (10s AUTO-TRACK)"

    return pd.DataFrame(), "RADAR STANDBY"

if "tracked_hex" not in st.session_state:
    st.session_state.tracked_hex = None

sector_type = "INTERNATIONAL SECTOR" if is_international else "DOMESTIC SECTOR"
st.markdown(
    f"#### 📡 FLIGHT PLAN, LIVE MOVING ADS-B RADAR & METAR TELEMETRY: `{orig_info['iata']}` ➔ `{dest_info['iata']}` "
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
        <div class="telemetry-label">🌩️ ACTIVE ROUTE WX • LIVE RADAR</div>
        <div class="telemetry-value" style="color: #38BDF8;">{weather}</div>
        <div class="telemetry-sub">Carrier: <b>{airline_name}</b> • {mode_tag}</div>
    </div>
    """, unsafe_allow_html=True)

live_track_toggle = st.toggle("🟢 Live Radar Auto-Movement (Updates aircraft positions every 10 seconds)", value=True)
refresh_interval = 10 if live_track_toggle else None

@st.fragment(run_every=refresh_interval)
def render_live_radar_panel():
    live_planes_df, radar_status = fetch_live_aircraft_adsb(
        orig_info["lat"], orig_info["lon"], dest_info["lat"], dest_info["lon"]
    )

    if live_planes_df.empty:
        st.warning("No airborne ADS-B transponders found in this corridor right now. Try selecting a major hub like DEL, DXB, or LHR.")
        return None

    live_planes_df["display_label"] = live_planes_df.apply(
        lambda r: f"✈️ {r['callsign']} | Type: {r['type_code']} | Reg: {r['reg']} | Alt: {r['alt_ft']:,} ft | {r['speed_kts']} kts",
        axis=1
    )

    # Sync dropdown index with clicked aircraft hex
    hex_list = live_planes_df["hex"].tolist()
    default_idx = hex_list.index(st.session_state.tracked_hex) if st.session_state.tracked_hex in hex_list else 0

    selected_label = st.selectbox(
        f"🛰️ {radar_status} ({len(live_planes_df)} Airborne) — Select or Click Any Plane Icon on Map:",
        live_planes_df["display_label"].tolist(),
        index=default_idx,
        key="radar_aircraft_selector"
    )
    selected_ac = live_planes_df[live_planes_df["display_label"] == selected_label].iloc[0]
    st.session_state.tracked_hex = selected_ac["hex"]

    # Project +30m and +60m future positions along live compass heading
    future_30_pos = project_future_position(
        selected_ac["lat"], selected_ac["lon"], selected_ac["speed_kts"], selected_ac["heading"], 30
    )
    future_60_pos = project_future_position(
        selected_ac["lat"], selected_ac["lon"], selected_ac["speed_kts"], selected_ac["heading"], 60
    )

    wx_now = fetch_live_airport_weather(selected_ac["lat"], selected_ac["lon"])
    wx_30 = fetch_live_airport_weather(future_30_pos[0], future_30_pos[1])
    wx_60 = fetch_live_airport_weather(future_60_pos[0], future_60_pos[1])
    ahead_severity = classify_weather_severity(wx_30, wx_60)
    st.session_state.ahead_wx_severity = ahead_severity

    # Live Flightradar24 Telemetry & Upcoming Weather Card
    st.markdown(f"""
    <div class="telemetry-card" style="border-left: 5px solid #FACC15; margin-top: 6px; margin-bottom: 10px;">
        <div class="telemetry-label" style="color: #FACC15;">
            ✈️ LIVE FLIGHTRADAR24 TELEMETRY & UPCOMING PATH WEATHER — {selected_ac['callsign']} ({selected_ac['type_code']} • REG: {selected_ac['reg']})
        </div>
        <div class="telemetry-sub" style="color: #F8FAFC; font-size: 14px;">
            <b>Live GPS:</b> {selected_ac['lat']:.3f}°, {selected_ac['lon']:.3f}° &nbsp;|&nbsp;
            <b>Altitude:</b> {selected_ac['alt_ft']:,} ft &nbsp;|&nbsp;
            <b>Ground Speed:</b> {selected_ac['speed_kts']} kts &nbsp;|&nbsp;
            <b>Heading:</b> {selected_ac['heading']}°
        </div>
        <div class="telemetry-sub" style="margin-top: 6px; color: #BAE6FD;">
            <b>Below Plane Now:</b> {wx_now['temp']}°C, Wind {wx_now['wind']} km/h &nbsp;➔&nbsp;
            <b>+30m Ahead:</b> {wx_30['temp']}°C, Wind {wx_30['wind']} km/h, Rain {wx_30['precip']} mm &nbsp;➔&nbsp;
            <b>+60m Ahead:</b> {wx_60['temp']}°C, Wind {wx_60['wind']} km/h, Rain {wx_60['precip']} mm
            &nbsp;•&nbsp; <b>Upcoming Path Weather:</b> <span style="color:#FACC15;"><b>{ahead_severity}</b></span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Single-World Radar Map with Directional Airplane Symbols (✈)
    map_fig = go.Figure()

    # Trace 0: Airport Corridor Line
    map_fig.add_trace(go.Scattermap(
        mode="lines+markers",
        lon=[orig_info["lon"], dest_info["lon"]],
        lat=[orig_info["lat"], dest_info["lat"]],
        marker=dict(size=12, color=["#00D4FF", "#38BDF8"]),
        line=dict(width=2, color="rgba(0, 212, 255, 0.45)"),
        name="Airport Corridor",
        text=[f"DEP: {orig_info['iata']}", f"ARR: {dest_info['iata']}"],
        hoverinfo="text"
    ))

    # Trace 1: All Live Airborne Flights rendered as rotated airplane symbols (✈)
    hover_labels = [
        f"✈️ {r['callsign']} ({r['type_code']} | {r['reg']})<br>"
        f"Alt: {r['alt_ft']:,} ft | Speed: {r['speed_kts']} kts | Hdg: {r['heading']}°<br>"
        f"<i>Click plane to inspect & forecast weather</i>"
        for _, r in live_planes_df.iterrows()
    ]
    plane_labels = [f"✈ {r['callsign']}" for _, r in live_planes_df.iterrows()]

    map_fig.add_trace(go.Scattermap(
        mode="text",
        lon=live_planes_df["lon"],
        lat=live_planes_df["lat"],
        text=plane_labels,
        textfont=dict(size=14, color="#FACC15"),
        customdata=live_planes_df["hex"],
        name="Live Flights (Click to Inspect)",
        hovertext=hover_labels,
        hoverinfo="text"
    ))

    # Trace 2: Highlighted Tracked Flight + Projected +30m / +60m Forecast Path
    map_fig.add_trace(go.Scattermap(
        mode="lines+markers+text",
        lon=[selected_ac["lon"], future_30_pos[1], future_60_pos[1]],
        lat=[selected_ac["lat"], future_30_pos[0], future_60_pos[0]],
        marker=dict(size=[16, 10, 10], color=["#EF4444", "#F97316", "#A855F7"]),
        line=dict(width=3, color="#EF4444"),
        text=[f"🎯 ✈ {selected_ac['callsign']}", "+30m WX", "+60m WX"],
        textposition="bottom center",
        textfont=dict(size=12, color="#FFFFFF"),
        name="Tracked Flight & +60m Forecast Path",
        hoverinfo="text"
    ))

    map_fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=selected_ac["lat"], lon=selected_ac["lon"]),
            zoom=5.4,
            bounds=dict(west=-179.5, east=179.5, south=-82, north=82)
        ),
        margin=dict(l=0, r=0, t=8, b=0),
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        clickmode="event+select",
        legend=dict(orientation="h", yanchor="bottom", y=0.02, xanchor="left", x=0.01, font=dict(color="#E6F1FF"))
    )

    chart_event = st.plotly_chart(
        map_fig,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key="live_radar_map"
    )

    # Handle direct click on any airplane on the map
    if chart_event and chart_event.get("selection") and chart_event["selection"].get("points"):
        pt = chart_event["selection"]["points"][0]
        if pt.get("curve_number") == 1 and pt.get("point_index") is not None:
            clicked_idx = pt["point_index"]
            if 0 <= clicked_idx < len(live_planes_df):
                clicked_hex = live_planes_df.iloc[clicked_idx]["hex"]
                if clicked_hex != st.session_state.tracked_hex:
                    st.session_state.tracked_hex = clicked_hex
                    st.rerun()

render_live_radar_panel()

if use_live_weather and "ahead_wx_severity" in st.session_state:
    weather = st.session_state.ahead_wx_severity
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
