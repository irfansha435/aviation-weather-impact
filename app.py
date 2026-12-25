import html
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from math import radians, sin, cos, sqrt, atan2

import airportsdata
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
ADSB_ENDPOINTS = ("https://api.adsb.lol/v2/point", "https://api.adsb.one/v2/point")
LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
TILE_URL = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
SVG_NS = "http://www.w3.org/2000/svg"

esc = html.escape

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
    .stApp {
        background: radial-gradient(circle at top right, #0D1F3C 0%, #060D1A 60%, #040811 100%);
        color: #E6F1FF;
    }
    section[data-testid="stSidebar"] {
        background-color: #081224;
        border-right: 1px solid rgba(0, 212, 255, 0.25);
    }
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
        if info.get("iata") and info.get("lat") is not None and info.get("lon") is not None:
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
    a = min(1.0, max(0.0, a))
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return int(round(R * c))

def _standby_weather():
    return {
        "temp": 27.0, "precip": 0.0, "wind": 12.0,
        "visibility": 8000.0, "code": 0, "status": "STANDBY METEO"
    }

@st.cache_data(ttl=300)
def _fetch_open_meteo(lat, lon):
    # Exceptions propagate here and are NOT cached by Streamlit.
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,precipitation,weather_code,wind_speed_10m,cloud_cover"
    }
    res = requests.get(OPEN_METEO_URL, params=params, timeout=10)
    res.raise_for_status()
    current = res.json()["current"]

    def num(key, default):
        value = current.get(key)
        return default if value is None else float(value)

    precip = num("precipitation", 0.0)
    clouds = num("cloud_cover", 20.0)
    est_vis = 800.0 if precip > 5.0 else (2800.0 if precip > 1.0 else (6000.0 if clouds > 85 else 10000.0))
    return {
        "temp": num("temperature_2m", 26.0),
        "precip": precip,
        "wind": num("wind_speed_10m", 10.0),
        "visibility": est_vis,
        "code": int(num("weather_code", 0)),
        "status": "LIVE METEO FEED"
    }

def fetch_live_airport_weather(lat, lon):
    try:
        return _fetch_open_meteo(lat, lon)
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("Open-Meteo lookup failed for %s,%s: %s", lat, lon, exc)
        return _standby_weather()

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
    rng = np.random.default_rng(42)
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
        "haul_type": rng.choice(haul_types, n_samples),
        "aircraft": rng.choice(aircrafts, n_samples),
        "weather": rng.choice(weathers, n_samples, p=[0.45, 0.25, 0.20, 0.10]),
        "time_of_day": rng.choice(times, n_samples),
        "passengers": rng.integers(50, 350, n_samples)
    })

    base_impact = rng.normal(10, 6, n_samples)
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

    noise = rng.normal(0, 18, n_samples)
    disruption_mins = np.clip(base_impact + weather_impact + time_impact + haul_impact + noise, 0, 480)
    high_risk = (disruption_mins >= 30).astype(int)

    X = pd.get_dummies(data[["haul_type", "aircraft", "weather", "time_of_day", "passengers"]])

    clf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X, high_risk)
    reg = RandomForestRegressor(n_estimators=80, random_state=42).fit(X, disruption_mins)

    return clf, reg, X.columns.tolist()

clf_model, reg_model, feature_cols = train_ai_models()

# ---------------------------------------------------------
# 5. CLEAN SIDEBAR FLIGHT SEARCH CONSOLE (AIRLINE, DEP, ARR + SEARCH)
# ---------------------------------------------------------
st.sidebar.markdown("### 🔍 FLIGHT SEARCH CONSOLE")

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
    "Air Canada (AC)", "Qantas (QF)", "Ethiopian Airlines (ET)", "Kenya Airways (KQ)"
])

with st.sidebar.form(key="flight_search_form"):
    airline_name = st.selectbox(
        "Airline Carrier",
        AIRLINES_LIST,
        index=AIRLINES_LIST.index("IndiGo (6E)")
    )
    orig_label = st.selectbox(
        "Departure Airport (DEP)",
        AIRPORT_LABELS,
        index=default_orig
    )
    dest_label = st.selectbox(
        "Arrival Airport (ARR)",
        AIRPORT_LABELS,
        index=default_dest
    )
    st.form_submit_button(
        "🔍 Search Flight & Live Weather",
        use_container_width=True,
        type="primary"
    )

orig_info = GLOBAL_AIRPORTS[orig_label]
dest_info = GLOBAL_AIRPORTS[dest_label]

if orig_label == dest_label:
    st.sidebar.error("Departure and arrival airports must be different.")
    st.stop()

distance_km = calculate_distance_km(
    orig_info["lat"], orig_info["lon"],
    dest_info["lat"], dest_info["lon"]
)
is_international = orig_info["country"] != dest_info["country"]

if distance_km < 1500:
    haul_type = "Short-Haul (<1,500 km)"
    aircraft = "Airbus A320"
    passengers = 168
elif distance_km <= 4000:
    haul_type = "Medium-Haul (1,500–4,000 km)"
    aircraft = "Boeing 737"
    passengers = 180
else:
    haul_type = "Long-Haul (>4,000 km)"
    aircraft = "Boeing 777"
    passengers = 310

time_of_day = "Morning Peak"
use_live_weather = True

orig_weather = fetch_live_airport_weather(orig_info["lat"], orig_info["lon"])
dest_weather = fetch_live_airport_weather(dest_info["lat"], dest_info["lon"])
weather = classify_weather_severity(orig_weather, dest_weather)

# ---------------------------------------------------------
# 6. FLIGHTRADAR24-STYLE LEAFLET RADAR (ATR / A320 / B777 ICONS)
# ---------------------------------------------------------
def script_safe_json(obj):
    """JSON that is safe to embed inside an HTML <script> block."""
    return (json.dumps(obj)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026"))

def project_future_position(lat, lon, speed_kts, heading_deg, minutes_ahead):
    if speed_kts <= 0 or minutes_ahead <= 0:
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

def classify_airframe_icon(type_code):
    t = (type_code or "").upper().strip()
    if any(t.startswith(p) for p in ["AT4", "AT7", "DH8", "DHC", "SF3", "E120", "B190", "C208", "PC12"]):
        return "atr"
    elif any(t.startswith(p) for p in ["A38", "B74"]):
        return "heavy4"
    elif any(t.startswith(p) for p in ["B77", "B78", "A35", "A33", "A34", "B76"]):
        return "widebody"
    elif any(t.startswith(p) for p in ["H60", "EC", "AS3", "B06", "B40", "R44", "S76", "AW1"]):
        return "heli"
    else:
        return "a320"

def _query_adsb_point(base_ep, qlat, qlon):
    url = f"{base_ep}/{qlat:.4f}/{qlon:.4f}/250"
    try:
        res = requests.get(url, timeout=6)
        res.raise_for_status()
        return res.json().get("ac") or []
    except (requests.RequestException, ValueError) as exc:
        logger.warning("ADS-B query failed for %s: %s", url, exc)
        return []

@st.cache_data(ttl=45)
def fetch_live_aircraft_adsb(lat1, lon1, lat2, lon2):
    mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    query_points = [(lat1, lon1), (mid_lat, mid_lon), (lat2, lon2)]

    for base_ep in ADSB_ENDPOINTS:
        with ThreadPoolExecutor(max_workers=len(query_points)) as pool:
            batches = list(pool.map(
                lambda q: _query_adsb_point(base_ep, q[0], q[1]), query_points
            ))

        seen_hex = set()
        aircraft_list = []
        for ac_data in batches:
            for a in ac_data:
                try:
                    hex_id = a.get("hex")
                    lat = a.get("lat")
                    lon = a.get("lon")
                    alt = a.get("alt_baro")
                    if not hex_id or hex_id in seen_hex or lat is None or lon is None:
                        continue
                    if alt == "ground" or alt is None:
                        continue
                    callsign = (a.get("flight") or "").strip() or hex_id.upper()
                    t_code = (a.get("t") or "A320").upper()
                    record = {
                        "hex": hex_id.upper(),
                        "callsign": callsign,
                        "reg": a.get("r") or "N/A",
                        "type_code": t_code,
                        "icon_type": classify_airframe_icon(t_code),
                        "lat": float(lat),
                        "lon": float(lon),
                        "alt_ft": int(float(alt)),
                        "speed_kts": int(round(float(a.get("gs") or 0))),
                        "heading": int(round(float(a.get("track") or 0)))
                    }
                except (AttributeError, TypeError, ValueError):
                    continue
                seen_hex.add(hex_id)
                aircraft_list.append(record)

        if aircraft_list:
            return pd.DataFrame(aircraft_list[:75]), "LIVE ADS-B RADAR"

    return pd.DataFrame(), "RADAR STANDBY"

if "tracked_hex" not in st.session_state:
    st.session_state.tracked_hex = None

sector_type = "INTERNATIONAL SECTOR" if is_international else "DOMESTIC SECTOR"
st.markdown(
    f"#### 📡 FLIGHT PLAN, LIVE ADS-B RADAR & METAR TELEMETRY: `{orig_info['iata']}` ➔ `{dest_info['iata']}` "
    f"• `{distance_km:,} KM` • `{sector_type}`"
)

t_col1, t_col2, t_col3 = st.columns([1, 1, 1.1])

with t_col1:
    st.markdown(f"""
    <div class="telemetry-card">
        <div class="telemetry-label">🛫 DEPARTURE ({esc(orig_info['iata'])}) — {esc(orig_weather['status'])}</div>
        <div class="telemetry-value">{esc(orig_info['city'])}, {esc(orig_info['country'])}</div>
        <div class="telemetry-sub">
            🌡️ {orig_weather['temp']}°C &nbsp;|&nbsp; 💨 {orig_weather['wind']} km/h &nbsp;|&nbsp;
            🌧️ {orig_weather['precip']} mm &nbsp;|&nbsp; 👁️ {orig_weather['visibility']/1000:.1f} km VIS
        </div>
    </div>
    """, unsafe_allow_html=True)

with t_col2:
    st.markdown(f"""
    <div class="telemetry-card">
        <div class="telemetry-label">🛬 ARRIVAL ({esc(dest_info['iata'])}) — {esc(dest_weather['status'])}</div>
        <div class="telemetry-value">{esc(dest_info['city'])}, {esc(dest_info['country'])}</div>
        <div class="telemetry-sub">
            🌡️ {dest_weather['temp']}°C &nbsp;|&nbsp; 💨 {dest_weather['wind']} km/h &nbsp;|&nbsp;
            🌧️ {dest_weather['precip']} mm &nbsp;|&nbsp; 👁️ {dest_weather['visibility']/1000:.1f} km VIS
        </div>
    </div>
    """, unsafe_allow_html=True)

with t_col3:
    st.markdown(f"""
    <div class="telemetry-card" style="border-color: #38BDF8;">
        <div class="telemetry-label">🌩️ ACTIVE ROUTE WX • LIVE RADAR</div>
        <div class="telemetry-value" style="color: #38BDF8;">{esc(weather)}</div>
        <div class="telemetry-sub">Carrier: <b>{esc(airline_name)}</b> • ZERO-FLICKER RADAR</div>
    </div>
    """, unsafe_allow_html=True)

r_col1, r_col2 = st.columns([3.2, 1])
with r_col1:
    st.caption("✈️ **Smooth Live Radar:** Only aircraft silhouettes glide across the map in real time (ATR turboprops, A320/B737 narrowbodies, and B777/A350 widebodies). Click any plane on the map for instant telemetry, or pick it in the box below for +60m weather forecasting.")
with r_col2:
    if st.button("🔄 Sync Live ADS-B Feed", use_container_width=True):
        fetch_live_aircraft_adsb.clear()
        st.rerun()

live_planes_df, radar_status = fetch_live_aircraft_adsb(
    orig_info["lat"], orig_info["lon"], dest_info["lat"], dest_info["lon"]
)

if not live_planes_df.empty:
    hex_list = live_planes_df["hex"].tolist()
    if st.session_state.tracked_hex not in hex_list:
        st.session_state.tracked_hex = hex_list[0]

    selected_ac = live_planes_df[live_planes_df["hex"] == st.session_state.tracked_hex].iloc[0]

    future_30_pos = project_future_position(
        selected_ac["lat"], selected_ac["lon"], selected_ac["speed_kts"], selected_ac["heading"], 30
    )
    future_60_pos = project_future_position(
        selected_ac["lat"], selected_ac["lon"], selected_ac["speed_kts"], selected_ac["heading"], 60
    )

    planes_json = script_safe_json(live_planes_df.to_dict(orient="records"))
    route_json = script_safe_json({
        "orig": {"lat": orig_info["lat"], "lon": orig_info["lon"], "iata": orig_info["iata"]},
        "dest": {"lat": dest_info["lat"], "lon": dest_info["lon"], "iata": dest_info["iata"]},
        "selected_hex": selected_ac["hex"],
        "f30": {"lat": future_30_pos[0], "lon": future_30_pos[1]},
        "f60": {"lat": future_60_pos[0], "lon": future_60_pos[1]}
    })

# ============================================================
# >>> INPUT ENDS HERE. Append the remainder of your file below,
# >>> starting with: radar_html = """
# >>> Use LEAFLET_JS, LEAFLET_CSS, TILE_URL, SVG_NS (now module-level
# >>> constants) and planes_json / route_json as defined above.
# ============================================================
