import streamlit as st
import pandas as pd
import numpy as np
import requests
import airportsdata
import json
import streamlit.components.v1 as components
from math import radians, sin, cos, sqrt, atan2
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import plotly.express as px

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
    except Exception:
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
    search_clicked = st.form_submit_button(
        "🔍 Search Flight & Live Weather",
        use_container_width=True,
        type="primary"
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
# 6. FLIGHTRADAR24-STYLE GPU RADAR (CUSTOM AIRCRAFT ICONS + SMOOTH MOTION)
# ---------------------------------------------------------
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

@st.cache_data(ttl=45)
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
                    t_code = (a.get("t") or "A320").upper()
                    aircraft_list.append({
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
                    })
            except Exception:
                continue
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
    st.markdown(f"""
    <div class="telemetry-card" style="border-color: #38BDF8;">
        <div class="telemetry-label">🌩️ ACTIVE ROUTE WX • LIVE RADAR</div>
        <div class="telemetry-value" style="color: #38BDF8;">{weather}</div>
        <div class="telemetry-sub">Carrier: <b>{airline_name}</b> • ZERO-FLICKER RADAR</div>
    </div>
    """, unsafe_allow_html=True)

r_col1, r_col2 = st.columns([3.2, 1])
with r_col1:
    st.caption("✈️ **Smooth GPU Radar Active:** Only aircraft icons glide across the map in real time (ATR turboprops, A320/B737 narrowbodies, and B777/A350 widebodies). Click any plane on the map for instant telemetry, or pick it in the box below for +60m weather forecasting.")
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

    planes_json = json.dumps(live_planes_df.to_dict(orient="records"))
    route_json = json.dumps({
        "orig": {"lat": orig_info["lat"], "lon": orig_info["lon"], "iata": orig_info["iata"]},
        "dest": {"lat": dest_info["lat"], "lon": dest_info["lon"], "iata": dest_info["iata"]},
        "selected_hex": selected_ac["hex"],
        "f30": {"lat": future_30_pos[0], "lon": future_30_pos[1]},
        "f60": {"lat": future_60_pos[0], "lon": future_60_pos[1]}
    })

    maplibre_js = "https://" + "unpkg.com" + "/maplibre-gl@4.7.1/dist/maplibre-gl.js"
    maplibre_css = "https://" + "unpkg.com" + "/maplibre-gl@4.7.1/dist/maplibre-gl.css"
    dark_style_url = "https://" + "a.basemaps." + "cartocdn.com" + "/dark_all/{z}/{x}/{y}.png"
    svg_ns = "http://" + "www.w3.org" + "/2000/svg"

leaflet_js = "https://" + "unpkg.com" + "/leaflet@1.9.4/dist/leaflet.js"
    leaflet_css = "https://" + "unpkg.com" + "/leaflet@1.9.4/dist/leaflet.css"
    tile_url = "https://" + "{s}.basemaps." + "cartocdn.com" + "/dark_all/{z}/{x}/{y}{r}.png"
    svg_ns = "http://" + "www.w3.org" + "/2000/svg"

    radar_html = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <link rel="stylesheet" href="__LEAFLET_CSS__" />
      <script src="__LEAFLET_JS__"></script>
      <style>
        body { margin: 0; padding: 0; background: #060D1A; font-family: sans-serif; }
        #map { width: 100%; height: 420px; border-radius: 10px; border: 1px solid rgba(0, 212, 255, 0.35); background: #081224; }
        .leaflet-popup-content-wrapper {
          background: rgba(8, 18, 36, 0.96);
          color: #F8FAFC;
          border: 1px solid #FACC15;
          border-radius: 8px;
          box-shadow: 0 4px 16px rgba(0,0,0,0.65);
        }
        .leaflet-popup-tip { background: #FACC15; }
        .plane-label {
          color: #FEF08A;
          font-size: 10px;
          font-weight: 700;
          text-shadow: 1px 1px 2px #000, -1px -1px 2px #000;
          white-space: nowrap;
          text-align: center;
          margin-top: -4px;
        }
        .legend-bar {
          position: absolute; bottom: 10px; left: 10px; z-index: 1000;
          background: rgba(8, 18, 36, 0.9); color: #E6F1FF;
          padding: 6px 12px; border-radius: 6px; font-size: 11px;
          border: 1px solid rgba(56, 189, 248, 0.35);
        }
      </style>
    </head>
    <body>
      <div id="map"></div>
      <div class="legend-bar">
        🟡 <b>ATR / A320 / B777</b> Live Silhouettes &nbsp;|&nbsp; 🔴 <b>Selected Flight +60m WX Track</b> &nbsp;|&nbsp; Click any plane for details
      </div>
      <script>
        const planes = __PLANES_JSON__;
        const routeData = __ROUTE_JSON__;

        const selPlane = planes.find(p => p.hex === routeData.selected_hex) || planes[0];

        const map = L.map("map", {
          center: [selPlane.lat, selPlane.lon],
          zoom: 5,
          worldCopyJump: false,
          maxBounds: [[-85, -180], [85, 180]],
          maxBoundsViscosity: 1.0
        });

        L.tileLayer("__TILE_URL__", {
          subdomains: "abcd",
          maxZoom: 18,
          noWrap: true,
          attribution: "&copy; OpenStreetMap &copy; CARTO"
        }).addTo(map);

        // Airport Corridor Line & Endpoints
        L.polyline(
          [[routeData.orig.lat, routeData.orig.lon], [routeData.dest.lat, routeData.dest.lon]],
          { color: "#00D4FF", weight: 2, dashArray: "6, 6", opacity: 0.7 }
        ).addTo(map);

        L.circleMarker([routeData.orig.lat, routeData.orig.lon], {
          radius: 7, color: "#00D4FF", fillColor: "#00D4FF", fillOpacity: 0.9
        }).bindPopup("<b>DEP: " + routeData.orig.iata + "</b>").addTo(map);

        L.circleMarker([routeData.dest.lat, routeData.dest.lon], {
          radius: 7, color: "#38BDF8", fillColor: "#38BDF8", fillOpacity: 0.9
        }).bindPopup("<b>ARR: " + routeData.dest.iata + "</b>").addTo(map);

        // Selected Flight +30m / +60m Projected Weather Path
        L.polyline(
          [[selPlane.lat, selPlane.lon], [routeData.f30.lat, routeData.f30.lon], [routeData.f60.lat, routeData.f60.lon]],
          { color: "#EF4444", weight: 3 }
        ).addTo(map);

        L.circleMarker([routeData.f30.lat, routeData.f30.lon], {
          radius: 5, color: "#F97316", fillColor: "#F97316", fillOpacity: 0.9
        }).bindTooltip("+30m Ahead WX", { permanent: true, direction: "right" }).addTo(map);

        L.circleMarker([routeData.f60.lat, routeData.f60.lon], {
          radius: 5, color: "#A855F7", fillColor: "#A855F7", fillOpacity: 0.9
        }).bindTooltip("+60m Ahead WX", { permanent: true, direction: "right" }).addTo(map);

        function getAircraftSvg(type, color, heading) {
          let shape = "";
          if (type === "atr") {
            shape = '<rect x="29" y="8" width="6" height="46" rx="3"/><polygon points="4,27 60,27 58,33 6,33"/><rect x="17" y="21" width="4" height="10" rx="1"/><rect x="43" y="21" width="4" height="10" rx="1"/><line x1="13" y1="20" x2="25" y2="20" stroke="#FFFFFF" stroke-width="2.5"/><line x1="39" y1="20" x2="51" y2="20" stroke="#FFFFFF" stroke-width="2.5"/><polygon points="21,50 43,50 41,54 23,54"/>';
          } else if (type === "widebody" || type === "heavy4") {
            shape = '<path d="M32 4 C36 4 37 13 37 23 L61 38 L61 44 L37 36 L37 50 L48 57 L48 61 L32 56 L16 61 L16 57 L27 50 L27 36 L3 44 L3 38 L27 23 C27 13 28 4 32 4 Z"/>';
          } else {
            shape = '<path d="M32 6 C35 6 36 14 36 24 L58 37 L58 42 L36 35 L36 49 L45 55 L45 59 L32 55 L19 59 L19 55 L28 49 L28 35 L6 42 L6 37 L28 24 C28 14 29 6 32 6 Z"/>';
          }
          const size = (type === "widebody" || type === "heavy4") ? 34 : 28;
          return '<svg xmlns="__SVG_NS__" width="' + size + '" height="' + size + '" viewBox="0 0 64 64" style="transform: rotate(' + heading + 'deg); display:block; margin:auto;">' +
                 '<g fill="' + color + '" stroke="#060D1A" stroke-width="2">' + shape + '</g></svg>';
        }

        const markers = {};

        planes.forEach(p => {
          const isSel = p.hex === routeData.selected_hex;
          const color = isSel ? "#EF4444" : "#FACC15";
          const iconHtml =
            '<div>' +
              getAircraftSvg(p.icon_type, color, p.heading) +
              '<div class="plane-label" style="color:' + (isSel ? "#FFFFFF" : "#FEF08A") + ';">' + p.callsign + ' (' + p.type_code + ')</div>' +
            '</div>';

          const customIcon = L.divIcon({
            html: iconHtml,
            className: "",
            iconSize: [70, 44],
            iconAnchor: [35, 16]
          });

          const popupHtml =
            '<div style="font-size:13px;font-weight:bold;color:#FACC15;">✈️ ' + p.callsign + ' (' + p.type_code + ')</div>' +
            '<div><b>Registration:</b> ' + p.reg + ' | <b>Hex:</b> ' + p.hex + '</div>' +
            '<div><b>Altitude:</b> ' + Number(p.alt_ft).toLocaleString() + ' ft</div>' +
            '<div><b>Ground Speed:</b> ' + p.speed_kts + ' kts | <b>Hdg:</b> ' + p.heading + '°</div>' +
            '<div style="margin-top:5px;color:#38BDF8;font-size:11px;">Select <b>' + p.callsign + '</b> in the box below for +60m Weather Impact</div>';

          const m = L.marker([p.lat, p.lon], { icon: customIcon, zIndexOffset: isSel ? 1000 : 100 })
            .bindPopup(popupHtml)
            .addTo(map);

          if (isSel) m.openPopup();
          markers[p.hex] = m;
        });

        // Smoothly glide ONLY the aircraft markers every 1 second without reloading the map!
        setInterval(() => {
          planes.forEach(p => {
            if (p.speed_kts > 0 && markers[p.hex]) {
              const distKm = (p.speed_kts * 1.852) / 3600.0;
              const brng = p.heading * Math.PI / 180;
              const lat1 = p.lat * Math.PI / 180;
              const lon1 = p.lon * Math.PI / 180;
              const R = 6371.0;
              const lat2 = Math.asin(Math.sin(lat1)*Math.cos(distKm/R) + Math.cos(lat1)*Math.sin(distKm/R)*Math.cos(brng));
              const lon2 = lon1 + Math.atan2(Math.sin(brng)*Math.sin(distKm/R)*Math.cos(lat1), Math.cos(distKm/R) - Math.sin(lat1)*Math.sin(lat2));
              p.lat = lat2 * 180 / Math.PI;
              p.lon = lon2 * 180 / Math.PI;
              markers[p.hex].setLatLng([p.lat, p.lon]);
            }
          });
        }, 1000);
      </script>
    </body>
    </html>
    """

    radar_html = (
        radar_html
        .replace("__LEAFLET_JS__", leaflet_js)
        .replace("__LEAFLET_CSS__", leaflet_css)
        .replace("__TILE_URL__", tile_url)
        .replace("__SVG_NS__", svg_ns)
        .replace("__PLANES_JSON__", planes_json)
        .replace("__ROUTE_JSON__", route_json)
    )

    components.html(radar_html, height=430)
