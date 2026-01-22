import streamlit as st
import requests
import pandas as pd
import json
import pydeck as pdk
from pyproj import Transformer
from datetime import date as ddate
from typing import Any, Dict, List, Optional, Tuple

# =====================
# CONFIG
# =====================
API_AGG = "https://eijx49zrpj.execute-api.eu-west-3.amazonaws.com/prod/aggregated"
API_HOURLY = None  # si tu crées /hourly mets l’URL ici
DEFAULT_LIMIT = 200

REF_GEOJSON = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/referentiel-comptages-routiers/exports/geojson"

st.set_page_config(page_title="CityFlow – Dashboard + Map", layout="wide")
st.title("🚦 CityFlow – Dashboard trafic + 🗺️ Carte (style Mon-Trafic)")

# =====================
# HELPERS API
# =====================
def _rows_from_api_json(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("body"), str):
        try:
            return json.loads(data["body"])
        except Exception:
            return []
    return []

def _try_fetch_json(url: str, params: dict, timeout: int = 20) -> Tuple[Optional[dict], Optional[str]]:
    try:
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            return data, None
        return {"items": data}, None
    except Exception as e:
        return None, str(e)

@st.cache_data(ttl=60)
def fetch_all_with_pagination(url: str, params: dict) -> Tuple[pd.DataFrame, Optional[str]]:
    all_items: List[Dict[str, Any]] = []
    p = dict(params)

    while True:
        data, err = _try_fetch_json(url, p, timeout=20)
        if err:
            return pd.DataFrame(), err

        all_items.extend(_rows_from_api_json(data))

        next_token = data.get("nextToken") if isinstance(data, dict) else None
        if not next_token:
            break
        p["nextToken"] = next_token

    df = pd.DataFrame(all_items)
    if not df.empty and "arc_id" in df.columns:
        df["arc_id"] = df["arc_id"].astype(str)
    return df, None

def fetch_aggregated(day_str: str, limit: int, use_hour: bool, hour: int) -> Tuple[pd.DataFrame, str]:
    base_params = {"date": day_str, "limit": limit}

    if not use_hour:
        df, err = fetch_all_with_pagination(API_AGG, base_params)
        return df, "" if err is None else err

    # try same endpoint with hour param
    for hour_param in ["hour", "heure"]:
        params = dict(base_params)
        params[hour_param] = hour
        df, err = fetch_all_with_pagination(API_AGG, params)
        if err is None and not df.empty:
            return df, ""

    # try hourly endpoint if provided
    if API_HOURLY:
        params = dict(base_params)
        params["hour"] = hour
        df, err = fetch_all_with_pagination(API_HOURLY, params)
        return df, "" if err is None else err

    return pd.DataFrame(), (
        "Filtre heure demandé mais l’API ne renvoie pas de données hourly. "
        "Ajoute un paramètre hour/heure à /aggregated ou crée /hourly."
    )

# =====================
# HELPERS GEO
# =====================
def _flatten_coords(coords) -> List[List[List[float]]]:
    if not coords:
        return []
    # LineString
    if (
        isinstance(coords, list)
        and len(coords) > 0
        and isinstance(coords[0], list)
        and len(coords[0]) == 2
        and isinstance(coords[0][0], (int, float))
    ):
        return [coords]
    # MultiLineString
    parts = []
    if isinstance(coords, list):
        for part in coords:
            if (
                isinstance(part, list)
                and len(part) > 0
                and isinstance(part[0], list)
                and len(part[0]) == 2
                and isinstance(part[0][0], (int, float))
            ):
                parts.append(part)
    return parts

def _need_lambert_transform(x: float, y: float) -> bool:
    return abs(x) > 1000 or abs(y) > 1000

@st.cache_data(ttl=24 * 3600)
def load_arc_paths_wgs84() -> pd.DataFrame:
    transformer = Transformer.from_crs(2154, 4326, always_xy=True)

    r = requests.get(REF_GEOJSON, timeout=60)
    r.raise_for_status()
    geo = r.json()

    rows = []
    for feat in geo.get("features", []):
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry", {}) or {}

        arc = props.get("iu_ac")
        coords = geom.get("coordinates")
        if arc is None or coords is None:
            continue

        parts = _flatten_coords(coords)
        if not parts:
            continue

        x0, y0 = parts[0][0]
        do_transform = _need_lambert_transform(float(x0), float(y0))

        paths = []
        for part in parts:
            path = []
            for x, y in part:
                x = float(x); y = float(y)
                if do_transform:
                    lon, lat = transformer.transform(x, y)
                else:
                    lon, lat = x, y
                path.append([float(lon), float(lat)])
            if len(path) >= 2:
                paths.append(path)

        if paths:
            rows.append({"arc_id": str(arc), "paths": paths})

    return pd.DataFrame(rows).drop_duplicates("arc_id")

# =====================
# COLORS / LEGEND
# =====================
RED = [220, 0, 0]
ORANGE = [255, 165, 0]
GREEN = [0, 200, 0]
GREY = [140, 140, 140]

def classify_color(value: float, mode: str, red_thr: float, orange_thr: float) -> List[int]:
    if pd.isna(value):
        return GREY
    if mode == "vitesse_moyenne":
        if value <= red_thr:
            return RED
        if value <= orange_thr:
            return ORANGE
        return GREEN
    # heures_congestion, debit: higher worse
    if value >= red_thr:
        return RED
    if value >= orange_thr:
        return ORANGE
    return GREEN

def add_traffic_class(df: pd.DataFrame, mode: str, red_thr: float, orange_thr: float) -> pd.DataFrame:
    out = df.copy()
    out["traffic_color"] = out[mode].apply(lambda v: classify_color(v, mode, red_thr, orange_thr))
    def label(c):
        if c == RED: return "Rouge"
        if c == ORANGE: return "Orange"
        if c == GREEN: return "Vert"
        return "Sans donnée"
    out["traffic_level"] = out["traffic_color"].apply(label)
    return out

def legend_text(mode: str, red_thr: float, orange_thr: float) -> str:
    if mode == "vitesse_moyenne":
        return f"🟥 vitesse ≤ {red_thr} • 🟧 vitesse ≤ {orange_thr} • 🟩 vitesse > {orange_thr}"
    if mode == "heures_congestion":
        return f"🟥 heures ≥ {red_thr} • 🟧 heures ≥ {orange_thr} • 🟩 heures < {orange_thr}"
    return f"🟥 débit ≥ {red_thr} • 🟧 débit ≥ {orange_thr} • 🟩 débit < {orange_thr}"

# =====================
# UI
# =====================
with st.sidebar:
    st.header("Filtres")
    chosen_day = st.date_input("Date", value=ddate(2026, 1, 20))
    limit = st.number_input("Limit API (page)", 50, 500, DEFAULT_LIMIT, 50)

    st.divider()
    use_hour = st.checkbox("Filtrer par heure (si API hourly)", value=False)
    hour = st.slider("Heure", 0, 23, 8)

    st.divider()
    mode = st.selectbox(
        "Couleur selon",
        ["vitesse_moyenne", "heures_congestion", "debit_moyen_horaire"],
        index=0,
    )

    if mode == "vitesse_moyenne":
        red_thr = st.slider("Rouge si vitesse ≤", 0, 60, 10)
        orange_thr = st.slider("Orange si vitesse ≤", 0, 80, 25)
        mode_help = "Plus la vitesse est basse, plus c’est congestionné."
    elif mode == "heures_congestion":
        red_thr = st.slider("Rouge si heures_congestion ≥", 0, 24, 3)
        orange_thr = st.slider("Orange si heures_congestion ≥", 0, 24, 1)
        mode_help = "Plus il y a d’heures congestionnées, pire c’est."
    else:
        red_thr = st.slider("Rouge si débit ≥", 0, 3000, 1200)
        orange_thr = st.slider("Orange si débit ≥", 0, 3000, 800)
        mode_help = "Heuristique : plus le débit est haut, plus c’est chargé."

    st.divider()
    traffic_filter = st.multiselect(
        "Afficher seulement",
        ["Rouge", "Orange", "Vert", "Sans donnée"],
        default=["Rouge", "Orange", "Vert", "Sans donnée"],
    )

    show_table = st.checkbox("Afficher table complète", value=True)
    debug = st.checkbox("Debug géo", value=False)

if not st.button("📥 Charger + Afficher", type="primary"):
    st.info("Clique sur **📥 Charger + Afficher**.")
    st.stop()

# =====================
# LOAD API
# =====================
with st.spinner("Chargement API…"):
    df, err = fetch_aggregated(chosen_day.isoformat(), int(limit), use_hour, int(hour))

if err and df.empty:
    st.error(err)
    st.stop()
elif err:
    st.warning(err)

if df.empty:
    st.warning("Aucune donnée retournée.")
    st.stop()

# numeric casting
for c in ["debit_moyen_horaire", "total_vehicules", "nb_mesures", "vitesse_moyenne", "heures_congestion", "heure_pic"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

if mode not in df.columns:
    st.error(f"Ta réponse API ne contient pas '{mode}'.")
    st.stop()

df = add_traffic_class(df, mode, float(red_thr), float(orange_thr))

# filter by traffic level
df_vis = df[df["traffic_level"].isin(traffic_filter)].copy()

# =====================
# KPIs + LEGEND
# =====================
st.subheader("Légende & résumé")
st.info(f"{mode_help}\n\n**Seuils :** {legend_text(mode, float(red_thr), float(orange_thr))}")

counts = df["traffic_level"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("🟥 Rouges", int(counts.get("Rouge", 0)))
c2.metric("🟧 Oranges", int(counts.get("Orange", 0)))
c3.metric("🟩 Verts", int(counts.get("Vert", 0)))
c4.metric("⬜ Sans donnée", int(counts.get("Sans donnée", 0)))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Arcs", f"{len(df):,}".replace(",", " "))
if "total_vehicules" in df.columns:
    k2.metric("Total véhicules", f"{df['total_vehicules'].sum():,.0f}".replace(",", " "))
if "vitesse_moyenne" in df.columns:
    k3.metric("Vitesse moyenne", f"{df['vitesse_moyenne'].mean():.2f}")
if "debit_moyen_horaire" in df.columns:
    k4.metric("Débit moyen horaire", f"{df['debit_moyen_horaire'].mean():.2f}")

# =====================
# MAP (LINE LAYER)
# =====================
with st.spinner("Chargement référentiel arcs + merge géométrie…"):
    arcs = load_arc_paths_wgs84()

dfm = df_vis.merge(arcs, on="arc_id", how="left").dropna(subset=["paths"]).copy()
if dfm.empty:
    st.warning("Aucune géométrie après merge (ou filtres trop stricts).")
else:
    # Expand to one row per path for PathLayer
    rows = []
    for _, r in dfm.iterrows():
        for path in r["paths"]:
            rows.append({
                "arc_id": r.get("arc_id"),
                "libelle": r.get("libelle"),
                "metric": r.get(mode),
                "path": path,
                "color": r.get("traffic_color"),
                "traffic_level": r.get("traffic_level"),
            })
    lines = pd.DataFrame(rows)

    # Center view on first feature
    center_lon, center_lat = 2.3522, 48.8566
    try:
        p0 = lines.iloc[0]["path"][0]
        center_lon, center_lat = float(p0[0]), float(p0[1])
    except Exception:
        pass

    if debug:
        sample = lines["path"].head(30).tolist()
        lons, lats = [], []
        for path in sample:
            for lon, lat in path[:20]:
                lons.append(lon); lats.append(lat)
        if lons and lats:
            st.write("DEBUG lon min/max:", min(lons), max(lons))
            st.write("DEBUG lat min/max:", min(lats), max(lats))

    view = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=12, pitch=0)
    layer = pdk.Layer(
        "PathLayer",
        data=lines,
        get_path="path",
        get_color="color",
        width_scale=25,
        width_min_pixels=3,
        pickable=True,
    )
    st.subheader("🗺️ Carte")
    if use_hour:
        st.caption(f"Filtre heure demandé: {hour:02d}h (si support API).")
    else:
        st.caption("Vue journée (agrégée).")

    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view,
            tooltip={"text": "arc_id: {arc_id}\nlibelle: {libelle}\n"
                             f"{mode}: {{metric}}\nlevel: {{traffic_level}}"},
        ),
        use_container_width=True,
    )

# =====================
# EXTRA VIZ
# =====================
st.subheader("📊 Visualisations")

colA, colB = st.columns(2)

with colA:
    st.write("Top 10 (pire trafic selon l’indicateur)")
    # pour vitesse: plus bas = pire ; sinon plus haut = pire
    if mode == "vitesse_moyenne":
        top_bad = df.sort_values(mode, ascending=True).head(10)
    else:
        top_bad = df.sort_values(mode, ascending=False).head(10)
    cols_show = [c for c in ["libelle", "arc_id", mode, "total_vehicules", "heure_pic", "traffic_level"] if c in top_bad.columns]
    st.dataframe(top_bad[cols_show], use_container_width=True)

with colB:
    st.write("Répartition des niveaux (Rouge/Orange/Vert)")
    st.bar_chart(df["traffic_level"].value_counts())

colC, colD = st.columns(2)

with colC:
    st.write(f"Histogramme {mode}")
    # bucket simple: arrondir / bin
    series = df[mode].dropna()
    if not series.empty:
        binned = series.round(0).value_counts().sort_index()
        st.bar_chart(binned)
    else:
        st.info("Pas de valeurs pour cet indicateur.")

with colD:
    st.write("Scatter débit vs vitesse (si colonnes dispo)")
    if "debit_moyen_horaire" in df.columns and "vitesse_moyenne" in df.columns:
        scat = df[["debit_moyen_horaire", "vitesse_moyenne", "traffic_level"]].dropna()
        st.scatter_chart(scat, x="debit_moyen_horaire", y="vitesse_moyenne")
    else:
        st.info("Il manque debit_moyen_horaire ou vitesse_moyenne.")

# =====================
# TABLE + EXPORT
# =====================
if show_table:
    st.subheader("📋 Table (filtrée)")
    st.dataframe(df_vis, use_container_width=True)

csv = df_vis.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Télécharger CSV (filtré)", data=csv, file_name=f"cityflow_{chosen_day.isoformat()}.csv", mime="text/csv")

st.caption("Tes données API = métriques & couleurs. Référentiel public = géométrie des arcs.")
