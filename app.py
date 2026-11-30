import streamlit as st
import numpy as np
import pandas as pd
import h3
import folium
from streamlit_folium import st_folium
from sklearn.neighbors import BallTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import DistanceMetric

st.set_page_config(
    page_title="LondonBoroughsDumpWatch | Spatial ML & Dispatch",
    page_icon="🚛",
    layout="wide"
)

st.title("🚛 LondonBoroughsDumpWatch")
st.markdown("**Predictive Spatial Intelligence & Dispatch Route Optimization for London Fly-Tipping Mitigation**")

@st.cache_data
def run_spatial_pipeline(n_incidents=3000, h3_res=8):
    np.random.seed(42)
    lat_min, lat_max = 51.35, 51.65
    lon_min, lon_max = -0.45, 0.25

    lats = np.random.uniform(lat_min, lat_max, n_incidents)
    lons = np.random.uniform(lon_min, lon_max, n_incidents)

    for _ in range(8):
        c_lat = np.random.uniform(lat_min, lat_max)
        c_lon = np.random.uniform(lon_min, lon_max)
        idx = np.random.choice(n_incidents, n_incidents // 6, replace=False)
        lats[idx] = np.random.normal(c_lat, 0.012, len(idx))
        lons[idx] = np.random.normal(c_lon, 0.012, len(idx))

    df_inc = pd.DataFrame({'latitude': lats, 'longitude': lons})
    df_hubs = pd.DataFrame({'lat': np.random.uniform(lat_min, lat_max, 15), 'lon': np.random.uniform(lon_min, lon_max, 15)})
    df_rec = pd.DataFrame({'lat': np.random.uniform(lat_min, lat_max, 6), 'lon': np.random.uniform(lon_min, lon_max, 6)})

    df_inc['h3_index'] = df_inc.apply(lambda r: h3.latlng_to_cell(r['latitude'], r['longitude'], h3_res), axis=1)
    grid = df_inc.groupby('h3_index').size().reset_index(name='incident_count')

    centroids = grid['h3_index'].apply(lambda h: h3.cell_to_latlng(h))
    grid['centroid_lat'], grid['centroid_lon'] = zip(*centroids)

    tree_hubs = BallTree(np.radians(df_hubs[['lat', 'lon']].values), metric='haversine')
    tree_rec = BallTree(np.radians(df_rec[['lat', 'lon']].values), metric='haversine')
    c_rad = np.radians(grid[['centroid_lat', 'centroid_lon']].values)

    grid['dist_to_transit_hub_km'] = tree_hubs.query(c_rad, k=1) * 6371
    grid['dist_to_recycling_km'] = tree_rec.query(c_rad, k=1) * 6371
    grid['footfall_density_idx'] = np.random.uniform(0.1, 1.0, len(grid))
    grid['high_density_housing_pct'] = np.random.uniform(10.0, 95.0, len(grid))
    grid['high_risk_target'] = (grid['incident_count'] > grid['incident_count'].median()).astype(int)

    # Spatial Block Split (Train: West London, Test: East London)
    east_mask = grid['centroid_lon'] >= 0.00
    train_df = grid[~east_mask].copy()
    test_df = grid[east_mask].copy()

    features = ['dist_to_transit_hub_km', 'dist_to_recycling_km', 'footfall_density_idx', 'high_density_housing_pct']
    clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    clf.fit(train_df[features], train_df['high_risk_target'])

    test_df['risk_probability'] = clf.predict_proba(test_df[features])[:, 1]
    return test_df

# Sidebar Controls
st.sidebar.header("⚙️ Dispatch Control Panel")
prob_threshold = st.sidebar.slider("Risk Probability Threshold", min_value=0.30, max_value=0.80, value=0.50, step=0.05)
depot_lat = st.sidebar.number_input("Depot Latitude", value=51.5300, format="%.4f")
depot_lon = st.sidebar.number_input("Depot Longitude", value=0.0800, format="%.4f")

eval_df = run_spatial_pipeline()
eval_df['flagged_hotspot'] = (eval_df['risk_probability'] >= prob_threshold).astype(int)
hotspots = eval_df[eval_df['flagged_hotspot'] == 1].copy().reset_index(drop=True)

# Prescriptive TSP Routing
depot_row = pd.DataFrame([{'h3_index': 'DEPOT_YARD_01', 'centroid_lat': depot_lat, 'centroid_lon': depot_lon}])
nodes = pd.concat([depot_row, hotspots[['h3_index', 'centroid_lat', 'centroid_lon']]], ignore_index=True)

dist_mat = DistanceMetric.get_metric('haversine').pairwise(np.radians(nodes[['centroid_lat', 'centroid_lon']].values)) * 6371
unvisited = set(range(1, len(nodes)))
curr = 0
seq = [curr]
total_km = 0.0

while unvisited:
    nxt = min(unvisited, key=lambda n: dist_mat[curr][n])
    total_km += dist_mat[curr][nxt]
    curr = nxt
    seq.append(curr)
    unvisited.remove(nxt)

total_km += dist_mat[curr]
seq.append(0)

route_df = nodes.iloc[seq].copy().reset_index(drop=True)
route_df['leg_distance_km'] = [0.0] + [dist_mat[seq[i]][seq[i+1]] for i in range(len(seq)-1)]

# KPI Metrics & Interactive Map
col1, col2, col3 = st.columns(3)
col1.metric("Evaluated H3 Grid Cells", len(eval_df))
col2.metric("Flagged High-Risk Zones", len(hotspots))
col3.metric("Optimized Patrol Distance", f"{total_km:.2f} km")

esri_tiles = "https://arcgisonline.com{z}/{y}/{x}"
m = folium.Map(location=[depot_lat, depot_lon], zoom_start=11, tiles=esri_tiles, attr="Tiles &copy; Esri")

if len(hotspots) > 0:
    folium.PolyLine(
        locations=list(zip(route_df['centroid_lat'], route_df['centroid_lon'])),
        color="#2980B9", weight=3.5, opacity=0.85
    ).add_to(m)

for idx, row in route_df.iterrows():
    if idx == len(route_df) - 1:
        continue
    if idx == 0:
        folium.Marker(
            [row['centroid_lat'], row['centroid_lon']],
            popup="DEPOT_YARD_01", icon=folium.Icon(color="black", icon="home", prefix="fa")
        ).add_to(m)
    else:
        folium.Polygon(
            locations=h3.cell_to_boundary(row['h3_index']),
            color="#E74C3C", weight=2, fill=True, fill_color="#F1948A", fill_opacity=0.45
        ).add_to(m)
        folium.Marker(
            [row['centroid_lat'], row['centroid_lon']],
            popup=f"Stop #{idx}: {row['h3_index']} ({row['leg_distance_km']:.2f} km)",
            icon=folium.Icon(color="red", icon="truck", prefix="fa")
        ).add_to(m)

st_folium(m, width=1200, height=500)

st.subheader("📋 Generated Patrol Dispatch Manifest")
st.dataframe(route_df, use_container_width=True)
