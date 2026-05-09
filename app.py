import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(page_title="Traffic Dashboard", layout="wide")

# ---------------- CUSTOM STYLE ----------------
st.markdown("""
<style>
`
body {
    background-color:#0f172a;
}

h1, h2, h3 {
    color:#e2e8f0;
}

[data-testid="metric-container"] {
    background-color:#1e293b;
    border-radius:10px;
    padding:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🚦 Smart Traffic Congestion Prediction Dashboard")

# ---------------- LOAD DATA ----------------
data = pd.read_csv("traffic_data.csv")
model = pickle.load(open("traffic_model.pkl","rb"))

# ---------------- SIDEBAR ----------------
st.sidebar.header("Traffic Prediction")

selected_city = st.sidebar.selectbox(
    "Select City",
    data["city"].unique()
)

time = st.sidebar.slider("Time",0,24,10)
weather = st.sidebar.selectbox("Weather",["Clear","Cloudy","Rainy"])
road = st.sidebar.selectbox("Road Type",["City","Highway"])
vehicles = st.sidebar.slider("Vehicle Count",0,200,60)

weather_map = {"Clear":0,"Cloudy":1,"Rainy":2}
road_map = {"City":0,"Highway":1}

input_data = [[time, vehicles]]

# ---------------- ADD INPUT TO DATASET (FOR GRAPH UPDATE) ----------------
city_row = data[data["city"] == selected_city].iloc[0]

new_row = pd.DataFrame({
    "city":[selected_city],
    "time":[time],
    "weather":[weather],
    "road_type":[road],
    "vehicle_count":[vehicles],
    "traffic_level":["Input"],
    "lat":[city_row["lat"]],
    "lon":[city_row["lon"]]
})

display_data = pd.concat([data,new_row],ignore_index=True)

# ---------------- PREDICTION ----------------
if st.sidebar.button("Predict Traffic"):

    pred = model.predict(input_data)[0]
    levels = ["Low","Medium","High"]

    st.subheader("Prediction Result")

    if levels[pred]=="Low":
        st.success("🟢 Low Traffic")
    elif levels[pred]=="Medium":
        st.warning("🟡 Medium Traffic")
    else:
        st.error("🔴 High Traffic")

# ---------------- KPI CARDS ----------------
col1,col2,col3,col4 = st.columns(4)

col1.metric("Total Records",len(display_data))
col2.metric("Max Vehicles",display_data["vehicle_count"].max())
col3.metric("Average Vehicles",round(display_data["vehicle_count"].mean(),2))
col4.metric("Road Types",display_data["road_type"].nunique())

st.divider()

# ---------------- CHARTS ----------------
c1,c2 = st.columns(2)

fig1 = px.histogram(
    display_data,
    x="vehicle_count",
    color="traffic_level",
    title="Vehicle Count Distribution"
)

c1.plotly_chart(fig1,use_container_width=True)

fig2 = px.box(
    display_data,
    x="weather",
    y="vehicle_count",
    color="traffic_level",
    title="Weather vs Traffic"
)

c2.plotly_chart(fig2,use_container_width=True)

c3,c4 = st.columns(2)

fig3 = px.bar(
    display_data,
    x="road_type",
    y="vehicle_count",
    color="traffic_level",
    title="Road Type Traffic"
)

c3.plotly_chart(fig3,use_container_width=True)

fig4 = px.line(
    display_data,
    x="time",
    y="vehicle_count",
    title="Traffic Trend"
)

c4.plotly_chart(fig4,use_container_width=True)

# ---------------- FILTER CITY ----------------
filtered_data = display_data[display_data["city"] == selected_city]

# ---------------- MAP ----------------
st.subheader(f"Traffic Density Map - {selected_city}")

fig_map = px.density_mapbox(
    filtered_data,
    lat="lat",
    lon="lon",
    z="vehicle_count",
    radius=25,
    zoom=11,
    height=450,
    color_continuous_scale="Turbo"
)

fig_map.update_layout(
    mapbox_style="open-street-map",
    margin={"r":0,"t":40,"l":0,"b":0}
)

st.plotly_chart(fig_map, use_container_width=True)

# ---------------- DATASET ----------------
st.subheader("Dataset")

st.dataframe(display_data)