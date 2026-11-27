import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="BMW Fuel Type Predictor", page_icon="🚘", layout="wide")

st.markdown("""
<style>
:root { --bmw-blue:#1685d5; --bmw-cyan:#43b8e8; }
.stApp { background: linear-gradient(135deg,#0b1016 0%,#101820 55%,#0b1118 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0c141d,#101820); border-right:1px solid #243647; }
h1,h2,h3 { letter-spacing: .3px; }
h1 { color:#f5f8fb; }
div[data-testid="stMetric"] { background:rgba(22,133,213,.10); border:1px solid rgba(67,184,232,.22); padding:14px; border-radius:14px; }
div[data-testid="stTabs"] button { font-weight:600; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#1678c8,#27a7df); border:0; color:white; border-radius:12px; min-height:3rem; font-weight:700; }
div.stButton > button[kind="primary"]:hover { border:1px solid #8bd7ff; color:white; }
div[data-testid="stAlert"] { border-radius:14px; }
div[data-testid="stDataFrame"] { border:1px solid #243647; border-radius:12px; overflow:hidden; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius:10px; }
hr { border-color:#253748; }
</style>
""", unsafe_allow_html=True)


# BMW logo displayed in the sidebar. If the image URL is unavailable, the app still works.
BMW_LOGO = "https://upload.wikimedia.org/wikipedia/commons/4/44/BMW.svg"

@st.cache_data
def load_data():
    data = pd.read_csv("bmw.csv")
    data = data.drop_duplicates().copy()
    return data

@st.cache_resource
def train_models(data):
    X = data.drop(columns=["fuelType"])
    y = data["fuelType"]
    X_encoded = pd.get_dummies(X, columns=["model", "transmission"], drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.30, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        scores[name] = accuracy_score(y_test, model.predict(X_test_scaled))
    return models, scores, scaler, X_encoded.columns, X

def prepare_input(values, columns, scaler):
    sample = pd.DataFrame([values])
    encoded = pd.get_dummies(sample, columns=["model", "transmission"], drop_first=True)
    encoded = encoded.reindex(columns=columns, fill_value=0)
    return scaler.transform(encoded)

try:
    df = load_data()
except Exception as e:
    st.error("Could not load bmw.csv. Keep the CSV file in the same folder as app.py.")
    st.exception(e)
    st.stop()

models, scores, scaler, feature_columns, raw_X = train_models(df)

with st.sidebar:
    try:
        st.image(BMW_LOGO, width=150)
    except Exception:
        st.markdown("## BMW")
    st.markdown("### Fuel Type Prediction")
    st.caption("Machine learning project")
    st.divider()
    st.markdown("**Dataset**")
    st.write(f"{len(df):,} rows after duplicate removal")
    st.write(f"{df['model'].nunique()} BMW models")

st.title("BMW Fuel Type Predictor")
st.write("Enter a BMW vehicle's specifications to estimate its fuel type using the trained machine-learning models.")

tab_predict, tab_models, tab_data = st.tabs(["🔮 Prediction", "📊 Model performance", "🗂️ Dataset"])

with tab_predict:
    left, right = st.columns(2)
    with left:
        model_name = st.selectbox("BMW model", sorted(df["model"].unique()))
        year = st.slider("Manufacturing year", int(df["year"].min()), int(df["year"].max()), int(df["year"].median()))
        transmission = st.selectbox("Transmission", sorted(df["transmission"].unique()))
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=500000, value=30000, step=1000)
    with right:
        price = st.number_input("Price (£)", min_value=0, max_value=200000, value=int(df["price"].median()), step=500)
        tax = st.number_input("Road tax (£)", min_value=0, max_value=1000, value=int(df["tax"].median()), step=5)
        mpg = st.number_input("Miles per gallon (MPG)", min_value=0.0, max_value=200.0, value=float(df["mpg"].median()), step=0.1)
        engine_size = st.number_input("Engine size (L)", min_value=0.0, max_value=10.0, value=float(df["engineSize"].median()), step=0.1)

    chosen_model = st.selectbox("Prediction model", list(models.keys()), index=3)
    if st.button("Predict fuel type", type="primary", use_container_width=True):
        row = {
            "model": model_name, "year": year, "price": price,
            "transmission": transmission, "mileage": mileage,
            "tax": tax, "mpg": mpg, "engineSize": engine_size
        }
        scaled = prepare_input(row, feature_columns, scaler)
        prediction = models[chosen_model].predict(scaled)[0]
        st.success(f"Predicted fuel type: **{prediction}**")
        st.caption(f"Model used: {chosen_model} · Test accuracy: {scores[chosen_model]:.1%}")
        st.info("This is a machine-learning estimate based on the dataset, not an official vehicle specification.")

with tab_models:
    score_df = pd.DataFrame({"Model": list(scores.keys()), "Accuracy": list(scores.values())})
    score_df = score_df.sort_values("Accuracy", ascending=False)
    st.subheader("Accuracy comparison")
    st.bar_chart(score_df.set_index("Model"))
    st.dataframe(score_df.assign(Accuracy=score_df["Accuracy"].map(lambda x: f"{x:.2%}")), hide_index=True, use_container_width=True)
    st.caption("Scores are calculated on the 30% held-out test split (random_state=42).")

with tab_data:
    st.subheader("BMW dataset preview")
    st.dataframe(df.head(100), use_container_width=True)
    st.subheader("Fuel type distribution")
    st.bar_chart(df["fuelType"].value_counts())
    st.caption("Dataset columns: model, year, price, transmission, mileage, fuelType, tax, mpg, engineSize.")

st.sidebar.caption("Built with Streamlit and scikit-learn")
