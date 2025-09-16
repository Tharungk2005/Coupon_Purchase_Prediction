import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import torch
from torch import nn
import altair as alt

# -------- Paths --------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
STACK_MODEL_PATH = os.path.join(MODEL_DIR, "stacking_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
MLP_PATH = os.path.join(MODEL_DIR, "mlp_model.pth")

# -------- Device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Load Models --------
stack_model = joblib.load(STACK_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# -------- MLP Class --------
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.layers(x)

mlp_model = MLP(input_dim=scaler.scale_.shape[0])
mlp_model.load_state_dict(torch.load(MLP_PATH, map_location=device))
mlp_model.to(device)
mlp_model.eval()

# -------- Prediction Functions --------
def mlp_predict(df_scaled):
    with torch.no_grad():
        X_tensor = torch.from_numpy(df_scaled.astype(np.float32)).to(device)
        preds = mlp_model(X_tensor).cpu().numpy()
    return preds

def predict_purchase(user_data, epsilon=1e-4):
    # Build dataframe with all features used in training
    model_features = scaler.feature_names_in_
    df = pd.DataFrame([{col: user_data.get(col, 0) for col in model_features}])

    # Encode categorical columns (must match training)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str)
    if "SEX_ID" in df.columns:
        df["SEX_ID"] = df["SEX_ID"].map({"1": 1, "2": 2}).fillna(1)
    if "GENRE_NAME" in df.columns:
        genre_map = {"Action": 0, "Romance": 1, "Comedy": 2, "Horror": 3}
        df["GENRE_NAME"] = df["GENRE_NAME"].map(genre_map).fillna(0)

    # Scale features
    df_scaled = scaler.transform(df)

    # MLP predictions
    mlp_preds = mlp_predict(df_scaled)

    # Stacking input
    stacked_input = np.hstack([df.values, mlp_preds])
    pred = stack_model.predict(stacked_input)[0]
    try:
        proba = stack_model.predict_proba(stacked_input)[:, 1][0]
    except:
        proba = float(pred)
    proba = np.clip(proba, epsilon, 1-epsilon)
    return pred, proba

# -------- Streamlit Page --------
st.set_page_config(page_title="🎟️ Coupon Predictor", layout="wide")
st.title("🎉 Coupon Usage Prediction Dashboard")

# -------- Tabs --------
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🎯 Custom Prediction", "👥 Example Users", "📈 Analytics"])

# -------- Generate 100 Example Users --------
np.random.seed(42)
example_users = []
for _ in range(100):
    user = {
        "SEX_ID": np.random.choice([1, 2]),
        "AGE": np.random.randint(10, 100),
        "GENRE_NAME": np.random.choice(["Action","Romance","Comedy","Horror"]),
        "DISCOUNT_PRICE": np.random.randint(0, 1001),
        "PRICE_RATE": np.random.randint(50, 150),
        "CATALOG_PRICE": np.random.randint(100, 1000),
        "USABLE_DATE_MON": np.random.choice([0,1]),
        "USABLE_DATE_TUE": np.random.choice([0,1]),
        "USABLE_DATE_WED": np.random.choice([0,1]),
        "USABLE_DATE_THU": np.random.choice([0,1]),
        "USABLE_DATE_FRI": np.random.choice([0,1]),
        "USABLE_DATE_SAT": np.random.choice([0,1]),
        "USABLE_DATE_SUN": np.random.choice([0,1])
    }
    example_users.append(user)

# Compute predictions once
if "df_results" not in st.session_state:
    results = []
    for user in example_users:
        pred, prob = predict_purchase(user)
        results.append({**user, "Used": "✅ Used" if pred==1 else "❌ Not Used", "Probability": prob})
    st.session_state.df_results = pd.DataFrame(results)

df_results = st.session_state.df_results.copy()

# -------- Tab 1: Overview --------
with tab1:
    st.subheader("📌 Key Metrics")
    total_users = len(df_results)
    used_count = df_results["Used"].value_counts().get("✅ Used", 0)
    avg_prob = df_results["Probability"].mean()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users", total_users)
    col2.metric("Coupons Used", used_count, delta=f"{(used_count/total_users*100):.1f}%")
    col3.metric("Average Usage Probability", f"{avg_prob*100:.2f}%", delta=None)

    st.subheader("📊 Distribution Charts")
    age_hist = alt.Chart(df_results).mark_bar(color="#4CAF50").encode(
        x=alt.X('AGE:O', title='Age'),
        y=alt.Y('count()', title='Count'),
        tooltip=['AGE','count()']
    )
    st.altair_chart(age_hist, use_container_width=True)

# -------- Tab 2: Custom Prediction --------
with tab2:
    st.subheader("Enter Custom User Details")
    sex = st.selectbox("Sex", [1,2], format_func=lambda x: "Male" if x==1 else "Female")
    age = st.slider("Age", 10, 100, 30)
    genre = st.selectbox("Genre", ["Action","Romance","Comedy","Horror"])
    discount = st.number_input("Discount Price", 0, 1000, 50)
    price_rate = st.number_input("Price Rate", 50, 150, 100)
    catalog_price = st.number_input("Catalog Price", 100, 1000, 500)
    usable_mon = st.checkbox("Usable Monday")
    usable_tue = st.checkbox("Usable Tuesday")
    usable_wed = st.checkbox("Usable Wednesday")
    usable_thu = st.checkbox("Usable Thursday")
    usable_fri = st.checkbox("Usable Friday")
    usable_sat = st.checkbox("Usable Saturday")
    usable_sun = st.checkbox("Usable Sunday")

    user_input = {
        "SEX_ID": sex,
        "AGE": age,
        "GENRE_NAME": genre,
        "DISCOUNT_PRICE": discount,
        "PRICE_RATE": price_rate,
        "CATALOG_PRICE": catalog_price,
        "USABLE_DATE_MON": int(usable_mon),
        "USABLE_DATE_TUE": int(usable_tue),
        "USABLE_DATE_WED": int(usable_wed),
        "USABLE_DATE_THU": int(usable_thu),
        "USABLE_DATE_FRI": int(usable_fri),
        "USABLE_DATE_SAT": int(usable_sat),
        "USABLE_DATE_SUN": int(usable_sun)
    }

    st.json(user_input)

    if st.button("Predict Custom User"):
        pred, prob = predict_purchase(user_input)
        result = "✅ Used" if pred==1 else "❌ Not Used"
        st.metric("Prediction Result", result)
        st.progress(int(prob*100))
        st.write(f"Probability: {prob*100:.2f}%")
        custom_df = pd.DataFrame([{**user_input, "Used": result, "Probability": prob}])
        st.session_state.df_results = pd.concat([st.session_state.df_results, custom_df], ignore_index=True)

# -------- Tab 3: Example Users --------
with tab3:
    st.subheader("Example Users Predictions")
    sex_filter = st.multiselect("Filter by Sex", options=[1,2], format_func=lambda x:"Male" if x==1 else "Female", default=[1,2])
    genre_filter = st.multiselect("Filter by Genre", options=["Action","Romance","Comedy","Horror"], default=["Action","Romance","Comedy","Horror"])
    filtered_df = st.session_state.df_results[
        st.session_state.df_results["SEX_ID"].isin(sex_filter) &
        st.session_state.df_results["GENRE_NAME"].isin(genre_filter)
    ]
    st.dataframe(filtered_df)

# -------- Tab 4: Analytics --------
with tab4:
    st.subheader("Probability Analysis")
    genre_chart = alt.Chart(filtered_df).mark_bar().encode(
        x='GENRE_NAME:N',
        y='Probability:Q',
        color='Used',
        tooltip=['AGE','SEX_ID','GENRE_NAME','DISCOUNT_PRICE','PRICE_RATE','CATALOG_PRICE',
                 'USABLE_DATE_MON','USABLE_DATE_TUE','USABLE_DATE_WED','USABLE_DATE_THU',
                 'USABLE_DATE_FRI','USABLE_DATE_SAT','USABLE_DATE_SUN','Probability','Used']
    )
    st.altair_chart(genre_chart, use_container_width=True)

    scatter = alt.Chart(filtered_df).mark_circle(size=100, opacity=0.6).encode(
        x='DISCOUNT_PRICE:Q',
        y='Probability:Q',
        color='Used',
        tooltip=['AGE','SEX_ID','GENRE_NAME','DISCOUNT_PRICE','PRICE_RATE','CATALOG_PRICE',
                 'USABLE_DATE_MON','USABLE_DATE_TUE','USABLE_DATE_WED','USABLE_DATE_THU',
                 'USABLE_DATE_FRI','USABLE_DATE_SAT','USABLE_DATE_SUN','Probability','Used']
    )
    st.altair_chart(scatter, use_container_width=True)

    heatmap_data = filtered_df.groupby(['AGE','GENRE_NAME']).Probability.mean().reset_index()
    heatmap = alt.Chart(heatmap_data).mark_rect().encode(
        x='AGE:O',
        y='GENRE_NAME:N',
        color='Probability:Q',
        tooltip=['AGE','GENRE_NAME','Probability']
    )
    st.altair_chart(heatmap, use_container_width=True)

    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Filtered Predictions CSV", data=csv, file_name='filtered_predictions.csv', mime='text/csv')
