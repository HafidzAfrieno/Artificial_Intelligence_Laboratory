
import streamlit as st
from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "model"
    / "artifacts"
    / "clustering_pipeline.pkl"
)


# =========================
# 1. PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("Mall Customer Segmentation")
st.write("Customer segmentation using K-Means Clustering")

# =========================
# 2. LOAD MODEL
# =========================

@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)

artifacts = load_artifacts()

preprocessor = artifacts["preprocessor"]
model = artifacts["model"]
cluster_labels = artifacts["cluster_labels"]
feature_columns = artifacts["feature_columns"]

# =========================
# 3. UPLOAD DATASET
# =========================

uploaded_file = st.file_uploader(
    "Upload customer dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # =========================
    # 4. VALIDATE FEATURES
    # =========================

    missing_columns = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_columns:

        st.error(
            f"Missing columns: {missing_columns}"
        )

    else:

        # Mengambil fitur sesuai training
        X = df[feature_columns].copy()

        if st.button("Perform Clustering"):

            # =========================
            # 5. PREPROCESSING
            # =========================

            X_processed = preprocessor.transform(X)

            # =========================
            # 6. PREDICTION
            # =========================

            predictions = model.predict(X_processed)

            # =========================
            # 7. AUTOMATIC LABELING
            # =========================

            result = df.copy()

            result["cluster"] = predictions

            result["cluster_label"] = (
                result["cluster"].map(cluster_labels)
            )

            # =========================
            # 8. DISPLAY RESULTS
            # =========================

            st.subheader("Clustering Results")

            st.dataframe(result)

            # Cluster distribution
            st.subheader("Cluster Distribution")

            cluster_counts = (
                result["cluster_label"]
                .value_counts()
            )

            st.bar_chart(cluster_counts)

            # =========================
            # 9. DOWNLOAD RESULTS
            # =========================

            csv = result.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Clustering Results",
                data=csv,
                file_name="customer_segmentation.csv",
                mime="text/csv"
            )

            st.success(
                "Clustering and labeling completed!"
            )
