import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, roc_curve, auc
import joblib

import streamlit as st

#page config
st.set_page_config(
    page_title = 'Human Voice: Classification & CLustering',
    page_icon = '🎤',
    layout='wide',
    initial_sidebar_state='expanded'
)

#
DATA_RAW_PATH ="C:/Users/arkha/jupyter-workspace/human_voice_clustering_and_classification_project/data/vocal_gender_features_new.csv"
TRAIN_PATH = "C:/Users/arkha/jupyter-workspace/human_voice_clustering_and_classification_project/processedData/train.csv"
TEST_PATH = "C:/Users/arkha/jupyter-workspace/human_voice_clustering_and_classification_project/processedData/test.csv"
SCALER_PATH = "C:/Users/arkha/jupyter-workspace/human_voice_clustering_and_classification_project/models/scaler.pkl"
MODEL_PATH = "C:/Users/arkha/jupyter-workspace/human_voice_clustering_and_classification_project/models/neural_network_(mlp).pkl"


LABEL_NAME = "label"
labelMap = {0:"Female", 1:"Male"}

#cache
def load_raw():
    df = pd.read_csv(DATA_RAW_PATH)
    return df

@st.cache_data(show_spinner=False)
def load_processed():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test, pd.concat([train, test], axis=0, ignore_index=True)

@st.cache_resource(show_spinner=False)
def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    return scaler, model

@st.cache_data(show_spinner=False)
def min_max_for(features):
    raw = load_raw()
    mm = {}
    for f in features:
        col = raw[f]
        mm[f] = (float(np.nanmin(col)), float(np.nanmax(col)), float(np.nanmean(col)))
    return mm

TOP_FEATURES = [
    "mfcc_5_mean",
    "mfcc_3_std",
    "mean_spectral_contrast",
    "mfcc_2_mean",
    "std_spectral_bandwidth",
    "mfcc_12_mean",
    "mfcc_1_mean",
    "rms_energy",
    "mfcc_10_mean",
    "mfcc_2_std"
]

def scaleTopFeaturesFromUsers(userValues: dict):
    raw = pd.read_csv(DATA_RAW_PATH)
    scaler, _ = load_artifacts()

    allFeatures = list(getattr(scaler, "feature_names_in_" , raw.drop(columns=[LABEL_NAME]).columns))
    baseMeans = raw.drop(columns=[LABEL_NAME]).mean(numeric_only=True)

    row={}
    for feature in allFeatures:
        if feature in userValues:   #agar slider me hai to
            row[feature] = userValues[feature]
        else:
            row[feature] = float(baseMeans.get(feature))
    
    featuresDf = pd.DataFrame([row], columns=allFeatures)
    featuresDfScaled = scaler.transform(featuresDf)

    scaledDf = pd.DataFrame(featuresDfScaled, columns=allFeatures)
    featuresScaledTop = scaledDf[TOP_FEATURES]

    return featuresScaledTop

def compute_kmeans_curves(X, k_min=2, k_max=15):
    inertia = []
    sils = []
    Ks = list(range(k_min, k_max + 1))
    for k in Ks:
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(X)
        inertia.append(km.inertia_)
        sils.append(silhouette_score(X, labels))
    return Ks, inertia, sils

def roc_from_clusters(X, y, k=3):
    km = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(X)
    # distance to closest center (smaller -> more typical); we invert to a "score"
    dists = km.transform(X)
    scores = -dists.min(axis=1)
    fpr, tpr, thr = roc_curve(y, scores)
    return fpr, tpr, auc(fpr, tpr), km


#sidebar navigation
st.sidebar.title('🎙️Human Voice Project')
page = st.sidebar.radio(
    'Navigate',
    [
        "1) Project Intro",
        "2) EDA",
        "3) Prediction (Top 10 features)",
        "4) Clustering",
        "5) About Me"
    ]
)

#---Pages

#page1
if page.startswith('1'):
    st.title('Human Voice | Classification & Clustering')
    st.markdown(
        """
        **Goal:** Build and compare ML models to  
        **(a)** classify gender from voice features and **(b)** explore natural groupings via clustering.  
        **With:** Python, Scikit-learn, Streamlit.  
        **Completed:** preprocessing, EDA, feature selection (top-10), 5 classifiers, clustering (elbow + silhouette + PCA), and saved artifacts.  
        **This app provides:**  
        - 📊 EDA visualizations  
        - 🤖 A live **predictor** using the best model (**MLP**) on the **top-10** features  
        - 🌀 Clustering visuals (Elbow, Silhouette, PCA 2D) + a **ROC** view derived from cluster distances  
        """
    )

    train, test, both = load_processed()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Train rows", f"{len(train):,}")
    with c2:
        st.metric("Test rows", f"{len(test):,}")
    with c3:
        pctMale = (both[LABEL_NAME].mean() * 100)
        st.metric("Male %", f"{pctMale:.1f}%")
    with c4:
        pctFemale = 100-pctMale
        st.metric("Female %", f"{pctFemale:.1f}%")

#page2
elif page.startswith('2'):
    st.title("Exploratory Data Analysis")
    _, _, df = load_processed()
    
    features = df.columns.drop(LABEL_NAME)

    #dropdown
    plotChoice = st.selectbox(
        "📊 Select the plot to view",
        [
            "Feature Distributions (all 43)",
            "Top 10 Feature Correlations (heatmap)",
            "Top 10 Features by Gender (KDE)",
            "Spectral-family Features (KDE)",
            "Pitch-family Features (KDE)"
        ]
    )

    #feature distb
    if plotChoice == "Feature Distributions (all 43)":
        st.subheader("Feature Distributions of all 43 features")

        # group 1
        fig, axes = plt.subplots(5, 3, figsize=(15, 15))
        axes = axes.flatten()
        for i, col in enumerate(features[:15]):
            sns.histplot(df[col], kde=True, bins=30, color='skyblue', ax=axes[i])
            axes[i].set_title(col)
        plt.tight_layout()
        st.pyplot(fig)

        # group 2
        fig, axes = plt.subplots(5, 3, figsize=(15, 15))
        axes = axes.flatten()
        for i, col in enumerate(features[15:30]):
            sns.histplot(df[col], kde=True, bins=30, color='lightgreen', ax=axes[i])
            axes[i].set_title(col)
        plt.tight_layout()
        st.pyplot(fig)

        # group 3
        fig, axes = plt.subplots(5, 3, figsize=(15, 12))
        axes = axes.flatten()
        for i, col in enumerate(features[30:]):
            sns.histplot(df[col], kde=True, bins=30, color='salmon', ax=axes[i])
            axes[i].set_title(col)
        plt.tight_layout()
        st.pyplot(fig)
    
    #top 10 correlations
    elif plotChoice == "Top 10 Feature Correlations (heatmap)":
        st.subheader("Top 10 Feature Correlations with Label")

        corr_target = df.corr(numeric_only=True)[LABEL_NAME].abs().sort_values(ascending=False)[1:11]
        corr_target_df = corr_target.to_frame(name="Correlation with Label")
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_target_df, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax)
        ax.set_title("Top 10 Feature Correlations with Label")
        st.pyplot(fig)

    # top 10 by Gender
    elif plotChoice == "Top 10 Features by Gender (KDE)":
        st.subheader("Distributions of Top 10 Features by Gender")

        corr_target = df.corr(numeric_only=True)[LABEL_NAME].abs().sort_values(ascending=False)[1:11]
        top_features_corr = corr_target.index.tolist()
        
        fig, axes = plt.subplots(5, 2, figsize=(20, 15))
        axes = axes.flatten()
        for i, feature in enumerate(top_features_corr):
            sns.kdeplot(data=df, x=feature, hue=LABEL_NAME, fill=True, alpha=0.5, ax=axes[i])
            axes[i].set_title(f"{feature} by Gender")
        plt.tight_layout()
        st.pyplot(fig)

    #spectral family features
    elif plotChoice == "Spectral-family Features (KDE)":
        st.subheader("Spectral-family Features")

        spectral_features = [
            'mean_spectral_centroid', 'std_spectral_centroid',
            'mean_spectral_bandwidth', 'std_spectral_bandwidth',
            'mean_spectral_contrast', 'mean_spectral_flatness',
            'mean_spectral_rolloff', 'spectral_skew', 'spectral_kurtosis'
        ]

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        for i, feature in enumerate(spectral_features):
            sns.kdeplot(data=df, x=feature, hue=LABEL_NAME, fill=True,
                        common_norm=False, alpha=0.5, palette='Set1', ax=axes[i])
            axes[i].set_title(feature)
        plt.tight_layout()
        st.pyplot(fig)

    # pitch family features
    elif plotChoice == "Pitch-family Features (KDE)":
        st.subheader("Pitch-family Features")

        pitch_features = ['mean_pitch', 'min_pitch', 'max_pitch', 'std_pitch']

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        for i, feature in enumerate(pitch_features):
            sns.kdeplot(data=df, x=feature, hue=LABEL_NAME, fill=True,
                        common_norm=False, alpha=0.5, palette='Set2', ax=axes[i])
            axes[i].set_title(feature)
        plt.tight_layout()
        st.pyplot(fig)

#page 3
elif page.startswith("3"):
    st.title("Prediction — Top 10 Features (Scaled by saved StandardScaler)")

    # Load artifacts & ranges
    try:
        scaler, model = load_artifacts()
    except Exception as e:
        st.error(f"Could not load artifacts: {e}")
        st.stop()

    ranges = min_max_for(TOP_FEATURES)

    st.markdown("#### Enter feature values")
    cols = st.columns(2)
    user_vals = {}

    for i, feat in enumerate(TOP_FEATURES):
        col = cols[i % 2]
        fmin, fmax, fmean = ranges[feat]
        # If min==max (degenerate), widen slightly
        if fmin == fmax:
            fmin, fmax = fmin - 1.0, fmax + 1.0
        # Slider for continuous features
        user_vals[feat] = col.slider(
            feat, min_value=float(fmin), max_value=float(fmax), value=float(fmean)
        )

    st.divider()
    if st.button("Predict Gender", type="primary", use_container_width=True):
        try:
            X_scaled_top = scaleTopFeaturesFromUsers(user_vals)
            if hasattr(model, "predict_proba"):
                proba_male = float(model.predict_proba(X_scaled_top)[:, 1][0])
                pred = int(proba_male >= 0.5)
            else:
                pred = int(model.predict(X_scaled_top)[0])
                # best-effort probability if predict_proba missing
                proba_male = float(pred)

            st.success(f"**Prediction:** {labelMap[pred]}  |  **Male probability:** {proba_male:.3f}  |  **Female probability:** {1-proba_male:.3f} ")

            with st.expander("See scaled feature vector used by the model"):
                st.dataframe(X_scaled_top.style.format("{:.3f}"))

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.caption(
        "Note: Inputs are **raw** (original scale). We internally build a full feature row, "
        "fill non-top features with raw means, transform with the saved **StandardScaler**, and "
        "then pass the **scaled top-10** to the saved **MLP**."
    )

elif page.startswith("4"):
    st.title("Clustering Visualizations")

    # Use all (scaled) features for clustering, as in your notebook
    _, _, both = load_processed()
    X = both.drop(columns=[LABEL_NAME])
    y = both[LABEL_NAME].values

    st.subheader("Elbow & Silhouette")
    k_min, k_max = 2, 12
    Ks, inertia, sils = compute_kmeans_curves(X, k_min, k_max)

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(5, 3))
        ax1.plot(Ks, inertia, "o-")
        ax1.set_title("Elbow (Inertia)")
        ax1.set_xlabel("k")
        ax1.set_ylabel("Inertia")
        ax1.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig1)
    with c2:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.plot(Ks, sils, "o-")
        ax2.set_title("Silhouette Score")
        ax2.set_xlabel("k")
        ax2.set_ylabel("Score")
        ax2.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig2)

    st.divider()
    st.subheader("PCA 2D scatter (k=3) + ROC from cluster distances")

    # PCA scatter with k=3
    fpr, tpr, roc_auc, km = roc_from_clusters(X, y, k=3)
    labels = km.labels_

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    c3, c4 = st.columns(2)
    with c3:
        fig3, ax3 = plt.subplots(figsize=(5.5, 4.5))
        sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette="Set2", alpha=0.7, ax=ax3)
        ax3.set_title("KMeans Clusters (k=3) in PCA space")
        ax3.set_xlabel("PC 1")
        ax3.set_ylabel("PC 2")
        ax3.legend(title="Cluster")
        st.pyplot(fig3)

    with c4:
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        ax4.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.2f}")
        ax4.plot([0, 1], [0, 1], linestyle="--")
        ax4.set_title("ROC using cluster-distance score")
        ax4.set_xlabel("False Positive Rate")
        ax4.set_ylabel("True Positive Rate")
        ax4.legend(loc="lower right")
        st.pyplot(fig4)

    st.caption(
        "ROC uses **-min(distance to centers)** as a pseudo-score vs. the true gender label. "
        "It’s a diagnostic view (unsupervised clusters vs supervised truth)."
    )

elif page.startswith("5"):
    st.title("About Me")
    st.markdown(
        """
        **Abdullah Khatri**  
        • Data Science learner — working on Speech features, ML models, and Streamlit apps  
        • This app demonstrates preprocessing → EDA → feature selection → 5 classifiers → clustering → deployment  
        """
    )
    st.info("https://github.com/arkchamp?tab=repositories")