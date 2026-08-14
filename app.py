"""
Renewable Energy Adoption — Decision Tree Explorer
A Streamlit app that turns the "4__Decision_Trees" notebook into an
interactive, presentable web app: EDA, model training, evaluation,
hyperparameter tuning (GridSearchCV), and live prediction.
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Renewable Energy Adoption | Decision Tree",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
PRIMARY = "#1B9E77"
ACCENT = "#0B5D3B"
BG_CARD = "#F4FBF7"

st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: "Inter", "Segoe UI", sans-serif;
        }}
        .main {{
            background: linear-gradient(180deg, #FAFFFC 0%, #FFFFFF 30%);
        }}
        h1, h2, h3 {{
            color: {ACCENT};
            font-weight: 700;
        }}
        .hero {{
            padding: 1.8rem 2rem;
            border-radius: 18px;
            background: linear-gradient(120deg, {PRIMARY} 0%, #34C39A 100%);
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(27, 158, 119, 0.25);
        }}
        .hero h1 {{ color: white; margin-bottom: 0.2rem; }}
        .hero p {{ color: #E8FFF6; font-size: 1.02rem; margin: 0; }}
        div[data-testid="metric-container"] {{
            background: {BG_CARD};
            border: 1px solid #DFF3E8;
            border-radius: 14px;
            padding: 1rem 1rem 0.6rem 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: #F1F8F4;
            border-radius: 10px 10px 0 0;
            padding: 10px 18px;
            font-weight: 600;
            color: {ACCENT};
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {PRIMARY} !important;
            color: white !important;
        }}
        section[data-testid="stSidebar"] {{
            background: #F7FCF9;
            border-right: 1px solid #E3F1E9;
        }}
        .footnote {{
            color: #6b7d74;
            font-size: 0.85rem;
        }}
        div.stButton > button {{
            background: {PRIMARY};
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
            font-weight: 600;
            transition: 0.2s ease-in-out;
        }}
        div.stButton > button:hover {{
            background: {ACCENT};
            color: white;
            transform: translateY(-1px);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🌱 Renewable Energy Adoption — Decision Tree Explorer</h1>
        <p>Explore the data, train a Decision Tree classifier, tune it with GridSearchCV,
        and predict adoption likelihood — all in one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

TARGET_COL = "adoption"
CLASS_NAMES = ["Non-Adoption", "Adoption"]

# --------------------------------------------------------------------------
# Sidebar — data & controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")

    uploaded = st.file_uploader(
        "Upload `Renewable_Energy_Adoption.csv`", type=["csv"]
    )

    st.markdown("---")
    st.subheader("Train / test split")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random state", value=42, step=1)

    st.markdown("---")
    st.subheader("Decision Tree params")
    max_depth = st.slider("max_depth", 1, 15, 4)
    min_samples_split = st.slider("min_samples_split", 2, 20, 2)
    min_samples_leaf = st.slider("min_samples_leaf", 1, 20, 1)
    criterion = st.selectbox("criterion", ["gini", "entropy", "log_loss"])

    st.markdown("---")
    run_tuning = st.checkbox("Enable GridSearchCV tuning tab", value=True)


@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    if file is not None:
        return pd.read_csv(file)
    # Fallback synthetic sample so the app is explorable without the CSV
    rng = np.random.default_rng(42)
    n = 600
    carbon_emissions = rng.normal(50, 15, n).clip(0)
    energy_output = rng.normal(200, 60, n).clip(0)
    renewability_index = rng.uniform(0, 1, n)
    cost_efficiency = rng.normal(0.6, 0.2, n).clip(0, 1)
    score = (
        1.5 * renewability_index
        + 1.2 * cost_efficiency
        - 0.01 * carbon_emissions
        + 0.002 * energy_output
        + rng.normal(0, 0.3, n)
    )
    adoption = (score > np.median(score)).astype(int)
    return pd.DataFrame(
        {
            "carbon_emissions": carbon_emissions,
            "energy_output": energy_output,
            "renewability_index": renewability_index,
            "cost_efficiency": cost_efficiency,
            "adoption": adoption,
        }
    )


data = load_data(uploaded)
if uploaded is None:
    st.info(
        "No CSV uploaded — showing a **synthetic sample dataset** with the same "
        "schema so you can explore the app. Upload your real file in the sidebar.",
        icon="ℹ️",
    )

feature_cols = [c for c in data.columns if c != TARGET_COL]

# --------------------------------------------------------------------------
# Cached training pipeline
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame, test_size, random_state, max_depth,
                 min_samples_split, min_samples_leaf, criterion):
    X_raw = df[feature_cols]
    y = df[TARGET_COL]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=int(random_state), stratify=y
    )

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        random_state=int(random_state),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "scaler": scaler,
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
    }


@st.cache_resource(show_spinner=False)
def tune_model(_X_train, _y_train, random_state):
    param_grid = {
        "max_depth": [2, 3, 4, 5, 10, None],
        "min_samples_split": [2, 3, 5, 10],
        "min_samples_leaf": [1, 2, 3, 5],
        "criterion": ["gini", "entropy"],
    }
    dtree = DecisionTreeClassifier(random_state=int(random_state))
    grid = GridSearchCV(
        estimator=dtree, param_grid=param_grid, cv=5, scoring="accuracy", n_jobs=-1
    )
    grid.fit(_X_train, _y_train)
    return grid


artifacts = train_model(
    data, test_size, random_state, max_depth, min_samples_split, min_samples_leaf, criterion
)

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_overview, tab_eda, tab_model, tab_tuning, tab_predict = st.tabs(
    ["📋 Overview", "🔍 Explore Data", "🌳 Train & Evaluate", "🎯 Tune (GridSearch)", "🔮 Predict"]
)

# ---------------------------- OVERVIEW ------------------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(data):,}")
    c2.metric("Features", len(feature_cols))
    c3.metric("Adoption rate", f"{data[TARGET_COL].mean()*100:.1f}%")
    c4.metric("Missing values", int(data.isnull().sum().sum()))

    st.subheader("Dataset preview")
    st.dataframe(data.head(15), use_container_width=True)

    with st.expander("Summary statistics"):
        st.dataframe(data.describe(), use_container_width=True)

    with st.expander("Column info"):
        info_df = pd.DataFrame(
            {
                "dtype": data.dtypes.astype(str),
                "non-null count": data.notnull().sum(),
                "missing": data.isnull().sum(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

# ------------------------------ EDA ---------------------------------------
with tab_eda:
    st.subheader("Feature distributions")
    dist_cols = st.columns(2)
    palette = ["#1B9E77", "#3E8FBF", "#D9773F", "#8E5FBF"]
    for i, col in enumerate(feature_cols):
        with dist_cols[i % 2]:
            fig = px.histogram(
                data, x=col, nbins=30, marginal="box",
                color_discrete_sequence=[palette[i % len(palette)]],
                title=f"Distribution of {col.replace('_', ' ').title()}",
            )
            fig.update_layout(
                height=320, margin=dict(t=50, b=10, l=10, r=10),
                plot_bgcolor="white", paper_bgcolor="white",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation heatmap")
    corr = data[feature_cols].corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="Greens",
        aspect="auto", title="Correlation between features",
    )
    fig_corr.update_layout(height=450, margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Feature vs. adoption")
    x_axis = st.selectbox("Feature", feature_cols, key="eda_feature")
    fig_box = px.box(
        data, x=TARGET_COL, y=x_axis, color=TARGET_COL,
        color_discrete_sequence=["#D9773F", "#1B9E77"],
        title=f"{x_axis.replace('_', ' ').title()} by Adoption",
    )
    fig_box.update_xaxes(tickvals=[0, 1], ticktext=CLASS_NAMES)
    fig_box.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

# --------------------------- TRAIN & EVALUATE ------------------------------
with tab_model:
    model = artifacts["model"]
    y_test = artifacts["y_test"]
    y_pred = artifacts["y_pred"]
    X_test = artifacts["X_test"]

    acc = accuracy_score(y_test, y_pred)

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{acc*100:.2f}%")
    m2.metric("Train samples", len(artifacts["X_train"]))
    m3.metric("Test samples", len(X_test))

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=CLASS_NAMES, y=CLASS_NAMES,
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig_cm.update_layout(height=380, margin=dict(t=20, b=10, l=10, r=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with right:
        st.subheader("ROC curve")
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_auc = auc(fpr, tpr)
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                          name=f"AUC = {roc_auc:.3f}",
                                          line=dict(color=PRIMARY, width=3)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                          line=dict(color="gray", dash="dash"),
                                          showlegend=False))
            fig_roc.update_layout(
                height=380, xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate", margin=dict(t=20, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader("Classification report")
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
    st.dataframe(
        pd.DataFrame(report).transpose().style.background_gradient(cmap="Greens", axis=0),
        use_container_width=True,
    )

    st.subheader("Feature importance")
    fi = pd.DataFrame(
        {"feature": feature_cols, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=True)
    fig_fi = px.bar(
        fi, x="importance", y="feature", orientation="h",
        color="importance", color_continuous_scale="Greens",
    )
    fig_fi.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("Decision tree structure")
    fig_tree, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        model, feature_names=feature_cols, class_names=CLASS_NAMES,
        filled=True, rounded=True, fontsize=9, ax=ax,
    )
    st.pyplot(fig_tree, use_container_width=True)

    buf = io.BytesIO()
    fig_tree.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    st.download_button(
        "⬇️ Download tree diagram (PNG)", data=buf.getvalue(),
        file_name="decision_tree.png", mime="image/png",
    )

# ----------------------------- TUNING --------------------------------------
with tab_tuning:
    if not run_tuning:
        st.warning("Enable GridSearchCV tuning from the sidebar to use this tab.")
    else:
        st.write(
            "Runs a 5-fold `GridSearchCV` over `max_depth`, `min_samples_split`, "
            "`min_samples_leaf`, and `criterion` to find the best-performing tree."
        )
        if st.button("🚀 Run GridSearchCV"):
            with st.spinner("Searching hyperparameter space..."):
                grid = tune_model(artifacts["X_train"], artifacts["y_train"], random_state)
                st.session_state["grid"] = grid

        if "grid" in st.session_state:
            grid = st.session_state["grid"]
            best_model = grid.best_estimator_
            y_pred_best = best_model.predict(artifacts["X_test"])
            acc_best = accuracy_score(artifacts["y_test"], y_pred_best)

            c1, c2 = st.columns(2)
            c1.metric("Best CV accuracy", f"{grid.best_score_*100:.2f}%")
            c2.metric("Test accuracy (best model)", f"{acc_best*100:.2f}%")

            st.subheader("Best hyperparameters")
            st.json(grid.best_params_)

            st.subheader("Confusion matrix — best model")
            cm_best = confusion_matrix(artifacts["y_test"], y_pred_best)
            fig_cm_best = px.imshow(
                cm_best, text_auto=True, color_continuous_scale="Blues",
                x=CLASS_NAMES, y=CLASS_NAMES,
                labels=dict(x="Predicted", y="Actual", color="Count"),
            )
            fig_cm_best.update_layout(height=380, margin=dict(t=20, b=10, l=10, r=10))
            st.plotly_chart(fig_cm_best, use_container_width=True)

            st.subheader("Classification report — best model")
            report_best = classification_report(
                artifacts["y_test"], y_pred_best, target_names=CLASS_NAMES, output_dict=True
            )
            st.dataframe(
                pd.DataFrame(report_best).transpose().style.background_gradient(cmap="Greens", axis=0),
                use_container_width=True,
            )

            st.subheader("Best decision tree structure")
            fig_tree_best, ax2 = plt.subplots(figsize=(16, 9))
            plot_tree(
                best_model, feature_names=feature_cols, class_names=CLASS_NAMES,
                filled=True, rounded=True, fontsize=9, ax=ax2,
            )
            st.pyplot(fig_tree_best, use_container_width=True)

# ----------------------------- PREDICT --------------------------------------
with tab_predict:
    st.write("Adjust the inputs below to get a live adoption prediction from the trained model.")

    input_cols = st.columns(len(feature_cols))
    user_input = {}
    for i, col in enumerate(feature_cols):
        with input_cols[i]:
            col_min, col_max, col_mean = float(data[col].min()), float(data[col].max()), float(data[col].mean())
            user_input[col] = st.slider(
                col.replace("_", " ").title(), col_min, col_max, col_mean
            )

    if st.button("🔮 Predict adoption"):
        model = artifacts["model"]
        scaler = artifacts["scaler"]
        x_new = pd.DataFrame([user_input])[feature_cols]
        x_scaled = scaler.transform(x_new)
        pred = model.predict(x_scaled)[0]
        proba = model.predict_proba(x_scaled)[0] if hasattr(model, "predict_proba") else None

        label = CLASS_NAMES[int(pred)]
        color = "#1B9E77" if pred == 1 else "#D9773F"
        st.markdown(
            f"""
            <div style="padding:1.2rem 1.5rem;border-radius:14px;
                        background:{color}22;border:1px solid {color};">
                <h3 style="color:{color};margin:0;">Prediction: {label}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if proba is not None:
            fig_p = px.bar(
                x=CLASS_NAMES, y=proba, color=CLASS_NAMES,
                color_discrete_sequence=["#D9773F", "#1B9E77"],
                labels={"x": "Class", "y": "Probability"},
                title="Prediction probability",
            )
            fig_p.update_layout(height=320, showlegend=False, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_p, use_container_width=True)

st.markdown(
    """
    <p class="footnote">Built with Streamlit • Decision Tree Classifier •
    Adapted from the "Decision Trees" notebook on Renewable Energy Adoption.</p>
    """,
    unsafe_allow_html=True,
)
