"""
Streamlit dashboard for SCT_ML_02 - Customer Segmentation Using K-Means.

Run with:
    streamlit run app.py
"""

import io

import pandas as pd
import streamlit as st

from src import config, visualization as viz
from src.data_loader import DataValidationError, load_dataset
from src.model_io import artifacts_exist, load_artifacts
from src.pipeline import TrainingResult, result_from_artifacts, run_training
from src.predictor import InvalidInputError, predict_customer
from src.preprocessing import data_quality_summary

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Dashboard Overview",
    "Dataset Explorer",
    "Cluster Analysis",
    "Customer Segments",
    "Customer Prediction",
]

CSS = """
<style>
  .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .page-subtitle {color: #666666; margin-top: -0.6rem; margin-bottom: 1.4rem;}
  .metric-card {
      background: #ffffff; border: 1px solid #e6e6e6; border-radius: 12px;
      padding: 1rem 1.2rem; height: 100%;
  }
  .metric-label {color: #666666; font-size: 0.82rem; font-weight: 500;
                 text-transform: uppercase; letter-spacing: 0.04em;}
  .metric-value {color: #191919; font-size: 1.9rem; font-weight: 650; line-height: 1.25;}
  .metric-help {color: #8a8a8a; font-size: 0.8rem;}
  .segment-card {
      background: #ffffff; border: 1px solid #e6e6e6; border-radius: 12px;
      padding: 1.1rem 1.3rem; margin-bottom: 1rem;
  }
  .segment-title {font-size: 1.1rem; font-weight: 650; color: #191919; margin: 0;}
  .swatch {display: inline-block; width: 12px; height: 12px; border-radius: 3px;
           margin-right: 8px; vertical-align: middle;}
  .segment-meta {color: #666666; font-size: 0.88rem; margin: 0.2rem 0 0.6rem 0;}
  .tag {display: inline-block; background: #f2f4f7; color: #333; border-radius: 999px;
        padding: 2px 10px; font-size: 0.78rem; margin-right: 6px;}
  .result-card {
      border: 1px solid #e6e6e6; border-left: 6px solid var(--accent);
      border-radius: 12px; padding: 1.2rem 1.4rem; background: #ffffff;
  }
  section[data-testid="stSidebar"] {border-right: 1px solid #ececec;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data + model loading (cached so the app stays fast)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_raw(file_bytes: bytes | None) -> pd.DataFrame:
    """Load the bundled CSV (file_bytes=None) or an uploaded CSV."""
    source = None if file_bytes is None else io.BytesIO(file_bytes)
    return load_dataset(source)


@st.cache_resource(show_spinner="Training K-Means model...")
def train_cached(file_bytes: bytes | None, k: int | None) -> TrainingResult:
    return run_training(load_raw(file_bytes), k=k)


@st.cache_resource(show_spinner="Loading saved model...")
def saved_result() -> TrainingResult:
    model, scaler, metadata = load_artifacts(config.MODELS_DIR)
    return result_from_artifacts(load_raw(None), model, scaler, metadata)


def get_result(file_bytes: bytes | None, k: int | None) -> tuple[TrainingResult, str]:
    """
    Decide where the model comes from:
      * bundled data + auto K + saved model available -> use saved model files
      * anything else -> train a fresh model in this session
    """
    if file_bytes is None and k is None and artifacts_exist(config.MODELS_DIR):
        try:
            return saved_result(), "Saved model (models/)"
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            st.sidebar.warning(f"Saved model could not be used ({exc}). Training a new one.")
    return train_cached(file_bytes, k), "Trained in this session"


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f"<p class='page-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div>"
        f"<div class='metric-help'>{help_text}</div></div>",
        unsafe_allow_html=True,
    )


def show_fig(fig) -> None:
    """Render a Matplotlib figure and free its memory."""
    st.pyplot(fig, width="stretch")
    viz.close(fig)


def centres_frame(result: TrainingResult) -> pd.DataFrame:
    """Cluster centres in original units, indexed by cluster id."""
    return result.profiles.set_index("Cluster").rename(
        columns={"Avg_Age": config.AGE_COL, "Avg_Income": config.INCOME_COL,
                 "Avg_Spending": config.SPENDING_COL}
    )


def segment_name(result: TrainingResult, cluster: int) -> str:
    return next(s["name"] for s in result.segments if s["cluster"] == cluster)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📊 Customer Segmentation")
    st.caption("K-Means clustering on the Mall Customer dataset")
    # Allow deep links such as ?page=cluster-analysis
    slugs = {p.lower().replace(" ", "-"): i for i, p in enumerate(PAGES)}
    start_index = slugs.get(st.query_params.get("page", ""), 0)
    page = st.radio("Navigate", PAGES, index=start_index, label_visibility="collapsed")

    st.divider()
    st.markdown("**Data source**")
    source_choice = st.radio(
        "Data source", ["Bundled dataset", "Upload CSV"], label_visibility="collapsed"
    )
    uploaded_bytes = None
    if source_choice == "Upload CSV":
        uploaded = st.file_uploader(
            "Mall_Customers.csv", type=["csv"],
            help="Columns needed: " + ", ".join(config.REQUIRED_COLUMNS),
        )
        if uploaded is None:
            st.info("Upload a CSV to continue, or switch back to the bundled dataset.")
        else:
            uploaded_bytes = uploaded.getvalue()

    st.markdown("**Number of clusters**")
    k_options = ["Auto (best Silhouette)"] + [str(k) for k in config.K_RANGE]
    k_choice = st.selectbox("Number of clusters", k_options, label_visibility="collapsed")
    k_value = None if k_choice.startswith("Auto") else int(k_choice)

# Stop early if the user picked "Upload" but has not uploaded anything yet.
if source_choice == "Upload CSV" and uploaded_bytes is None:
    page_header("Upload your dataset",
                "Use the sidebar to upload Mall_Customers.csv from Kaggle.")
    st.markdown(
        "Download the dataset from "
        "[Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) "
        "and upload the CSV file. Required columns: `" + "`, `".join(config.REQUIRED_COLUMNS) + "`."
    )
    st.stop()

try:
    raw_df = load_raw(uploaded_bytes)
    result, model_source = get_result(uploaded_bytes, k_value)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except (DataValidationError, ValueError) as exc:
    st.error(f"Could not use this dataset: {exc}")
    st.stop()

with st.sidebar:
    st.divider()
    st.caption(f"Model: {model_source}")
    st.caption(f"k = {result.n_clusters} · Silhouette = {result.silhouette:.3f}")

data = result.data


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview() -> None:
    page_header("Dashboard Overview",
                "Retail customers grouped by age, annual income and spending score using K-Means.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total customers", f"{len(data):,}", f"{result.cleaning.rows_before} rows loaded")
    with c2:
        metric_card("Customer segments", f"{result.n_clusters}",
                    f"Silhouette Score {result.silhouette:.3f}")
    with c3:
        metric_card("Avg annual income", f"${data[config.INCOME_COL].mean():.1f}k",
                    f"median ${data[config.INCOME_COL].median():.0f}k")
    with c4:
        metric_card("Avg spending score", f"{data[config.SPENDING_COL].mean():.1f}",
                    "on a 1-100 scale")

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        show_fig(viz.cluster_scatter(data, config.INCOME_COL, config.SPENDING_COL,
                                     result.segments, centres_frame(result),
                                     title="Customer segments: income vs spending"))
    with right:
        show_fig(viz.cluster_sizes(result.profiles, result.segments))
        largest = result.profiles.sort_values("Customers", ascending=False).iloc[0]
        top_spend = result.profiles.sort_values("Avg_Spending", ascending=False).iloc[0]
        st.markdown(
            f"- Largest segment: **{segment_name(result, int(largest['Cluster']))}** "
            f"({int(largest['Customers'])} customers)\n"
            f"- Highest spending: **{segment_name(result, int(top_spend['Cluster']))}** "
            f"(avg score {top_spend['Avg_Spending']:.0f})\n"
            f"- Features used: {', '.join(config.FEATURE_COLUMNS)}"
        )


def page_explorer() -> None:
    page_header("Dataset Explorer", "Preview, data quality checks and customer demographics.")

    st.subheader("Dataset preview")
    st.dataframe(raw_df.head(50), width="stretch", hide_index=True, height=280)

    rep = result.cleaning
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Rows", f"{rep.rows_before}", f"{rep.rows_after} after cleaning")
    with c2:
        metric_card("Missing values", f"{sum(rep.missing_values.values())}", "in required columns")
    with c3:
        metric_card("Duplicates", f"{rep.duplicate_rows + rep.duplicate_ids}",
                    "duplicate rows + repeated IDs")
    with c4:
        metric_card("Out-of-range rows", f"{rep.invalid_rows}", "removed during cleaning")

    st.write("")
    q1, q2 = st.columns(2)
    with q1:
        st.subheader("Data quality")
        st.dataframe(data_quality_summary(raw_df), width="stretch")
    with q2:
        st.subheader("Summary statistics")
        st.dataframe(data[config.FEATURE_COLUMNS].describe().round(2), width="stretch")

    st.subheader("Customer demographics")
    d1, d2 = st.columns(2)
    with d1:
        show_fig(viz.gender_chart(data))
    with d2:
        show_fig(viz.age_by_gender(data))
    a1, a2 = st.columns(2)
    with a1:
        show_fig(viz.histogram(data, config.AGE_COL, "Age distribution"))
    with a2:
        show_fig(viz.correlation_heatmap(data))

    st.subheader("Income and spending")
    h1, h2 = st.columns(2)
    with h1:
        show_fig(viz.histogram(data, config.INCOME_COL, "Annual income distribution"))
    with h2:
        show_fig(viz.histogram(data, config.SPENDING_COL, "Spending score distribution"))

    st.download_button("Download cleaned data (CSV)",
                       data[config.REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8"),
                       file_name="mall_customers_clean.csv", mime="text/csv")


def page_clusters() -> None:
    page_header("Cluster Analysis",
                "How the number of clusters was chosen, and how the customers group together.")
    sel = result.selection

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Elbow Method suggests", f"k = {sel.elbow_k}", "point of maximum curvature")
    with c2:
        metric_card("Best Silhouette Score", f"k = {sel.best_silhouette_k}",
                    f"score {sel.scores['silhouette'].max():.3f}")
    with c3:
        metric_card("Final model", f"k = {sel.chosen_k}",
                    f"Silhouette Score {result.silhouette:.3f}")

    st.write("")
    e1, e2 = st.columns(2)
    with e1:
        show_fig(viz.elbow_chart(sel.scores, sel.elbow_k, sel.chosen_k))
    with e2:
        show_fig(viz.silhouette_chart(sel.scores, sel.chosen_k))

    st.caption(
        "Inertia always falls as k grows; the elbow is where extra clusters stop paying off. "
        "The Silhouette Score (-1 to 1) measures how well each customer fits its own cluster "
        "compared with the nearest other cluster. The final k is the one with the highest "
        "Silhouette Score unless you choose a value in the sidebar."
    )
    with st.expander("Scores for every k"):
        st.dataframe(sel.scores.rename(columns={"k": "k", "inertia": "Inertia",
                                                "silhouette": "Silhouette"}).round(4),
                     hide_index=True, width="stretch")

    st.subheader("K-Means clusters")
    tabs = st.tabs(["Income vs Spending", "Age vs Spending", "Age vs Income"])
    pairs = [(config.INCOME_COL, config.SPENDING_COL), (config.AGE_COL, config.SPENDING_COL),
             (config.AGE_COL, config.INCOME_COL)]
    for tab, (x, y) in zip(tabs, pairs):
        with tab:
            show_fig(viz.cluster_scatter(data, x, y, result.segments, centres_frame(result),
                                         size=(10, 5)))
    st.caption("Large outlined markers are cluster centres. The model uses all three features "
               "together; each chart shows two of them.")


def page_segments() -> None:
    page_header("Customer Segments",
                "Average profile of each group, with descriptions based on the actual cluster values.")

    overall = {col: data[col].mean() for col in config.FEATURE_COLUMNS}
    show_fig(viz.profile_bars(result.profiles, overall))

    profiles = result.profiles.set_index("Cluster")
    cols = st.columns(2)
    for i, seg in enumerate(result.segments):
        cluster = seg["cluster"]
        if cluster not in profiles.index:
            continue
        prof = profiles.loc[cluster]
        with cols[i % 2]:
            st.markdown(
                f"<div class='segment-card'>"
                f"<p class='segment-title'><span class='swatch' "
                f"style='background:{viz.cluster_color(cluster)}'></span>"
                f"Cluster {cluster} · {seg['name']}</p>"
                f"<p class='segment-meta'>{int(prof['Customers'])} customers "
                f"({prof['Share']:.0%}) · {prof['Female_Share']:.0%} female</p>"
                f"<span class='tag'>Income: {seg['income_level']}</span>"
                f"<span class='tag'>Spending: {seg['spending_level']}</span>"
                f"<p style='margin-top:0.7rem'>{seg['description']}</p>"
                f"<p style='color:#444'><b>Suggested action:</b> {seg['strategy']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Avg age", f"{prof['Avg_Age']:.1f}")
            m2.metric("Avg income", f"${prof['Avg_Income']:.1f}k")
            m3.metric("Avg spending", f"{prof['Avg_Spending']:.1f}")
            with st.expander(f"View customers in cluster {cluster}"):
                st.dataframe(data[data["Cluster"] == cluster][config.REQUIRED_COLUMNS],
                             hide_index=True, width="stretch", height=240)

    st.subheader("Segment summary table")
    table = result.profiles.copy()
    table.insert(1, "Segment", table["Cluster"].map(lambda c: segment_name(result, c)))
    st.dataframe(
        table.rename(columns={"Avg_Age": "Avg age", "Avg_Income": "Avg income (k$)",
                              "Avg_Spending": "Avg spending", "Female_Share": "Female share"}),
        hide_index=True, width="stretch",
        column_config={
            "Avg age": st.column_config.NumberColumn(format="%.1f"),
            "Avg income (k$)": st.column_config.NumberColumn(format="%.1f"),
            "Avg spending": st.column_config.NumberColumn(format="%.1f"),
            "Female share": st.column_config.NumberColumn(format="percent"),
            "Share": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.download_button("Download clustered customers (CSV)",
                       data.to_csv(index=False).encode("utf-8"),
                       file_name="clustered_customers.csv", mime="text/csv")


def page_predict() -> None:
    page_header("Customer Prediction",
                "Enter a customer's details to find the segment they belong to.")

    age_lo, age_hi = config.VALID_RANGES[config.AGE_COL]
    inc_lo, inc_hi = config.VALID_RANGES[config.INCOME_COL]
    sp_lo, sp_hi = config.VALID_RANGES[config.SPENDING_COL]

    form_col, result_col = st.columns([1, 2])
    with form_col:
        with st.form("predict_form"):
            age = st.number_input("Age (years)", min_value=age_lo, max_value=age_hi,
                                  value=30, step=1)
            income = st.number_input("Annual income (k$)", min_value=float(inc_lo),
                                     max_value=float(inc_hi), value=60.0, step=1.0)
            spending = st.number_input("Spending score (1-100)", min_value=sp_lo,
                                       max_value=sp_hi, value=50, step=1)
            submitted = st.form_submit_button("Predict segment", type="primary",
                                              width="stretch")
        st.caption(f"Valid ranges: age {age_lo}-{age_hi}, income {inc_lo}-{inc_hi}k$, "
                   f"spending score {sp_lo}-{sp_hi}.")
        data_max_income = data[config.INCOME_COL].max()
        if income > data_max_income:
            st.warning(f"Income is above the highest value in the data "
                       f"(${data_max_income:.0f}k); the prediction is an extrapolation.")

    with result_col:
        # Remember the last prediction, but only for the model that made it
        # (switching data source or k must not show a stale result).
        model_key = id(result.model)
        if submitted:
            try:
                st.session_state["last_prediction"] = (model_key, predict_customer(
                    age, income, spending, result.model, result.scaler,
                    {"label_mapping": result.label_mapping, "segments": result.segments}))
            except InvalidInputError as exc:
                st.error(str(exc))
                return
        saved = st.session_state.get("last_prediction")
        if saved is None or saved[0] != model_key:
            st.info("Fill in the form and press **Predict segment**.")
            return
        pred = saved[1]
        cluster = pred["cluster"]
        st.markdown(
            f"<div class='result-card' style='--accent:{viz.cluster_color(cluster)}'>"
            f"<div class='metric-label'>Predicted segment</div>"
            f"<div class='metric-value'>Cluster {cluster} · {pred['segment']}</div>"
            f"<p style='margin:0.5rem 0'>{pred['description']}</p>"
            f"<p style='color:#444;margin:0'><b>Suggested action:</b> {pred['strategy']}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        highlight = pred["inputs"]
        show_fig(viz.cluster_scatter(data, config.INCOME_COL, config.SPENDING_COL,
                                     result.segments, centres_frame(result), highlight=highlight,
                                     title="Where this customer sits"))
        dist = pd.DataFrame(
            {"Cluster": list(pred["distances"].keys()),
             "Segment": [segment_name(result, c) for c in pred["distances"]],
             "Distance to centre (scaled)": list(pred["distances"].values())}
        ).sort_values("Distance to centre (scaled)")
        with st.expander("Distance to every cluster centre"):
            st.dataframe(dist.round(3), hide_index=True, width="stretch")


ROUTES = {
    "Dashboard Overview": page_overview,
    "Dataset Explorer": page_explorer,
    "Cluster Analysis": page_clusters,
    "Customer Segments": page_segments,
    "Customer Prediction": page_predict,
}
ROUTES[page]()
