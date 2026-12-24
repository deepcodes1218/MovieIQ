"""Run with: python -m streamlit run MovieIQ.py"""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from movieiq_analysis import (
    FEATURES, NAMES, load_data, filter_data, genre_summary, stats_tests, train_model,
    plot_budget, plot_genres, plot_features, plot_correlation, plot_confusion, plot_importance)

st.set_page_config(page_title="MovieIQ | Film Success Analytics", page_icon="🎬", layout="wide")

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_model():
    return train_model(get_data())

def show_chart(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)

def conclusion(p):
    return "Reject H₀ at α = 0.05" if p < .05 else "Fail to reject H₀ at α = 0.05"

df = get_data()
model, metrics, cm, importance = get_model()
all_genres = sorted(set(df.genre_list.explode()))
st.sidebar.title("MovieIQ")
st.sidebar.caption("Explore the movie dataset")
chosen = st.sidebar.multiselect("Genre", all_genres, default=all_genres)
minimum = st.sidebar.slider("Minimum vote average", 0.0, 10.0, 0.0, 0.1)
filtered = filter_data(df, chosen, minimum)
st.sidebar.caption(f"Showing {len(filtered):,} of {len(df):,} movies")
st.sidebar.info("Filters affect the EDA and statistical tests, not the trained model or test metrics.")

st.title("MovieIQ")
st.caption("Film success analytics • Exploratory analysis and Random Forest classification")
st.markdown("A movie is successful in this project when its recorded revenue exceeds its budget.")
eda, stats, evaluation, prediction_tab = st.tabs(["Explore movies", "Statistical tests", "Model performance", "Predict success"])

with eda:
    if filtered.empty:
        st.warning("No movies match these filters. Select more genres or lower the minimum vote average.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Movies", f"{len(filtered):,}")
        c2.metric("Success rate", f"{filtered.success.mean():.1%}")
        c3.metric("Mean vote", f"{filtered.vote_average.mean():.2f}/10")
        c4.metric("Mean revenue", f"{filtered.revenue.mean()/1e6:.1f}M")
        st.subheader("Budget and financial outcome")
        show_chart(plot_budget(filtered))
        st.caption("Dashed line: revenue equals budget. Amounts are in millions of the dataset's unspecified currency units.")
        st.subheader("Genre trends")
        show_chart(plot_genres(filtered))
        st.dataframe(genre_summary(filtered).assign(success_rate=lambda x: (100*x.success_rate).round(1)).rename(
            columns={"movies":"Movies", "success_rate":"Success (%)"}), width="stretch")
        st.subheader("Performance indicators")
        show_chart(plot_features(filtered))
        show_chart(plot_correlation(filtered))
        st.caption("Pearson correlations are descriptive and do not establish causation. Revenue and success are excluded from model inputs.")
        with st.expander("View matching movies"):
            st.dataframe(filtered[["title","budget","revenue","popularity","runtime","vote_average","primary_genre","success"]], hide_index=True, width="stretch")

with stats:
    st.subheader("Hypothesis tests • current filtered data")
    st.markdown("Significance threshold: **α = 0.05**. Results are exploratory.")
    t, chi, table = stats_tests(filtered)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Welch's independent-samples t-test")
        st.caption("H₀: mean popularity is equal for successful and unsuccessful movies.")
        if t:
            st.metric("p-value", f"{t['p']:.4g}")
            st.write(f"t-statistic: {t['t']:.3f}")
            st.write(f"Mean popularity: success {t['success_mean']:.2f} vs failure {t['failure_mean']:.2f}.")
            st.write(conclusion(t["p"]))
        else:
            st.warning("At least two movies in each outcome group are required.")
    with right:
        st.markdown("#### Chi-square test of independence")
        st.caption("H₀: primary genre and success are independent.")
        if chi:
            st.metric("p-value", f"{chi['p']:.4g}")
            st.write(f"χ² = {chi['chi2']:.3f}; degrees of freedom = {chi['dof']}.")
            st.write(conclusion(chi["p"]))
            if chi["small_expected_pct"] > 20 or chi["min_expected"] < 1:
                st.warning("Sparse expected counts: interpret this result cautiously.")
        else:
            st.warning("At least two genres and both success groups are required.")
    if not table.empty:
        st.dataframe(table.rename(columns={0:"Failure", 1:"Success"}), width="stretch")
    st.caption("A p-value is the probability, assuming the null hypothesis and test assumptions, of seeing a result at least as extreme as the observed one. It is not the probability the null is true.")

with evaluation:
    st.subheader("Random Forest • fixed held-out test set")
    st.caption(f"80/20 stratified split • {metrics['train_size']:,} training films • {metrics['test_size']:,} test films • 200 trees")
    a,b,c,d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b.metric("Precision (success)", f"{metrics['precision']:.1%}")
    c.metric("Recall (success)", f"{metrics['recall']:.1%}")
    d.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}")
    st.info(f"Always predicting the majority class yields {metrics['baseline_accuracy']:.1%} test accuracy. High accuracy alone is not proof of good predictions.")
    left,right = st.columns(2)
    with left:
        show_chart(plot_confusion(cm))
    with right:
        show_chart(plot_importance(importance))
    st.caption("Genre importance sums its one-hot columns. Importances reflect split usefulness, not causal effects.")
    st.write("Inputs: budget, popularity, runtime, average vote and primary genre. Revenue defines the target and is intentionally excluded.")

with prediction_tab:
    st.subheader("Estimate a movie's success")
    st.write("Enter movie information in the same units and ranges used in the training data.")
    with st.form("prediction"):
        left,right = st.columns(2)
        with left:
            budget_m = st.number_input("Budget (millions, dataset units)", min_value=1.0, max_value=200.0, value=100.0, step=1.0)
            runtime = st.number_input("Runtime (minutes)", min_value=80, max_value=179, value=120)
            genre = st.selectbox("Primary genre", all_genres)
        with right:
            popularity = st.slider("Popularity score", 1.0, 100.0, 50.0)
            vote = st.slider("Average vote", 3.0, 9.0, 6.0, .1)
        submitted = st.form_submit_button("Predict success", type="primary")
    if submitted:
        inputs = pd.DataFrame([{"budget": budget_m*1e6, "popularity": popularity, "runtime": runtime,
                               "vote_average": vote, "primary_genre": genre}], columns=FEATURES)
        pred = int(model.predict(inputs)[0])
        prob = float(model.predict_proba(inputs)[0, 1])
        if pred:
            st.success("Prediction: Successful")
        else:
            st.warning("Prediction: Unsuccessful")
        st.metric("Model-estimated success probability", f"{prob:.1%}")
        st.progress(prob)
    st.caption("Educational demonstration, not an investment forecast. Vote and popularity may be recorded after release, and this probability is not calibrated. The source's movie titles are generic placeholders; real-world generalization is not established.")
