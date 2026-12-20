"""Egypt Real Estate Market Intelligence - Streamlit version.
Run:  pip install -r requirements.txt  then  streamlit run app.py"""
from pathlib import Path
import json
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config("Egypt Real Estate", "🏙️", layout="wide")
CSV = Path(__file__).parent / "data" / "Egypt_Real_Estate_Cleaned.csv"
NUM = ["log_size", "bedrooms_n", "bathrooms_n"]
BIN = ["is_studio", "maid_room", "fully_finished", "semi_finished", "furnished", "sea_view", "garden", "pool", "resale", "ready_to_move"]
CAT = ["type", "region", "city", "sub_area", "compound", "payment_method"]
FEAT_NAMES = {"fully_finished": "Fully finished", "semi_finished": "Semi finished", "furnished": "Furnished", "sea_view": "Sea view",
              "garden": "Garden", "pool": "Pool", "resale": "Resale", "ready_to_move": "Ready to move", "maid_room": "Maid room", "is_studio": "Studio"}

@st.cache_data
def load():
    d = pd.read_csv(CSV); d["log_size"] = np.log(d.size_sqm); return d
df = load()

OUT = Path(__file__).parent / "model_outputs"
NEED = ["model_info.json", "model_comparison_results.csv", "cv_results_default.csv", "cv_results_tuned.csv", "feature_importance.csv", "test_predictions.csv"]
HAS_MODEL = all((OUT / f).exists() for f in NEED)
TEAL, AMBER, INDIGO, CORAL, GRAY = "#0F766E", "#F59E0B", "#4F46E5", "#E11D48", "#94A3B8"

@st.cache_data
def results():
    r = lambda f, **k: pd.read_csv(OUT / f, **k)
    return dict(info=json.load(open(OUT / "model_info.json")), test=r("model_comparison_results.csv", index_col=0), cvd=r("cv_results_default.csv", index_col=0),
                cvt=r("cv_results_tuned.csv", index_col=0), imp=r("feature_importance.csv"), pred=r("test_predictions.csv"), allp=r("test_preds_all_models.csv") if (OUT / "test_preds_all_models.csv").exists() else None)

@st.cache_resource(show_spinner="Training the final Gradient Boosting model on all listings (one time, ~10 s)...")
def train(_d):
    """Gradient Boosting (tuned settings from the notebook) fitted on all listings."""
    prep = ColumnTransformer([("n", StandardScaler(), NUM), ("b", "passthrough", BIN),
                              ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), CAT)])
    m = Pipeline([("prep", prep), ("m", HistGradientBoostingRegressor(learning_rate=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=42))])
    return m.fit(_d[NUM + BIN + CAT], np.log(_d.price_egp))

M = lambda v: f"{v/1e6:,.2f}M"
st.sidebar.title("🏙️ Egypt Real Estate")
page = st.sidebar.radio("Page", ["Executive overview", "Market analysis", "Location & investment", "Drivers", "Model comparison", "Feature importance", "Actual vs predicted", "Price estimator"])
top = df.region.value_counts().index[:7].tolist()
regs = st.sidebar.multiselect("Region filter", df.region.value_counts().index.tolist(), default=[], placeholder="All regions")
d = df[df.region.isin(regs)] if regs else df
st.sidebar.caption(f"{len(d):,} of {len(df):,} listings")

if page == "Executive overview":
    st.title("The market at a glance")
    c = st.columns(5)
    for col, (l, v) in zip(c, [("Listings", f"{len(d):,}"), ("Median price", M(d.price_egp.median())), ("Median price / sqm", f"{d.price_per_sqm.median()/1e3:.0f}K"),
                               ("Median size", f"{d.size_sqm.median():.0f} sqm"), ("Compounds", f"{d.compound.nunique():,}")]): col.metric(l, v)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(d.region.value_counts().head(10).iloc[::-1], orientation="h", title="Listings by region", labels={"value": "Listings", "index": ""}).update_layout(showlegend=False), width="stretch")
    b.plotly_chart(px.bar(d.type.value_counts().iloc[::-1], orientation="h", title="Listings by type", labels={"value": "Listings", "index": ""}).update_layout(showlegend=False), width="stretch")
    br = pd.cut(d.price_egp, [0, 3e6, 5e6, 8e6, 12e6, 20e6, 50e6, np.inf], labels=["<3M", "3-5M", "5-8M", "8-12M", "12-20M", "20-50M", ">50M"]).value_counts().sort_index()
    st.plotly_chart(px.bar(br, title="Listings by price bracket (EGP)", labels={"value": "Listings", "index": ""}).update_layout(showlegend=False), width="stretch")

elif page == "Market analysis":
    st.title("How price is structured and financed")
    s = d.groupby("region").agg(n=("price_egp", "size"), ppsqm=("price_per_sqm", "median"), price=("price_egp", "median"))
    s = s[s.n >= 50].sort_values("ppsqm")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(s.ppsqm / 1e3, orientation="h", title="Median price per sqm by region (K EGP)").update_layout(showlegend=False), width="stretch")
    hd = d[d.region.isin(top) & d.type.isin(d.type.value_counts().index[:7])]
    p, n = hd.pivot_table(index="region", columns="type", values="price_per_sqm", aggfunc="median"), hd.pivot_table(index="region", columns="type", values="price_per_sqm", aggfunc="size")
    b.plotly_chart(px.imshow((p.where(n >= 15) / 1e3).round(0), text_auto=True, aspect="auto", title="Price per sqm (K) - region x type (15+ listings)", color_continuous_scale="Blues"), width="stretch")
    inst = d.groupby("region").payment_method.apply(lambda x: (x == "Installments").mean() * 100)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(inst[inst.index.isin(s.index)].sort_values(), orientation="h", title="Installment listings (%)").update_layout(showlegend=False), width="stretch")
    dp = d[d.has_down_payment == 1].down_payment_pct.round().value_counts().head(8).sort_index()
    b.plotly_chart(px.bar(dp, title="Most common down payment (% of price)", labels={"value": "Listings", "index": "%"}).update_layout(showlegend=False), width="stretch")

elif page == "Location & investment":
    st.title("Where to look")
    cs = d.groupby("city").agg(n=("price_egp", "size"), ppsqm=("price_per_sqm", "median"), region=("region", lambda x: x.mode()[0])).query("n >= 50").reset_index()
    st.plotly_chart(px.scatter(cs, x="n", y=cs.ppsqm / 1e3, size="n", color="region", hover_name="city", log_x=True, title="Cities: listings vs median price per sqm (K EGP)", labels={"n": "Listings (log)", "y": "K EGP / sqm"}), width="stretch")
    lvl = st.radio("Level", ["city", "compound"], horizontal=True); direction = st.radio("Show", ["Most expensive", "Most affordable"], horizontal=True)
    r = d.groupby(lvl).agg(n=("price_egp", "size"), ppsqm=("price_per_sqm", "median"), region=("region", lambda x: x.mode()[0]))
    r = r[r.n >= (50 if lvl == "city" else 15)]
    r = r.sort_values("ppsqm", ascending=direction == "Most affordable").head(15).iloc[::-1].reset_index()
    st.plotly_chart(px.bar(r, x=r.ppsqm / 1e3, y=lvl, color="region", orientation="h", title=f"{direction} {lvl}s (K EGP / sqm)", labels={"x": "K EGP / sqm"}), width="stretch")

elif page == "Drivers":
    st.title("What moves the price")
    bd = d.groupby("bedrooms_n").agg(n=("price_egp", "size"), price=("price_egp", "median"))
    bd.index = ["Studio" if i == 0 else str(i) for i in bd.index]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(bd.price / 1e6, title="Median price by bedrooms (M EGP)").update_layout(showlegend=False), width="stretch")
    rows = []
    for f, n in FEAT_NAMES.items():
        w, wo = d[d[f] == 1].price_vs_segment, d[d[f] == 0].price_vs_segment
        if len(w) >= 100 and len(wo) >= 100: rows.append((n, (w.median() / wo.median() - 1) * 100))
    fp = pd.Series(dict(rows)).sort_values()
    b.plotly_chart(px.bar(fp, orientation="h", title="Price premium vs same type & region (%)").update_layout(showlegend=False), width="stretch")
    st.caption("Premium = median price-vs-segment with the feature divided by without it, minus 1 (same method as the notebook).")

elif page in ("Model comparison", "Feature importance", "Actual vs predicted"):
    if not HAS_MODEL:
        st.error("Model results not found. Run  python train_models.py  once (about 5 minutes), then refresh this page."); st.stop()
    R = results(); info, tt, cvd, cvt, imp, pr, allp = R["info"], R["test"], R["cvd"], R["cvt"], R["imp"], R["pred"], R["allp"]
    best = info["best_model"]; base = ["Global median", "Segment median x size"]
    clr = lambda idx, hl=None: [CORAL if n == hl else GRAY if n in base else TEAL for n in idx]
    def hbar(ser, title, fmt, hl=None):
        ser = ser.sort_values(ascending=title.startswith("Median error") is False)
        f = go.Figure(go.Bar(x=ser.values, y=ser.index, orientation="h", marker_color=clr(ser.index, hl), text=[fmt.format(v) for v in ser.values], textposition="outside"))
        return f.update_layout(title=title, height=380, margin=dict(l=10, r=40, t=50, b=10))
    if page == "Model comparison":
        st.title("Which model predicts prices best?")
        m = tt.loc[best]; c = st.columns(4)
        c[0].metric("Model used in the app", best); c[1].metric("Median error (test)", f"{m['Median error %']:.1f}%")
        c[2].metric("Within 20% of real price", f"{m['Within 20%']:.0f}%"); c[3].metric("R² (log)", f"{m['R2 (log)']:.2f}")
        st.caption(f"{info['trained_on_rows']:,} listings form {info.get('identical_home_groups', 16230):,} groups of identical homes. Split {info.get('train_rows', 14982):,} train / {info.get('test_rows', 3757):,} test, and identical homes never sit on both sides, so there is no leakage. Price is predicted on a log scale.")
        cvw = info.get("cv_winner", best)
        if cvw != best: st.info(f"{best} is the model used in this app. Cross-validation ranks {cvw} first, but the two are practically tied (gap smaller than the fold-to-fold spread).")
        t1, t2, t3, t4 = st.tabs(["Cross-validation", "Default vs tuned", "Test set (final exam)", "Accuracy curve"])
        with t1:
            st.write("5-fold cross-validation on the training data (gray = baselines).")
            a, b, c3 = st.columns(3)
            a.plotly_chart(hbar(cvd["Median error %"], "Median error % (lower is better)", "{:.1f}%"), width="stretch")
            b.plotly_chart(hbar(cvd["Within 20%"], "Within 20% of real price (higher is better)", "{:.0f}%"), width="stretch")
            c3.plotly_chart(hbar(cvd["R2 (log)"].clip(lower=0), "R² (higher is better)", "{:.2f}"), width="stretch")
            st.dataframe(cvd.round(3), width="stretch")
        with t2:
            ba = pd.DataFrame({"Default settings": cvd["RMSE (log)"].reindex(cvt.index), "Tuned settings": cvt["RMSE (log)"]})
            f = go.Figure([go.Bar(name=k, x=ba.index, y=ba[k], marker_color=col, text=ba[k].round(3), textposition="outside") for k, col in zip(ba.columns, [GRAY, TEAL])])
            st.plotly_chart(f.update_layout(barmode="group", title="Cross-validation RMSE (log): default vs tuned (lower is better)", height=430), width="stretch")
            gap = cvt["RMSE (log)"].iloc[1] - cvt["RMSE (log)"].iloc[0]; sp = cvt["RMSE spread (std)"].iloc[0]
            st.info(f"Best: {cvt.index[0]} (RMSE {cvt['RMSE (log)'].iloc[0]:.3f}); runner-up {cvt.index[1]} (gap {gap:.3f}). " + ("The gap is smaller than the fold-to-fold spread, so the top two are practically tied." if gap < sp else "The winner is clear."))
            st.dataframe(cvt.round(3), width="stretch")
        with t3:
            a, b, c3 = st.columns(3)
            a.plotly_chart(hbar(tt["Median error %"], "Median error % (lower is better)", "{:.1f}%", best), width="stretch")
            b.plotly_chart(hbar(tt["Within 20%"], "Within 20% of real price (higher is better)", "{:.0f}%", best), width="stretch")
            ml = tt[tt.Type == "Machine learning"]
            f = go.Figure([go.Bar(name="Training", x=ml.index, y=ml["Train R2 (log)"], marker_color=GRAY), go.Bar(name="Test", x=ml.index, y=ml["R2 (log)"], marker_color=TEAL)])
            c3.plotly_chart(f.update_layout(barmode="group", title="Overfitting check: R² train vs test", height=380, margin=dict(t=50)), width="stretch")
            seg = tt.loc["Segment median x size"]
            st.success(f"{best} reaches a median error of {tt.loc[best,'Median error %']:.1f}% on the untouched test set, {1-tt.loc[best,'RMSE (log)']/seg['RMSE (log)']:.0%} lower RMSE than the no-ML rule of thumb (segment median x size: {seg['Median error %']:.0f}%).")
            board = tt[["Type", "Median error %", "Within 10%", "Within 20%", "R2 (log)", "RMSE (log)", "MAE (M EGP)"]].copy()
            board["CV RMSE (log)"] = [cvt["RMSE (log)"].get(n, cvd["RMSE (log)"].get(n)) for n in board.index]; board.insert(0, "Rank", range(1, len(board) + 1))
            st.dataframe(board.round(3), width="stretch")
        with t4:
          if allp is None: st.info("Accuracy curve needs test_preds_all_models.csv (created by train_models.py).")
          else:
            act = np.exp(allp["actual_log"]); grid = np.linspace(0, 60, 121); f = go.Figure()
            for n in tt.index:
                e = np.abs(np.exp(allp[n]) - act) / act * 100
                f.add_trace(go.Scatter(x=grid, y=[(e <= g).mean() * 100 for g in grid], name=n, line=dict(width=4 if n == best else 2, dash="dash" if n in base else "solid")))
            st.plotly_chart(f.update_layout(title="How many predictions are good enough?", xaxis_title="Allowed error (%)", yaxis_title="% of test listings within that error", height=480), width="stretch")
    elif page == "Feature importance":
        st.title("What does the model rely on?")
        gtype = lambda f: "Number" if f in NUM else "Yes / no" if f in BIN else "Category"
        top12 = imp.head(12).iloc[::-1].assign(group=lambda x: x.feature.map(gtype))
        f = px.bar(top12, x="importance", y="feature", color="group", orientation="h", error_x="std", color_discrete_map={"Number": INDIGO, "Yes / no": AMBER, "Category": TEAL},
                   title=f"Top 12 features ({best}) - error increase when the column is shuffled", labels={"importance": "Increase in RMSE (log)"})
        st.plotly_chart(f.update_layout(height=520), width="stretch")
        pos = imp.importance.clip(lower=0); flags = ["fully_finished", "semi_finished", "furnished", "sea_view", "garden", "pool", "resale", "ready_to_move"]
        st.info(f"The top three columns are {imp.feature[0]}, {imp.feature[1]} and {imp.feature[2]}. The eight description features (finishing, furnishing, views...) together make up {pos[imp.feature.isin(flags)].sum()/pos.sum():.0%} of the total importance.")
        st.dataframe(imp.round(4), width="stretch", hide_index=True)
    else:
        st.title("How close are the predictions?")
        f1, f2 = st.columns(2)
        rs = f1.multiselect("Region", sorted(pr.region.unique()), placeholder="All regions"); ts = f2.multiselect("Type", sorted(pr.type.unique()), placeholder="All types")
        p = pr[pr.region.isin(rs)] if rs else pr; p = p[p.type.isin(ts)] if ts else p
        if len(p) == 0: st.warning("No test listings for this filter."); st.stop()
        c = st.columns(5)
        for col, (l, v) in zip(c, [("Median abs error", f"{p.abs_error_pct.median():.1f}%"), ("Median bias (signed)", f"{p.error_pct.median():+.1f}%"), ("Within 20% rate", f"{(p.abs_error_pct<=20).mean()*100:.0f}%"),
                                   ("Avg actual price", M(p.actual_price.mean())), ("Avg predicted price", M(p.predicted_price.mean()))]): col.metric(l, v)
        a, b = st.columns(2)
        lo_, hi_ = p.actual_price.min() * .85, p.actual_price.max() * 1.15
        f = px.scatter(p, x="actual_price", y="predicted_price", color="region", hover_data=["type", "city", "compound", "size_sqm"], log_x=True, log_y=True, opacity=.5, title=f"{best}: predicted vs real price (log scale)")
        for k, nm, dash in [(1, "Perfect", "solid"), (1.2, "+20%", "dash"), (.8, "-20%", "dash")]: f.add_trace(go.Scatter(x=[lo_, hi_], y=[lo_ * k, hi_ * k], mode="lines", name=nm, line=dict(color="black" if k == 1 else CORAL, dash=dash, width=1.5)))
        a.plotly_chart(f.update_layout(height=470), width="stretch")
        f = px.histogram(p.assign(e=p.error_pct.clip(-80, 120)), x="e", nbins=70, title="How big are the mistakes? (error %, clipped at -80/+120)", color_discrete_sequence=[INDIGO]).update_layout(height=470, xaxis_title="Error % = (predicted - real) / real")
        b.plotly_chart(f.add_vline(x=0, line_color="black").add_vline(x=p.error_pct.median(), line_color=CORAL, line_dash="dash"), width="stretch")
        pg = p.assign(g=pd.qcut(p.actual_price, 5, labels=["1 Cheapest", "2", "3", "4", "5 Priciest"], duplicates="drop")).groupby("g", observed=True).agg(median_error=("abs_error_pct", "median"), bias=("error_pct", "median")).reset_index()
        a, b, c3 = st.columns(3)
        a.plotly_chart(px.bar(pg, x="g", y=["median_error", "bias"], barmode="group", title="Error by price group (median error and signed bias, %)", labels={"g": "Price group", "value": "%"}), width="stretch")
        for col, k in ((b, "region"), (c3, "type")):
            v = p.groupby(k).agg(n=("abs_error_pct", "size"), e=("abs_error_pct", "median")).query("n >= 40").sort_values("e", ascending=False)
            col.plotly_chart(px.bar(v.e, orientation="h", title=f"Median error % by {k} (40+ test listings)").update_layout(showlegend=False), width="stretch")
        w = p.nlargest(10, "abs_error_pct")[["type", "region", "city", "compound", "size_sqm", "actual_price", "predicted_price", "error_pct"]].reset_index(drop=True)
        st.subheader("The 10 biggest mistakes"); st.caption("Worth checking: is the model wrong, or is the listing price odd?"); st.dataframe(w.round(1), width="stretch", hide_index=True)
        lo, hi = info["range_log_offsets"].values(); sm = pr.sample(150, random_state=42).assign(low=lambda x: x.predicted_price * np.exp(lo), high=lambda x: x.predicted_price * np.exp(hi)).sort_values("predicted_price").reset_index(drop=True)
        ins = (sm.actual_price >= sm.low) & (sm.actual_price <= sm.high)
        f = go.Figure([go.Scatter(x=sm.index, y=sm.high, line=dict(width=0), showlegend=False), go.Scatter(x=sm.index, y=sm.low, fill="tonexty", fillcolor="rgba(15,118,110,.2)", line=dict(width=0), name="80% range"),
                       go.Scatter(x=sm.index, y=sm.predicted_price, line=dict(color=TEAL, width=2), name="Predicted"), go.Scatter(x=sm.index[ins], y=sm.actual_price[ins], mode="markers", marker_color=INDIGO, name="Real (inside)"),
                       go.Scatter(x=sm.index[~ins], y=sm.actual_price[~ins], mode="markers", marker=dict(color=CORAL, symbol="x", size=9), name="Real (outside)")])
        st.plotly_chart(f.update_layout(title="Prediction ranges vs real prices (150 random test listings, log scale)", yaxis_type="log", height=450, xaxis_title="Sorted by predicted price"), width="stretch")
        cov = info.get("range_coverage_test") or float(((pr.actual_price >= pr.predicted_price * np.exp(lo)) & (pr.actual_price <= pr.predicted_price * np.exp(hi))).mean())
        st.info(f"The real price falls inside the 80% range for {cov:.1%} of all test listings (target 80%). The range is wide on purpose: it is the honest size of the uncertainty.")

else:
    st.title("Price estimator")
    model = train(df)
    if HAS_MODEL: _i = results()["info"]; lo, hi = _i["range_log_offsets"].values(); med_err, w20 = _i["test_metrics"]["Median error %"], _i["test_metrics"]["Within 20%"]
    else: lo, hi, med_err, w20 = -0.47, 0.43, 19.4, 51.0
    c1, c2, c3 = st.columns(3)
    reg = c1.selectbox("Region", df.region.value_counts().index, index=0)
    cities = df[df.region == reg].city.value_counts().index; city = c2.selectbox("City", cities)
    sc = df[(df.region == reg) & (df.city == city)]
    typ = c3.selectbox("Type", sc.type.value_counts().index)
    sc = sc[sc.type == typ]
    sub = st.selectbox("Sub area", ["(most common)"] + sc.sub_area.value_counts().index.tolist())
    comp = st.selectbox("Compound", [""] + sc.compound.value_counts().index.tolist())
    sc2 = sc[sc.compound == comp] if comp else sc
    c1, c2, c3, c4 = st.columns(4)
    size = c1.number_input("Size (sqm)", 15, 5000, int(sc2.size_sqm.median()))
    beds = c2.number_input("Bedrooms (0 = studio)", 0, 10, int(sc2.bedrooms_n.mode()[0])); baths = c3.number_input("Bathrooms", 1, 10, int(sc2.bathrooms_n.mode()[0]))
    pay = c4.selectbox("Payment", ["Cash", "Installments"])
    flags = st.multiselect("Features", [f for f in BIN if f != "is_studio"], format_func=FEAT_NAMES.get)
    if st.button("Estimate", type="primary"):
        sa = sc2.sub_area.mode()[0] if sub == "(most common)" else sub
        row = {c: 0 for c in BIN} | {f: 1 for f in flags} | {"log_size": np.log(size), "bedrooms_n": beds, "bathrooms_n": baths, "is_studio": int(beds == 0),
               "type": typ, "region": reg, "city": city, "sub_area": sa, "compound": comp or sc2.compound.mode()[0], "payment_method": pay}
        lp = model.predict(pd.DataFrame([row])[NUM + BIN + CAT])[0]; e = np.exp(lp)
        st.metric("Estimated asking price", f"{M(e)} EGP", f"{e/size:,.0f} EGP per sqm", delta_color="off")
        st.write(f"**80% range:** {M(np.exp(lp+lo))} to {M(np.exp(lp+hi))} EGP")
        seg = df[(df.region == reg) & (df.type == typ)].price_per_sqm
        st.caption(f"Median {typ.lower()} in {reg}: {seg.median():,.0f} EGP/sqm ({len(seg):,} listings). On unseen listings this model is typically {med_err:.0f}% off, and {w20:.0f}% land within 20%. Statistical estimate from asking prices, not a valuation.")
