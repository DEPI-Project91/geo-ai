"""Re-creates the modeling notebook results (Untitled33) and saves them to model_outputs/.
Run once:  python train_models.py     (about 5-8 minutes; it is resumable)
The Streamlit app reads these files, so the pages open instantly."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
T0 = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
HERE = Path(__file__).parent; OUT = HERE / "model_outputs"; OUT.mkdir(exist_ok=True); SEED = 42
APP_MODEL = "Gradient Boosting"   # the model used by the app pages and the price estimator

data = pd.read_csv(HERE / "data" / "Egypt_Real_Estate_Cleaned.csv"); data["log_size"] = np.log(data.size_sqm)
NUMERIC = ["log_size", "bedrooms_n", "bathrooms_n"]
BINARY = ["is_studio", "maid_room", "fully_finished", "semi_finished", "furnished", "sea_view", "garden", "pool", "resale", "ready_to_move"]
CATEGORY = ["type", "region", "city", "sub_area", "compound", "payment_method"]
FEATURES = NUMERIC + BINARY + CATEGORY
X, y = data[FEATURES], np.log(data.price_egp)
groups = pd.factorize(data[["price_egp", "size_sqm", "type", "bedrooms_n", "bathrooms_n"]].astype(str).agg("|".join, axis=1))[0]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
X_train, X_test, y_train, y_test, g_train = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups[tr]

def make_pipeline(m):
    prep = ColumnTransformer([("numbers", StandardScaler(), NUMERIC), ("yes_no", "passthrough", BINARY),
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), CATEGORY)])
    return Pipeline([("prepare", prep), ("model", m)])

def get_metrics(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp); a, p = np.exp(yt), np.exp(yp); e = np.abs(p - a) / a
    return {"R2 (log)": 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2), "RMSE (log)": np.sqrt(np.mean((yt - yp) ** 2)),
            "Median error %": np.median(e) * 100, "Within 10%": np.mean(e <= .1) * 100, "Within 20%": np.mean(e <= .2) * 100, "MAE (M EGP)": np.mean(np.abs(p - a)) / 1e6}

def cross_validate_model(model):
    rows = []
    for fi, ci in GroupKFold(n_splits=5).split(X_train, y_train, g_train):
        m = clone(model).fit(X_train.iloc[fi], y_train.iloc[fi]); rows.append(get_metrics(y_train.iloc[ci], m.predict(X_train.iloc[ci])))
    return pd.DataFrame(rows)

class GlobalMedianBaseline(BaseEstimator, RegressorMixin):
    def fit(self, X, y): self.value_ = float(np.median(y)); return self
    def predict(self, X): return np.full(len(X), self.value_)
class SegmentMedianBaseline(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        lp = pd.Series(np.asarray(y) - X["log_size"].to_numpy(), index=X.index)
        self.by_both_ = lp.groupby([X["type"], X["region"]]).median(); self.by_type_ = lp.groupby(X["type"]).median(); self.overall_ = float(lp.median()); return self
    def predict(self, X):
        g = [self.by_both_.get((t, r), self.by_type_.get(t, self.overall_)) for t, r in zip(X["type"], X["region"])]
        return X["log_size"].to_numpy() + np.array(g)

baselines = {"Global median": GlobalMedianBaseline(), "Segment median x size": SegmentMedianBaseline()}
default_ml = {"Linear Regression": make_pipeline(LinearRegression()), "Ridge Regression": make_pipeline(Ridge(alpha=3.0)),
  "Decision Tree": make_pipeline(DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=SEED)),
  "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.4, n_jobs=-1, random_state=SEED)),
  "Gradient Boosting": make_pipeline(HistGradientBoostingRegressor(learning_rate=.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=SEED))}
# best settings found by the notebook's GridSearchCV (cell 9)
tuned_ml = {"Linear Regression": default_ml["Linear Regression"], "Ridge Regression": clone(default_ml["Ridge Regression"]).set_params(model__alpha=1),
  "Decision Tree": clone(default_ml["Decision Tree"]).set_params(model__max_depth=12, model__min_samples_leaf=10),
  "Random Forest": clone(default_ml["Random Forest"]).set_params(model__max_features=0.3, model__min_samples_leaf=1),
  "Gradient Boosting": clone(default_ml["Gradient Boosting"]).set_params(model__learning_rate=0.1, model__max_leaf_nodes=31)}

def cv_table(models, name_file):
    f = OUT / name_file
    if f.exists(): return pd.read_csv(f, index_col=0)
    rows, det = {}, {}
    for n, m in models.items():
        if time.time() - T0 > BUDGET: print("budget reached, run again"); sys.exit(0)
        s = cross_validate_model(m); rows[n] = s.mean(); rows[n]["RMSE spread (std)"] = s["RMSE (log)"].std(); print(name_file, n, f"{time.time()-T0:.0f}s", flush=True)
    t = pd.DataFrame(rows).T.sort_values("RMSE (log)"); t.round(4).to_csv(f); return t

def stage_cv(models, name_file):
    f = OUT / name_file
    if f.exists(): return
    part = OUT / (name_file + ".part.json"); done = json.load(open(part)) if part.exists() else {}
    for n, m in models.items():
        if n in done: continue
        if time.time() - T0 > BUDGET: print("budget reached, run again"); sys.exit(0)
        s = cross_validate_model(m); done[n] = {**s.mean().to_dict(), "RMSE spread (std)": float(s["RMSE (log)"].std())}
        json.dump(done, open(part, "w")); print(name_file, n, f"{time.time()-T0:.0f}s", flush=True)
    pd.DataFrame(done).T.sort_values("RMSE (log)").round(4).to_csv(f); part.unlink()

stage_cv({**baselines, **default_ml}, "cv_results_default.csv")
stage_cv(tuned_ml, "cv_results_tuned.csv")
cv_tuned = pd.read_csv(OUT / "cv_results_tuned.csv", index_col=0); best_name = cv_tuned.index[0]
print("best by CV:", best_name, "| model used in the app:", APP_MODEL)

if not (OUT / "model_comparison_results.csv").exists():
    rows, preds = [], {"actual_log": y_test.to_numpy()}
    for n, m in {**baselines, **tuned_ml}.items():
        f = clone(m).fit(X_train, y_train); p = f.predict(X_test); preds[n] = p
        r = get_metrics(y_test, p); r["Train R2 (log)"] = get_metrics(y_train, f.predict(X_train))["R2 (log)"]; r["Model"] = n; rows.append(r)
        if n == APP_MODEL: best_fit, best_pred = f, p
        print("test", n, f"{time.time()-T0:.0f}s", flush=True)
    tt = pd.DataFrame(rows).set_index("Model").sort_values("RMSE (log)"); tt["Type"] = ["Baseline" if n in baselines else "Machine learning" for n in tt.index]
    pd.DataFrame(preds).round(5).to_csv(OUT / "test_preds_all_models.csv", index=False)
    a, p = np.exp(y_test.to_numpy()), np.exp(best_pred); td = data.iloc[te]
    res = pd.DataFrame({"actual_price": a, "predicted_price": p, "error_pct": (p - a) / a * 100, "abs_error_pct": np.abs(p - a) / a * 100,
        "type": td.type.to_numpy(), "region": td.region.to_numpy(), "city": td.city.to_numpy(), "compound": td.compound.to_numpy(), "size_sqm": td.size_sqm.to_numpy()})
    res.round(2).to_csv(OUT / "test_predictions.csv", index=False); tt.round(4).to_csv(OUT / "model_comparison_results.csv")
    if time.time() - T0 > BUDGET: print("budget reached, run again"); sys.exit(0)
    sample = X_test.sample(min(2000, len(X_test)), random_state=SEED)
    perm = permutation_importance(best_fit, sample, y_test.loc[sample.index], scoring="neg_root_mean_squared_error", n_repeats=5, random_state=SEED, n_jobs=1)
    pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean, "std": perm.importances_std}).sort_values("importance", ascending=False).round(5).to_csv(OUT / "feature_importance.csv", index=False)
    print("importance done", f"{time.time()-T0:.0f}s", flush=True)

if not (OUT / "model_info.json").exists():
    if time.time() - T0 > BUDGET: print("budget reached, run again"); sys.exit(0)
    oof = cross_val_predict(clone(tuned_ml[APP_MODEL]), X_train, y_train, cv=GroupKFold(n_splits=5), groups=g_train)
    lo, hi = np.percentile(y_train.to_numpy() - oof, [10, 90]); res = pd.read_csv(OUT / "test_predictions.csv"); tt = pd.read_csv(OUT / "model_comparison_results.csv", index_col=0)
    ap = np.log(res.predicted_price); cov = ((np.log(res.actual_price) >= ap + lo) & (np.log(res.actual_price) <= ap + hi)).mean()
    json.dump({"best_model": APP_MODEL, "cv_winner": best_name, "range_log_offsets": {"low_10th_percentile": float(lo), "high_90th_percentile": float(hi)}, "range_coverage_test": float(cov),
               "trained_on_rows": len(data), "train_rows": len(tr), "test_rows": len(te), "identical_home_groups": int(groups.max() + 1),
               "test_metrics": {k: float(v) for k, v in tt.loc[APP_MODEL].items() if k != "Type"}}, open(OUT / "model_info.json", "w"), indent=2)
print("ALL DONE", f"{time.time()-T0:.0f}s")
