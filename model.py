"""
DU4 - predikce ceny prazskych bytu
Model: LightGBM na logaritmu ceny + inzenyrske features + textova TF-IDF/SVD slozka
       + cena za m2 v okoli (K nejblizsich bytu).
Metrika: MAPE (stredni absolutni procentualni chyba).
"""
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import lightgbm as lgb

TRAIN = "appartments_train.csv"
TEST = "appartments_test.csv"
OUT = "submission.csv"
SEED = 42
K_NEIGHBORS = 20

# ----------------------------------------------------------------------------
# Naceni dat
# ----------------------------------------------------------------------------
train = pd.read_csv(TRAIN)
test = pd.read_csv(TEST)
y = train["price"].values.astype(float)
y_log = np.log(y)
log_ppm2 = np.log(y / train["area"].values)

# ----------------------------------------------------------------------------
# Pomocne parsovaci funkce
# ----------------------------------------------------------------------------

def parse_district(address):
    if not isinstance(address, str):
        return np.nan
    m = re.search(r"Praha\s+(\d{1,2})", address)
    return int(m.group(1)) if m else np.nan


def parse_cadastre(address):
    if not isinstance(address, str):
        return "Neznama"
    parts = re.split(r"\s*-\s*", address)
    return parts[-1].strip() if len(parts) > 1 else "Neznama"


def parse_street(address):
    if not isinstance(address, str):
        return "Neznama"
    return address.split(",")[0].strip().lower()


def parse_layout(layout):
    if not isinstance(layout, str):
        return np.nan, np.nan
    m = re.match(r"(\d+)\s*\+\s*(kk|\d+)", layout.strip().lower())
    if not m:
        return np.nan, np.nan
    return int(m.group(1)), (1 if m.group(2) == "kk" else 0)


TEXT_KEYWORDS = {
    "luxus": r"luxus|prestiž|exkluziv",
    "rekonstrukce": r"rekonstru|renovac",
    "novostavba": r"novostavb|nový byt|develop",
    "panel": r"panel",
    "cihla": r"cihl",
    "terasa": r"teras",
    "balkon": r"balkon|lodži",
    "zahrada": r"zahrad",
    "sklep": r"sklep|sklepn",
    "garaz": r"garáž|garaz|parkovac",
    "metro": r"metr[oa]|metro",
    "centrum": r"centr[ua]|centrum",
    "klid": r"klidn|tich",
    "vyhled": r"výhled|vyhled",
    "investice": r"investic|výnos|vynos",
    "podkrovni": r"podkrov|atypick",
}


def build_features(df):
    f = pd.DataFrame(index=df.index)

    f["area"] = df["area"]
    f["log_area"] = np.log1p(df["area"])
    f["floor"] = df["floor"]
    f["total_floors"] = df["total_floors"]
    f["floor_ratio"] = df["floor"] / df["total_floors"].replace(0, np.nan)
    f["is_top_floor"] = (df["floor"] == df["total_floors"]).astype(float)
    f["is_ground"] = (df["floor"] == 0).astype(float)

    for c in ["cellar_area", "balcony_area", "garden_area"]:
        f[c] = df[c].fillna(0)
    f["parking"] = df["parking"].fillna(0)
    f["effective_area"] = (
        df["area"]
        + 0.5 * df["balcony_area"].fillna(0)
        + 0.3 * df["cellar_area"].fillna(0)
        + 0.1 * df["garden_area"].fillna(0)
    )
    f["extra_area"] = f["effective_area"] - df["area"]

    lay = df["layout"].apply(parse_layout)
    f["rooms"] = [x[0] for x in lay]
    f["is_kk"] = [x[1] for x in lay]
    f["area_per_room"] = df["area"] / f["rooms"]

    f["gps_lat"] = df["gps_lat"]
    f["gps_lon"] = df["gps_lon"]
    f["dist_center"] = np.sqrt(
        ((df["gps_lat"] - 50.0875) * 111.0) ** 2
        + ((df["gps_lon"] - 14.4213) * 111.0 * np.cos(np.radians(50.08))) ** 2
    )
    f["district"] = df["address"].apply(parse_district)
    f["cadastre"] = df["address"].apply(parse_cadastre)
    f["street"] = df["address"].apply(parse_street)

    for c in df.columns:
        if c.startswith("poi_"):
            f[c] = df[c]
    f["poi_total_count"] = df[[c for c in df.columns if c.endswith("_count")]].sum(axis=1)
    f["poi_mean_nearest"] = df[[c for c in df.columns if c.endswith("_nearest")]].mean(axis=1)

    fs = pd.to_datetime(df["first_seen"], errors="coerce")
    ls = pd.to_datetime(df["last_seen"], errors="coerce")
    f["seen_days"] = (ls - fs).dt.days
    f["seen_month"] = fs.dt.month
    f["seen_dayofyear"] = fs.dt.dayofyear

    f["construction"] = df["construction"].fillna("Neznama").astype(str)
    f["condition"] = df["condition"].fillna("Neznamy").astype(str)
    f["ownership"] = df["ownership"].fillna("Nezname").astype(str)
    f["elevator"] = df["elevator"].fillna("Neznamy").astype(str)
    f["layout_raw"] = df["layout"].fillna("Neznamy").astype(str)

    txt = df["text"].fillna("").str.lower()
    for name, pat in TEXT_KEYWORDS.items():
        f["txt_" + name] = txt.str.contains(pat, regex=True).astype(float)
    f["txt_len"] = df["text"].fillna("").str.len()
    f["txt_words"] = df["text"].fillna("").str.split().str.len()

    return f


DIST_MATRIX = None


def add_text_svd(f_train, f_test, n_components=60):
    all_text = pd.concat(
        [train["text"].fillna(""), test["text"].fillna("")], ignore_index=True
    )
    tfidf = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=5, max_df=0.9,
        max_features=60000, sublinear_tf=True,
    )
    X_all = tfidf.fit_transform(all_text)
    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    Z_all = svd.fit_transform(X_all)
    cols = [f"svd_{i}" for i in range(n_components)]
    Z_tr = pd.DataFrame(Z_all[: len(train)], columns=cols, index=f_train.index)
    Z_te = pd.DataFrame(Z_all[len(train):], columns=cols, index=f_test.index)
    return pd.concat([f_train, Z_tr], axis=1), pd.concat([f_test, Z_te], axis=1)


def coords_of(df):
    lon = df["gps_lon"].values * np.cos(np.radians(50.08))
    return np.c_[df["gps_lat"].values, lon]


def knn_price_features(ref_coords, ref_log_ppm2, query_coords, k=K_NEIGHBORS, same_set=False):
    """Cena za m2 K nejblizsich bytu. same_set=True -> vynecha se vlastni bod."""
    nn = NearestNeighbors(n_neighbors=k + (1 if same_set else 0)).fit(ref_coords)
    dist, idx = nn.kneighbors(query_coords)
    if same_set:
        dist, idx = dist[:, 1:], idx[:, 1:]
    vals = ref_log_ppm2[idx]
    return np.c_[vals.mean(1), np.median(vals, 1), dist.mean(1), dist[:, -1]]


CAT_COLS = ["construction", "condition", "ownership", "elevator",
            "layout_raw", "cadastre", "street"]

X = build_features(train)
X_test = build_features(test)
X, X_test = add_text_svd(X, X_test)

for c in CAT_COLS:
    cats = pd.Categorical(pd.concat([X[c], X_test[c]])).categories
    X[c] = pd.Categorical(X[c], categories=cats)
    X_test[c] = pd.Categorical(X_test[c], categories=cats)

coords_train = coords_of(train)
coords_test = coords_of(test)

KNN_COLS = ["knn_ppm2_mean", "knn_ppm2_median", "knn_dist_mean", "knn_dist_max"]

# ----------------------------------------------------------------------------
# LightGBM + K-fold CV (KNN features se pocitaji uvnitr foldu, bez uniku)
# ----------------------------------------------------------------------------
params = dict(
    objective="regression",
    metric="mape",
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=20,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    n_estimators=6000,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)

def run_cv():
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    best_iters = []
    for tr_idx, va_idx in kf.split(X):
        X_tr = X.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()

        ref_coords = coords_train[tr_idx]
        ref_log_ppm2 = log_ppm2[tr_idx]
        knn_tr = knn_price_features(ref_coords, ref_log_ppm2, ref_coords, same_set=True)
        knn_va = knn_price_features(ref_coords, ref_log_ppm2, coords_train[va_idx])
        for j, c in enumerate(KNN_COLS):
            X_tr[c] = knn_tr[:, j]
            X_va[c] = knn_va[:, j]

        dtrain = lgb.Dataset(X_tr, label=y_log[tr_idx], categorical_feature=CAT_COLS)
        dvalid = lgb.Dataset(X_va, label=y_log[va_idx], categorical_feature=CAT_COLS)
        model = lgb.train(
            params, dtrain, valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(300, verbose=False)],
        )
        best_iters.append(model.best_iteration)
        oof[va_idx] = np.exp(model.predict(X_va, num_iteration=model.best_iteration))

    mape = np.mean(np.abs(oof - y) / y) * 100
    print(f"CV MAPE: {mape:.3f} %")
    print("best iters:", best_iters)
    return mape, best_iters


def train_final(n_rounds):
    knn_all = knn_price_features(coords_train, log_ppm2, coords_train, same_set=True)
    knn_test = knn_price_features(coords_train, log_ppm2, coords_test)
    X_full = X.copy()
    X_test_full = X_test.copy()
    for j, c in enumerate(KNN_COLS):
        X_full[c] = knn_all[:, j]
        X_test_full[c] = knn_test[:, j]

    final_params = dict(params)
    final_params.pop("metric", None)
    dtrain_all = lgb.Dataset(X_full, label=y_log, categorical_feature=CAT_COLS)
    final_model = lgb.train(final_params, dtrain_all, num_boost_round=n_rounds)
    pred_test = np.exp(final_model.predict(X_test_full))

    sub = pd.DataFrame({"id": test["id"].astype(int), "price": pred_test})
    sub.to_csv(OUT, index=False)
    print(f"Ulozeno {OUT}: {len(sub)} radku")
    print(sub.head())
    print("rozsah predikci (Kc):", int(pred_test.min()), "-", int(pred_test.max()))
    return pred_test


if __name__ == "__main__":
    _, best_iters = run_cv()
    train_final(int(np.mean(best_iters) * 1.1))
