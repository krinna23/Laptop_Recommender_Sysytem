import pandas as pd
import numpy as np
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

app = Flask(__name__)

# ──────────────────────────────────────────
# 1. LOAD & RENAME
# ──────────────────────────────────────────
df = pd.read_csv("laptops.csv")
df.columns = df.columns.str.strip()

df.rename(columns={
    "img_link": "IMAGE",
    "name": "PRODUCT",
    "price(in Rs.)": "PRICE",
    "processor": "PROCESSOR",
    "ram": "RAM",
    "os": "OS",
    "storage": "STORAGE",
    "display(in inch)": "DISPLAY",
    "rating": "RATING",
    "no_of_reviews": "REVIEWS"
}, inplace=True)

# ──────────────────────────────────────────
# 2. CLEAN
# ──────────────────────────────────────────
df["PRICE"] = pd.to_numeric(
    df["PRICE"].astype(str).str.replace(",", "").str.extract(r"(\d+)")[0],
    errors="coerce"
)
df.dropna(subset=["PRICE"], inplace=True)
df.reset_index(drop=True, inplace=True)          # clean integer index

df["BRAND"] = df["PRODUCT"].str.split().str[0].str.lower()

for col in ["BRAND", "PROCESSOR", "RAM", "STORAGE", "OS"]:
    df[col] = df[col].astype(str).str.lower().str.strip()

# ──────────────────────────────────────────
# 3. GROUPING HELPERS
# ──────────────────────────────────────────
def proc_group(p):
    p = p.lower()
    for tag in ["i3", "i5", "i7", "i9", "ryzen 5", "ryzen 7", "apple m1", "apple m2"]:
        if tag in p:
            return tag
    return "other"

def ram_group(r):
    for tag in ["32", "16", "8", "4"]:
        if tag in r:
            return f"{tag}GB"
    return "other"

def storage_group(s):
    if "1 tb" in s or "1tb" in s: return "1TB"
    if "512" in s: return "512GB"
    if "256" in s: return "256GB"
    return "other"

def price_group(p):
    if p < 30000:  return "Under 30K"
    if p < 50000:  return "30K-50K"
    if p < 70000:  return "50K-70K"
    if p < 100000: return "70K-1L"
    return "Above 1L"

df["PROC_GROUP"]    = df["PROCESSOR"].apply(proc_group)
df["RAM_GROUP"]     = df["RAM"].apply(ram_group)
df["STORAGE_GROUP"] = df["STORAGE"].apply(storage_group)
df["PRICE_RANGE"]   = df["PRICE"].apply(price_group)

# ──────────────────────────────────────────
# 4. CONTENT-BASED FEATURE MATRIX  (TF-IDF)
# ──────────────────────────────────────────
# Build a rich text "document" per laptop that captures all key attributes.
# TF-IDF on this corpus → cosine similarity with a user-query document.

def build_doc(row):
    """Concatenate weighted textual features for each laptop."""
    parts = [
        row["BRAND"] * 3,                  # brand repeated = higher weight
        row["PROC_GROUP"] * 3,
        row["RAM_GROUP"] * 2,
        row["STORAGE_GROUP"] * 2,
        row["PRICE_RANGE"],
        row["OS"],
    ]
    return " ".join(parts)

df["DOC"] = df.apply(build_doc, axis=1)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["DOC"])   # shape: (n_laptops, n_terms)

# ──────────────────────────────────────────
# 5. NUMERICAL SCORE HELPERS  (rating + reviews)
# ──────────────────────────────────────────
scaler = MinMaxScaler()
df["RATING"]  = pd.to_numeric(df["RATING"],  errors="coerce").fillna(0)
df["REVIEWS"] = pd.to_numeric(df["REVIEWS"], errors="coerce").fillna(0)

df[["RATING_NORM", "REVIEWS_NORM"]] = scaler.fit_transform(
    df[["RATING", "REVIEWS"]]
)
# Popularity score: weighted combo of rating & review count
df["POP_SCORE"] = 0.6 * df["RATING_NORM"] + 0.4 * df["REVIEWS_NORM"]

# ──────────────────────────────────────────
# 6. RECOMMENDATION ENGINE
# ──────────────────────────────────────────
def get_recommendations(brand, processor, ram, storage, price_val, top_n=30):
    """
    Content-Based Filtering:
      1. Build a query document from user selections (same vocab as laptop docs).
      2. Compute cosine similarity between query vector and all laptop vectors.
      3. Apply STRICT hard filters for each selected attribute.
      4. Blend cosine similarity with popularity score.
      5. Return top_n ranked results.
    """

    # ── 6a. Build query document ──────────────────────────────────────────────
    any_filter = any([brand, processor, ram, storage, price_val])

    if not any_filter:
        # No filters → return popularity-sorted full catalogue
        return df.sort_values("POP_SCORE", ascending=False).head(top_n)

    query_parts = []
    if brand:      query_parts.extend([brand] * 3)
    if processor:  query_parts.extend([processor] * 3)
    if ram:        query_parts.extend([ram] * 2)
    if storage:    query_parts.extend([storage] * 2)
    if price_val:  query_parts.append(price_val)

    query_doc   = " ".join(query_parts)
    query_vec   = vectorizer.transform([query_doc])         # (1, n_terms)

    # ── 6b. Cosine similarity with every laptop ───────────────────────────────
    cos_scores  = cosine_similarity(query_vec, tfidf_matrix).flatten()  # (n_laptops,)

    # ── 6c. STRICT hard filters — each selected filter MUST match ─────────────
    # Start with all True mask, then AND each active filter
    mask = pd.Series([True] * len(df), index=df.index)

    if brand:
        mask &= (df["BRAND"] == brand)

    if processor:
        mask &= (df["PROC_GROUP"] == processor)

    if ram:
        mask &= (df["RAM_GROUP"] == ram)

    if storage:
        mask &= (df["STORAGE_GROUP"] == storage)

    if price_val:
        mask &= (df["PRICE_RANGE"] == price_val)

    # ── 6d. Apply mask ────────────────────────────────────────────────────────
    filtered_df  = df[mask].copy()
    filtered_cos = cos_scores[mask]

    if filtered_df.empty:
        return pd.DataFrame()   # caller handles empty case

    # ── 6e. Normalize cosine scores within filtered set ───────────────────────
    cos_min, cos_max = filtered_cos.min(), filtered_cos.max()
    if cos_max > cos_min:
        cos_norm = (filtered_cos - cos_min) / (cos_max - cos_min)
    else:
        cos_norm = np.ones(len(filtered_cos))

    # ── 6f. Final blended score (70% content similarity + 30% popularity) ─────
    filtered_df = filtered_df.copy()
    filtered_df["COS_SCORE"]   = cos_norm
    filtered_df["FINAL_SCORE"] = (
        0.70 * filtered_df["COS_SCORE"] +
        0.30 * filtered_df["POP_SCORE"]
    )

    return (
        filtered_df
        .sort_values("FINAL_SCORE", ascending=False)
        .head(top_n)
    )

# ──────────────────────────────────────────
# 7. ROUTES
# ──────────────────────────────────────────
@app.route("/")
def home():
    brands = sorted(df["BRAND"].dropna().unique())
    return render_template(
        "index.html",
        results=df.sort_values("POP_SCORE", ascending=False).head(30).reset_index().to_dict(orient="records"),
        brands=brands,
        selected_brand="",
        selected_processor="",
        selected_ram="",
        selected_storage="",
        selected_price="",
        message="🟢 Showing all laptops sorted by popularity"
    )

@app.route("/recommend", methods=["POST"])
def recommend():
    brand     = request.form.get("brand", "").strip().lower()
    processor = request.form.get("processor", "").strip().lower()
    ram       = request.form.get("ram", "").strip()
    storage   = request.form.get("storage", "").strip()
    price_val = request.form.get("price", "").strip()

    # Normalise empties to None so engine logic is clean
    brand     = brand     or None
    processor = processor or None
    ram       = ram       or None
    storage   = storage   or None
    price_val = price_val or None

    results = get_recommendations(brand, processor, ram, storage, price_val)

    if results.empty:
        message = "⚠️ No laptops match all selected filters. Try removing one."
    else:
        active = [f for f in [brand, processor, ram, storage, price_val] if f]
        message = (
            f"🎯 {len(results)} laptops matched "
            f"({', '.join(active)}) — ranked by content similarity + popularity"
        )

    brands = sorted(df["BRAND"].dropna().unique())

    return render_template(
        "index.html",
        results=results.reset_index().to_dict(orient="records"),
        brands=brands,
        selected_brand=brand or "",
        selected_processor=processor or "",
        selected_ram=ram or "",
        selected_storage=storage or "",
        selected_price=price_val or "",
        message=message
    )

@app.route("/detail/<int:id>")
def detail(id):
    laptop = df.iloc[id]
    return render_template("detail.html", laptop=laptop)

@app.route("/compare", methods=["POST"])
def compare():
    ids     = request.form.getlist("compare")
    laptops = [df.iloc[int(i)] for i in ids]

    def score(l):
        s = 0
        if "i7" in l["PROCESSOR"]: s += 3
        if "i5" in l["PROCESSOR"]: s += 2
        if "16"  in l["RAM"]:      s += 3
        if "8"   in l["RAM"]:      s += 2
        s += float(l["PRICE"]) / 100000
        return s

    best = max(laptops, key=score)
    return render_template("compare.html", laptops=laptops, best=best)

if __name__ == "__main__":
    app.run(debug=True)
