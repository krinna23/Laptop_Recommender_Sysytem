import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------- LOAD ----------------
df = pd.read_csv("laptops.csv")
df.columns = df.columns.str.strip()

# ---------------- CLEAN ----------------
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

# Clean price
df["PRICE"] = pd.to_numeric(
    df["PRICE"].astype(str).str.replace(",", "").str.extract("(\d+)")[0],
    errors="coerce"
)

df.fillna("", inplace=True)

# Brand
df["BRAND"] = df["PRODUCT"].str.split().str[0].str.lower()

# Lowercase
for col in ["BRAND", "PROCESSOR", "RAM", "STORAGE", "OS"]:
    df[col] = df[col].astype(str).str.lower()

# ---------------- TF-IDF ----------------
df["TAGS"] = (
    df["BRAND"] + " " +
    df["PROCESSOR"] + " " +
    df["RAM"] + " " +
    df["STORAGE"] + " " +
    df["OS"]
)

vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform(df["TAGS"])
similarity = cosine_similarity(vectors)

# ---------------- HOME ----------------
@app.route("/")
def home():
    brands = sorted(df["BRAND"].unique())

    return render_template(
        "index.html",
        results=df.reset_index().to_dict(orient="records"),
        brands=brands,
        selected=None,

        selected_brand="",
        selected_processor="",
        selected_ram="",
        selected_storage="",
        selected_price=""
    )

# ---------------- RECOMMEND ----------------
@app.route("/recommend", methods=["POST"])
def recommend():

    brand = request.form.get("brand", "")
    processor = request.form.get("processor", "")
    ram = request.form.get("ram", "")
    storage = request.form.get("storage", "")
    price = request.form.get("price", "")

    filtered = df.copy()

    # Apply filters
    if brand:
        filtered = filtered[filtered["BRAND"] == brand]

    if processor:
        filtered = filtered[filtered["PROCESSOR"].str.contains(processor)]

    if ram:
        filtered = filtered[filtered["RAM"].str.contains(ram)]

    if storage:
        filtered = filtered[filtered["STORAGE"].str.contains(storage)]

    if price:
        if price == "under30":
            filtered = filtered[filtered["PRICE"] < 30000]
        elif price == "30-50":
            filtered = filtered[(filtered["PRICE"] >= 30000) & (filtered["PRICE"] <= 50000)]
        elif price == "50-70":
            filtered = filtered[(filtered["PRICE"] >= 50000) & (filtered["PRICE"] <= 70000)]
        elif price == "70-100":
            filtered = filtered[(filtered["PRICE"] >= 70000) & (filtered["PRICE"] <= 100000)]
        else:
            filtered = filtered[filtered["PRICE"] > 100000]

    # ---------------- SMART LOGIC ----------------
    if not filtered.empty:
        # Take first filtered laptop as base
        base_index = filtered.index[0]

        sim_scores = list(enumerate(similarity[base_index]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        top_indices = [i[0] for i in sim_scores[:30]]

        results = df.iloc[top_indices].reset_index().to_dict(orient="records")
        msg = "🎯 Showing best recommendations"

    else:
        # fallback → only filtered conditions
        results = filtered.reset_index().to_dict(orient="records")
        msg = "⚠️ No exact match, showing filtered results"

    brands = sorted(df["BRAND"].unique())

    return render_template(
        "index.html",
        results=results,
        brands=brands,
        selected=msg,

        selected_brand=brand,
        selected_processor=processor,
        selected_ram=ram,
        selected_storage=storage,
        selected_price=price
    )

# ---------------- DETAIL ----------------
@app.route("/detail/<int:id>")
def detail(id):
    laptop = df.iloc[id]
    return render_template("detail.html", laptop=laptop)

# ---------------- COMPARE ----------------
@app.route("/compare", methods=["POST"])
def compare():

    ids = request.form.getlist("compare")
    laptops = [df.iloc[int(i)] for i in ids]

    def score(l):
        s = 0
        if "i7" in l["PROCESSOR"]: s += 3
        if "i5" in l["PROCESSOR"]: s += 2
        if "16" in l["RAM"]: s += 3
        if "8" in l["RAM"]: s += 2
        s += float(l["PRICE"]) / 100000
        return s

    best = max(laptops, key=score)

    return render_template(
        "compare.html",
        laptops=laptops,
        best=best
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)