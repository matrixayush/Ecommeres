from flask import Flask, render_template, request
from pyspark.sql import SparkSession
import plotly.express as px
from pyspark.sql.functions import col, regexp_replace
app = Flask(__name__)

# Start Spark
spark = SparkSession.builder.appName("EcommerceDashboard").getOrCreate()

# Load Data
df_amazon = spark.read.csv("data/Amazon Sale Report.csv", header=True, inferSchema=True)
df_international = spark.read.csv("data/International Sale Report.csv", header=True, inferSchema=True)
df_may = spark.read.csv("data/May-2022.csv", header=True, inferSchema=True)

from pyspark.sql.functions import col, regexp_replace, when

# CLEAN + FIX ALL NUMERIC COLUMNS
df_international = df_international.withColumn(
    "GROSS AMT",
    regexp_replace(col("GROSS AMT"), "[^0-9.]", "")
)

df_international = df_international.withColumn(
    "GROSS AMT",
    when(col("GROSS AMT") == "", None).otherwise(col("GROSS AMT"))
)

df_international = df_international.withColumn(
    "GROSS AMT",
    col("GROSS AMT").cast("double")
)
df_amazon = df_amazon.withColumn(
    "Amount",
    regexp_replace(col("Amount"), "[^0-9.]", "").cast("double")
)

# DATASET MAP
datasets = {
    "Amazon": df_amazon,
    "International": df_international,
    "May2022": df_may
}

# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# 🔍 EXPLORE DATASETS
@app.route("/explore", methods=["GET", "POST"])
def explore():

    if request.method == "POST":
        selected = request.form.get("dataset")
        df = datasets[selected]

        columns = df.columns
        sample = df.limit(5).toPandas().to_html(classes='table table-striped')

        return render_template(
            "explore.html",
            datasets=datasets.keys(),
            selected=selected,
            columns=columns,
            sample=sample
        )

    return render_template("explore.html", datasets=datasets.keys())


# 📊 ANALYZE DATASET
@app.route("/analyze/<dataset>")
def analyze(dataset):

    df = datasets[dataset]

    if "Category" in df.columns:
        data = df.groupBy("Category").count().toPandas()

        fig = px.bar(data, x="Category", y="count", title=f"{dataset} Category Analysis")
        return render_template("graph.html", graph=fig.to_html(full_html=False))

    return f"<h3>No Category column in {dataset}</h3>"


# 🔥 COMPARE DOMESTIC vs INTERNATIONAL
@app.route("/compare")
def compare():

    df1 = df_amazon.groupBy("SKU").sum("Amount") \
        .withColumnRenamed("sum(Amount)", "Domestic")

    df2 = df_international.groupBy("SKU") \
        .sum("GROSS AMT") \
        .withColumnRenamed("sum(GROSS AMT)", "International")
    joined = df1.join(df2, "SKU", "inner").toPandas()

    fig = px.scatter(
        joined,
        x="Domestic",
        y="International",
        title="Domestic vs International Sales"
    )

    return render_template("graph.html", graph=fig.to_html(full_html=False))


# REVENUE GRAPH (FIXED)
@app.route("/revenue")
def revenue():
    data = df_amazon.groupBy("Category").sum("Amount").toPandas()
    data = data.rename(columns={"sum(Amount)": "Revenue"})

    fig = px.bar(data, x="Category", y="Revenue", title="Revenue by Category")
    return render_template("graph.html", graph=fig.to_html(full_html=False))


# TOP PRODUCTS (FIXED)
@app.route("/top-products")
def top_products():
    data = df_amazon.groupBy("SKU").count().orderBy("count", ascending=False).limit(10).toPandas()

    fig = px.bar(data, x="SKU", y="count", title="Top Products")
    return render_template("graph.html", graph=fig.to_html(full_html=False))


# SEARCH (FIXED + DROPDOWN)
@app.route("/search", methods=["GET", "POST"])
def search():

    categories = [row[0] for row in df_amazon.select("Category").distinct().collect()]

    if request.method == "POST":
        category = request.form.get("category")

        filtered = df_amazon.filter(df_amazon["Category"] == category).toPandas()

        fig = px.bar(filtered, x="SKU", y="Amount", title=f"{category} Sales")

        return render_template("graph.html", graph=fig.to_html(full_html=False))

    return render_template("search.html", categories=categories)


# INSIGHTS (FIXED)
@app.route("/insights")
def insights():
    total_sales = df_amazon.groupBy().sum("Amount").collect()[0][0]

    top_category = df_amazon.groupBy("Category") \
        .sum("Amount") \
        .orderBy("sum(Amount)", ascending=False) \
        .first()[0]

    return render_template("insights.html", total=total_sales, top=top_category)

@app.route("/filter/<dataset>", methods=["GET", "POST"])
def filter_data(dataset):

    df = datasets[dataset]

    if request.method == "POST":
        column = request.form.get("column")
        value = request.form.get("value")

        filtered = df.filter(df[column] == value).toPandas()

        return render_template("graph.html",
            graph=px.bar(filtered.head(20), x=column).to_html(full_html=False)
        )

    return render_template("filter.html", columns=df.columns, dataset=dataset)
if __name__ == "__main__":
    app.run(debug=True)