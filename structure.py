from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("Debug").getOrCreate()

df = spark.read.csv("data/International Sale Report.csv", header=True, inferSchema=True)

# SHOW STRUCTURE
print("COLUMNS:")
print(df.columns)

print("\nSCHEMA:")
df.printSchema()

print("\nSAMPLE DATA:")
df.show(10, truncate=False)