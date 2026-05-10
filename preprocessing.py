from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace, length
import nltk
from nltk.corpus import stopwords

spark = SparkSession.builder.getOrCreate()

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


def load_data():
    df = spark.table("workspace.default.test_data")
    display(df)
    return df


def preprocess_data(df):
    df = df.withColumn("clean_text", lower(col("sentence")))
    df = df.withColumn("clean_text", regexp_replace("clean_text", "http\\S+", ""))
    df = df.withColumn("clean_text", regexp_replace("clean_text", "@\\w+", ""))
    df = df.withColumn("clean_text", regexp_replace("clean_text", "[^a-zA-Z# ]", ""))
    df = df.withColumn("text_length", length(col("clean_text")))
    return df


def remove_stopwords(text):
    return " ".join([w for w in text.split() if w not in stop_words])


def to_pandas(df):
    pdf = df.select("clean_text", "sentiment", "text_length").toPandas()
    pdf["clean_text"] = pdf["clean_text"].apply(remove_stopwords)
    return pdf