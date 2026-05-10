from collections import Counter
import matplotlib.pyplot as plt
from sklearn.decomposition import LatentDirichletAllocation
from transformers import pipeline
import numpy as np
from pyspark.sql.functions import col
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# ===== EDA =====
def run_eda(pdf):
    words = " ".join(pdf['clean_text']).split()
    print("Top Words:", Counter(words).most_common(20))

    plt.hist(pdf['text_length'])
    plt.title("Text Length Distribution")
    plt.show()


# ===== Hashtag Analysis =====
def run_hashtag_analysis(pdf):
    pdf['hashtags'] = pdf['clean_text'].apply(
        lambda x: [w for w in x.split() if w.startswith('#')]
    )
    hashtags = Counter([tag for sub in pdf['hashtags'] for tag in sub])
    print("Top Hashtags:", hashtags.most_common(10))


# ===== LDA =====
def topic_coherence(model):
    return np.mean([np.sum(topic) for topic in model.components_])


def run_lda(X, vectorizer):
    lda = LatentDirichletAllocation(n_components=5)
    lda.fit(X)

    terms = vectorizer.get_feature_names_out()

    for i, topic in enumerate(lda.components_):
        print(f"\nTopic {i}:")
        print([terms[i] for i in topic.argsort()[-10:]])

    print("Topic Coherence:", topic_coherence(lda))


# ===== NLP API =====
api_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1
)

def run_api(pdf):
    print(api_model("This project is amazing"))

    pdf['api_sentiment'] = pdf['clean_text'].head(20).apply(
        lambda x: api_model(x)[0]['label']
    )


# ===== Streaming =====
def run_stream():
    dbutils.fs.rm("/Volumes/workspace/default/checkpoint_nlp", True)

    stream_df = spark.readStream.format("delta") \
        .table("workspace.default.test_data")

    query = stream_df.writeStream \
        .format("memory") \
        .queryName("live_table") \
        .outputMode("append") \
        .option("checkpointLocation", "/Volumes/workspace/default/checkpoint_nlp") \
        .trigger(once=True) \
        .start()

    query.awaitTermination()

    display(spark.sql("SELECT * FROM live_table"))


# ===== Trend Analysis =====
def run_trend():
    try:
        df = spark.table("workspace.default.test_data")
        df = df.withColumn("date", col("date").cast("timestamp"))

        pdf = df.toPandas()
        pdf.groupby(pdf['date'].dt.date)['sentiment'].mean().plot(title="Sentiment Trend")
        plt.show()
    except:
        print("No date column → Skipped")