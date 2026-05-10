%pip install nltk
dbutils.library.restartPython()


from preprocessing import load_data, preprocess_data, to_pandas
from utils import run_eda, run_hashtag_analysis, run_lda, run_api, run_stream, run_trend
from model import train_model, evaluate_model





def main(run_streaming=False):
    # 1) Data Ingestion
    df = load_data()

    # 2) Preprocessing
    df = preprocess_data(df)

    # 3) To Pandas
    pdf = to_pandas(df)

    # 4) EDA
    run_eda(pdf)
    run_hashtag_analysis(pdf)

    # 5) Model
    model, X, X_test, y_test, vectorizer = train_model(pdf)

    # 6) Evaluation
    evaluate_model(model, X_test, y_test)

    # 7) Topic Modeling
    run_lda(X, vectorizer)

    # 8) NLP API
    run_api(pdf)

    # 9) Streaming (اختياري)
    if run_streaming:
        run_stream()

    # 10) Trend Analysis
    run_trend()


if __name__ == "__main__":
    main(run_streaming=False)