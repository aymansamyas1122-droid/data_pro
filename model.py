from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def train_model(pdf):
    vectorizer = TfidfVectorizer(max_features=3000)
    X = vectorizer.fit_transform(pdf['clean_text'])
    y = pdf['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    return model, X, X_test, y_test, vectorizer


def evaluate_model(model, X_test, y_test):
    pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, pred))
    print("F1 Score:", f1_score(y_test, pred))