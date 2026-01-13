import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import pickle

from etl.etl_pipeline import X_train_vec, X_test_vec, y_train, y_test

y_train_labels = y_train.values.argmax(axis=1)
y_test_labels  = y_test.values.argmax(axis=1)

with mlflow.start_run():
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train_labels)

    preds = model.predict(X_test_vec)

    acc = accuracy_score(y_test_labels, preds)
    f1  = f1_score(y_test_labels, preds, average="weighted")

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(model, "model")

   
    with open("models/logistic.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Saved Logistic model to models/logistic.pkl")
