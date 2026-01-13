import mlflow
import mlflow.tensorflow
import tensorflow as tf
import numpy as np
from etl.etl_pipeline import X_train_vec, X_test_vec, y_train, y_test

X_train = X_train_vec.toarray()
X_test  = X_test_vec.toarray()
y_train = y_train.values
y_test  = y_test.values

model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation="relu", input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(y_train.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

with mlflow.start_run():

    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=64)

    loss, acc = model.evaluate(X_test, y_test)
    mlflow.log_metric("accuracy", acc)

    
    model.save("models/ann_model")

    print("ANN saved to models/ann_model")
