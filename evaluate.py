import pandas as pd
import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import load_model

df = pd.read_csv("data/covtype.csv")

features = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]

X = df[features]
y = df["Cover_Type"] - 1

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

X_test = scaler.transform(X_test)

model = load_model(
    "models/covtype_ann_model.keras",
    compile=False
)

pred = model.predict(X_test)

pred = np.argmax(pred, axis=1)

acc = accuracy_score(y_test, pred)

print("Accuracy:", acc)