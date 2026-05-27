import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("data/heart.csv")

# Features and target
X = df.drop("target",axis=1)
y = df["target"]

# Split data
X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

# Model
model=KNeighborsClassifier(
    n_neighbors=5
)

model.fit(
    X_train_scaled,
    y_train
)

# Accuracy
pred=model.predict(X_test_scaled)

acc=accuracy_score(
    y_test,
    pred
)

print("Accuracy:",acc)

# Save model
pickle.dump(
    model,
    open(
        "models/knn_model.pkl",
        "wb"
    )
)

pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)

print("Model Saved Successfully")