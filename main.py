import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("DSL-StrongPasswordData.csv")

# Separate features and target
X = df.drop(columns=["subject", "sessionIndex", "rep"])
y = df["subject"]

# Split data by typing sessions
train = df["sessionIndex"] <= 6
test = df["sessionIndex"] > 6

X_train = X[train]
X_test = X[test]
y_train = y[train]
y_test = y[test]

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("===== ExamGuard AI =====")
print("Total records:", len(df))
print("Total users:", y.nunique())
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Model trained successfully!")
print("Accuracy:", accuracy_score(y_test, y_pred)*100, "%")
import matplotlib.pyplot as plt

# Accuracy graph
accuracy = accuracy_score(y_test, y_pred) * 100

plt.bar(
    ["Correct", "Incorrect"],
    [accuracy, 100 - accuracy],
    color=["green", "red"]
)

plt.title("ExamGuard AI - Model Performance")
plt.ylabel("Percentage")
plt.ylim(0, 100)
plt.savefig("accuracy.png")
plt.show()