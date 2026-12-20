import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = joblib.load("iris_model.pkl")
data = load_iris()

_, X_test, _, y_test = train_test_split(
    data.data, data.target, test_size=0.2,
    random_state=42, stratify=data.target
)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Test Accuracy: {accuracy:.4f}")
assert accuracy >= 0.85, "Model accuracy below required threshold"
print("PASS: Model testing successful")
