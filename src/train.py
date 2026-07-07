import sklearn.tree
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import os
import joblib

iris = load_iris()

x = iris.data
y = iris.target
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)

model.fit(x_train, y_train)

## making predictions.
y_pred = model.predict(x_test)

print("Predicted Values:", y_pred[:5])
print("True Values:", y_test[:5])

from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)
os.makedirs("Outputs", exist_ok=True)
ConfusionMatrixDisplay.from_estimator(model, x_test, y_test)
plt.savefig("Outputs/confusion_matrix.png")

