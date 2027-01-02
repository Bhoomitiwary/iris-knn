
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("archive/Iris.csv")

# head
print(df.head())

# info
print(df.info())

# summary
print(df.describe())

# shape
print(df.shape)

# empty
print(df.isnull().sum())

# train test
features = ['SepalLengthCm', 'SepalWidthCm',
            'PetalLengthCm', 'PetalWidthCm']

X = df[features]
y = df['Species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# list
k_val = []
val_score = []

# knn - cross validation
for k in range(1, 20, 2):
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5)

    print(f"""The cross validation score for {k} is {scores}
    The average score is {scores.mean():.3f}
    """)

    k_val.append(k)
    val_score.append(scores.mean())

# best k selection
best_score = max(val_score)
best_index = val_score.index(best_score)
best_k = k_val[best_index]
print(best_k)
print(f"Best K value: {best_k}")
print(f"Best validation score: {best_score:.3f}")

# plot
plt.figure(figsize=(7, 5))
plt.plot(k_val, val_score, marker='o')
plt.xlabel('VALUES OF K')
plt.xticks(k_val)
plt.ylabel('VALUES OF AVERAGE SCORE')
plt.title('BEST K VALUE')
plt.grid(True)
plt.show()

# final model
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

predicted_y = model.predict(X_test)

# evaluation
class_report = classification_report(y_test, predicted_y)

accuracy = accuracy_score(y_test, predicted_y)

precision = precision_score(
    y_test, predicted_y, average='weighted'
)

recall = recall_score(
    y_test, predicted_y, average='weighted'
)

conf_matrix = confusion_matrix(y_test, predicted_y)

print(f"""Classification report:
{class_report}

Accuracy: {accuracy}
Precision: {precision}
Recall: {recall}
Confusion matrix:
{conf_matrix}""")

# heatmap
plt.figure(figsize=(6, 4))

sns.heatmap(
    conf_matrix,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('CONFUSION MATRIX')
plt.show()

sl = float(input("Enter the Length of sepal:"))
sw = float(input("Enter the Width of sepal:"))
pl = float(input("Enter the petal length:"))
pw = float(input("Enter the petal width:"))

flower_input = {
    "SepalLengthCm" : [sl],
    "SepalWidthCm" : [sw],
    "PetalLengthCm" : [pl],
    "PetalWidthCm" : [pw]
}

new_input = pd.DataFrame(flower_input)
print(new_input)

input_model = KNeighborsClassifier(n_neighbors=best_k)

input_model.fit(X_train, y_train)
y_predicted = input_model.predict(new_input)

print(f"The flower predicted is:{y_predicted}")



