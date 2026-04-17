import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import graphviz

df = pd.read_csv("heart.csv")
print(df.head())

#Data Preprocessing

# Check missing values
print(df.isnull().sum())

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Train Decision Tree Model
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)

#Make Predictions
y_pred_dt = dt_model.predict(X_test)

#Evaluate Decision Tree
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

#Visualize Decision Tree (Graphviz)
dot_data = export_graphviz(
    dt_model,
    out_file=None,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True
)

graph = graphviz.Source(dot_data)
graph

#Train Random Forest Model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

#Evaluate Random Forest
y_pred_rf = rf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

#Feature Importance
importances = rf_model.feature_importances_
feature_names = X.columns

for name, score in zip(feature_names, importances):
    print(name, ":", score)
    
