import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# CREATE OUTPUT FOLDER
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# LOAD DATA
df = pd.read_csv("data/churn.csv")

print("DATA PREVIEW:\n", df.head())

# ENCODE
le = LabelEncoder()
df['contract'] = le.fit_transform(df['contract'])

# EDA
plt.figure()
sns.countplot(x='churn', data=df)
plt.title("Churn Distribution")
plt.savefig("outputs/churn_distribution.png")
plt.close()

# FEATURES
X = df[['tenure','monthly_charges','usage','contract']]
y = df['churn']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# MODEL (ADVANCED)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# PREDICT
y_pred = model.predict(X_test)

print("\nREPORT:\n", classification_report(y_test, y_pred))

# CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# FEATURE IMPORTANCE
importance = model.feature_importances_

plt.figure()
plt.bar(['tenure','monthly_charges','usage','contract'], importance)
plt.title("Feature Importance")
plt.savefig("outputs/feature_importance.png")
plt.close()

print("\nPROJECT COMPLETED 🚀")