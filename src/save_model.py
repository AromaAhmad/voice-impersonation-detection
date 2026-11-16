import pandas as pd, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/features/train.csv", keep_default_na=False)
X = df.iloc[:, 4:].values.astype(float)
y = (df["label"] == "spoof").astype(int).values

model = make_pipeline(StandardScaler(),
                      SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))
model.fit(X, y)
joblib.dump({"model": model, "columns": list(df.columns[4:])}, "results/svm_model.joblib")
print("Saved results/svm_model.joblib")