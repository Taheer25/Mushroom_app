import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Load dataset
df = pd.read_csv("mushrooms.csv")

# 2. Select features (you can add more later)
X = df[["odor", "gill-size", "spore-print-color"]]
y = df["class"]   # 'e' = edible, 'p' = poisonous

# 3. Encode categorical features
label_encoders = {}
for column in X.columns:
   le = LabelEncoder()
   X.loc[:, column] = le.fit_transform(X[column])
   label_encoders[column] = le

# Encode target labels
y_encoder = LabelEncoder()
y = y_encoder.fit_transform(y)

# 4. Train model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X, y)

# 5. Save model and encoders
pickle.dump(rf_model, open("model.pkl", "wb"))
pickle.dump(label_encoders, open("encoders.pkl", "wb"))
pickle.dump(y_encoder, open("target_encoder.pkl", "wb"))
