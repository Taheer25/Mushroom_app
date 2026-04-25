import pickle

with open("model.pkl", "wb") as f:
    pickle.dump(rf_model, f)