import streamlit as st
import pandas as pd
import pickle

# Load trained model and encoders
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
target_encoder = pickle.load(open("target_encoder.pkl", "rb"))

st.title("🍄 Mushroom Classification App")

# 🔧 1. Warning banner
st.warning("⚠️ This tool is for educational purposes only. Do NOT rely on it for real-world mushroom consumption decisions.")

# Input section
st.header("🔍 Input Features")

odor_options = {
    "a": "Almond", "l": "Anise", "c": "Creosote", "y": "Fishy",
    "f": "Foul", "m": "Musty", "n": "None", "p": "Pungent", "s": "Spicy"
}
selected_odor = st.selectbox("Odor", list(odor_options.values()))

gill_size_options = {"b": "Broad", "n": "Narrow"}
selected_gill_size = st.selectbox("Gill Size", list(gill_size_options.values()))

spore_color_options = {
    "k": "Black", "n": "Brown", "b": "Buff", "h": "Chocolate",
    "r": "Green", "o": "Orange", "u": "Purple", "w": "White", "y": "Yellow"
}
selected_spore_color = st.selectbox("Spore Print Color", list(spore_color_options.values()))

# Convert input back to coded values
input_data = pd.DataFrame({
    "odor": [list(odor_options.keys())[list(odor_options.values()).index(selected_odor)]],
    "gill-size": [list(gill_size_options.keys())[list(gill_size_options.values()).index(selected_gill_size)]],
    "spore-print-color": [list(spore_color_options.keys())[list(spore_color_options.values()).index(selected_spore_color)]]
})

# Apply encoders
for col in input_data.columns:
    input_data[col] = encoders[col].transform(input_data[col])

# Prediction section
st.header("📊 Prediction Result")
if st.button("Predict"):
    # 🔧 3. Guard against incomplete inputs
    if not selected_odor or not selected_gill_size or not selected_spore_color:
        st.warning("Please select all input features before predicting.")
    else:
        prediction = model.predict(input_data)
        pred_label = target_encoder.inverse_transform(prediction)[0]

        # 🔧 2. Result first, visually dominant
        if pred_label == "e":
            st.success("🍄 Edible Mushroom")
            st.write("✔ Predicted edible under dataset conditions.")
        else:
            st.error("⚠️ Poisonous Mushroom")
            st.write("❌ Predicted poisonous under dataset conditions.")

        # 🔧 Spacing before confidence
        st.markdown("<br>", unsafe_allow_html=True)

        # 🔧 1. Confidence color logic (final version)
        proba = model.predict_proba(input_data)
        confidence = max(proba[0]) * 100

        if confidence < 70:
            st.error(f"Confidence: {confidence:.2f}% (based on training data)")
        elif 70 <= confidence <= 85:
            st.warning(f"Confidence: {confidence:.2f}% (based on training data)")
        else:
            st.success(f"Confidence: {confidence:.2f}% (based on training data)")

        st.caption("⚠️ High confidence does not guarantee real-world accuracy.")

        # 🔧 3. Micro-feature: invite interaction
        st.markdown("---")
        st.caption("Try changing input features to see how predictions change.")

# Model insight section
st.header("ℹ️ Model Insight")
st.subheader("Why this prediction?")
st.write("""
Features like odor and gill size strongly influence classification because they create clear separations 
between edible and poisonous mushrooms in the dataset.
""")

st.subheader("💡 Key Insight")
st.write("""
The model achieves very high accuracy because the dataset contains highly separable features.
This means performance is driven more by data structure than model complexity.
""")

# 🔧 5. Final credibility line
st.caption("Note: Model trained on structured dataset; real-world performance may vary.")

# 🔧 2. Footer
st.markdown("---")
st.caption("Built using Random Forest | Dataset: UCI Mushroom Dataset")
