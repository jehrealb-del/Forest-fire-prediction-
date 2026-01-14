# Reorder columns to match the feature order used during training
# This is crucial for correct prediction.
# Ensure all features in loaded_feature_order are present in input_df, filling missing with 0 if necessary
# (This is especially important for one-hot encoded month/day columns not explicitly asked)
final_input_df = pd.DataFrame(columns=loaded_feature_order)
for col in loaded_feature_order:
    if col in input_df.columns:
        final_input_df[col] = input_df[col]
    else:
        final_input_df[col] = False # Default for one-hot encoded categories not selected

# Convert boolean columns to int for scaling if the scaler was fitted on int/float
for col in final_input_df.select_dtypes(include='bool').columns:
    final_input_df[col] = final_input_df[col].astype(int)

# Scale the input data
scaled_input = loaded_scaler.transform(final_input_df)

if st.button('Predict Fire Occurrence'):
    prediction = loaded_model.predict(scaled_input)
    prediction_proba = loaded_model.predict_proba(scaled_input)

    if prediction[0] == 1:
        st.success(f"Prediction: Fire is likely to occur (Probability: {prediction_proba[0][1]:.2f})")
    else:
        st.info(f"Prediction: Fire is unlikely to occur (Probability: {prediction_proba[0][0]:.2f})")

    st.write("### Input Data Provided:")
    st.write(final_input_df)