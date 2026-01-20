import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the Model
with open("social_newtork_ads_svc_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# The Logic Function
def predict_product_purchased(Gender, Age, EstimatedSalary):
    
    # Pack inputs into a DataFrame
    input_df = pd.DataFrame([[
        Gender, Age, EstimatedSalary
    ]],
    columns=['Gender', 'Age', 'EstimatedSalary'])
    
    # Predict (Returns 0 or 1)
    prediction = model.predict(input_df)[0]
    
    # Logic to convert binary to string
    # If prediction is 1, return "Yes", otherwise "No"
    result = "Yes" if prediction == 1 else "No"
    
    return f"Product Purchased: {result}"

# Main UI Interface
inputs = [
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Slider(minimum=18, maximum=40, step=1, label="Age", value=18), # Set value to 18
    gr.Slider(
        minimum=15000.0, 
        maximum=150000.0, 
        step=500.0, 
        label="Annual Salary ($)",
        value=15000.0 
    )
]

app = gr.Interface(
    fn=predict_product_purchased,
    inputs=inputs,
    outputs="text", 
    title="Product Purchased Predictor Based on Social Ads",
)

# Launch the app
app.launch(share=True)
