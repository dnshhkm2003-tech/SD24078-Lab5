
import streamlit as st
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import pandas as pd

# Configure Streamlit page
st.set_page_config(
    page_title="Computer Vision Image Classification",
    layout="centered"
)

st.title("Computer Vision Image Classification")
st.write("Upload an image to identify objects.")

# Configure CPU
device = torch.device("cpu")

# Load pretrained ResNet18 model
@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    model.to(device)
    return model, weights

model, weights = load_model()

# Image preprocessing
preprocess = weights.transforms()

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    # Convert image into tensor
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    # Model inference
    with torch.no_grad():
        outputs = model(image_tensor)

    # Apply softmax
    probabilities = torch.nn.functional.softmax(
        outputs[0], dim=0
    )

    # Get top 5 predictions
    top5_prob, top5_indices = torch.topk(
        probabilities, 5
    )

    categories = weights.meta["categories"]

    results = []

    for probability, index in zip(top5_prob, top5_indices):
        results.append({
            "Class": categories[index.item()],
            "Probability": probability.item() * 100
        })

    df = pd.DataFrame(results)

    # Display results
    st.subheader("Top 5 Predictions")

    display_df = df.copy()
    display_df["Probability"] = display_df["Probability"].map(
        lambda x: f"{x:.2f}%"
    )

    st.dataframe(display_df)

    # Display bar chart
    st.subheader("Prediction Probability Chart")

    chart_data = df.set_index("Class")
    st.bar_chart(chart_data["Probability"])

    # Highest prediction
    best_prediction = df.iloc[0]

    st.success(
        f"Predicted Class: {best_prediction['Class']} "
        f"({best_prediction['Probability']:.2f}%)"
    )

else:
    st.info("Please upload an image to start classification.")
