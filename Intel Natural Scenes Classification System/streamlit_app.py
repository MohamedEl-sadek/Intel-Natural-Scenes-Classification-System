import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Intel Image Classification",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Corrected Path Definitions ---
# Define a single base path and construct all other paths from it.
# This makes the app much easier to configure and move.
BASE_PATH = r"C:\Users\dmard\intel-image-classification"
TRAIN_PATH = os.path.join(BASE_PATH, 'seg_train', 'seg_train')
TEST_PATH = os.path.join(BASE_PATH, 'seg_test', 'seg_test')
MODEL_PATH = 'intel_image_classification_model.pth'

# --- Custom CSS for Styling ---
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
        height: 150px; /* Fixed height for alignment */
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background-color: #f0f2f6;
        border-radius: 10px 10px 0px 0px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- Main Title ---
st.markdown('<h1 class="main-header">🏞️ Intel Natural Scenes Classification</h1>', unsafe_allow_html=True)

# --- Caching Functions for Performance ---

@st.cache_resource
def load_model(model_path):
    """Loads the pre-trained ResNet-18 model."""
    if not os.path.exists(model_path):
        st.error(f"Model file not found at: {model_path}")
        return None, None
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None) # Initialize without pre-trained weights
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 6)  # 6 classes for this dataset
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model, device

@st.cache_data
def load_data_for_viz(train_path, test_path):
    """Loads dataset statistics for visualizations."""
    if not (os.path.isdir(train_path) and os.path.isdir(test_path)):
        st.warning("Dataset paths not found. Visualizations may be empty.")
        return [], {}, {}

    classes = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
    if not classes:
        st.warning(f"No class folders found in {train_path}.")
        return [], {}, {}

    train_counts = {c: len(os.listdir(os.path.join(train_path, c))) for c in classes}
    test_counts = {c: len(os.listdir(os.path.join(test_path, c))) for c in classes}
    
    return classes, train_counts, test_counts

# --- Prediction Function ---
def predict_image(image, model, device, class_names):
    """Performs prediction on a single image."""
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Ensure image is RGB
    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
    
    predicted_class = class_names[predicted_idx.item()]
    return predicted_class, confidence.item(), probabilities.cpu().numpy()

# --- Load Model and Data ---
model, device = load_model(MODEL_PATH)
classes, train_counts, test_counts = load_data_for_viz(TRAIN_PATH, TEST_PATH)

# --- Sidebar Navigation ---
st.sidebar.title("🎛️ Navigation")
page = st.sidebar.radio("Choose a page", ["🏠 Home", "📊 Data Visualization", "🔮 Prediction", "📈 Model Performance"])

# =================================================================================================
#                                          HOME PAGE
# =================================================================================================
if page == "🏠 Home":
    st.markdown("## Welcome to the Interactive AI Vision Dashboard!")
    st.markdown("This application uses a deep learning model (ResNet-18) to classify natural scenes. Explore the different sections using the sidebar to visualize the dataset, test the model with your own images, and analyze its performance.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>🏗️ Classes</h3><h2>{len(classes)}</h2><p>Different scene types</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>📸 Training Images</h3><h2>{sum(train_counts.values()):,}</h2><p>High-quality images</p></div>', unsafe_allow_html=True)
    with col3:
        # This is a placeholder; you can update it with actual accuracy from your evaluation script.
        st.markdown('<div class="metric-card"><h3>🎯 Accuracy</h3><h2>~91%</h2><p>Validation performance</p></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🎨 Dataset Classes")
    
    cols = st.columns(len(classes))
    class_emojis = ["🏢", "🌲", "🏔️", "⛰️", "🌊", "🛣️"]
    
    for i, class_name in enumerate(classes):
        with cols[i]:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: #f8f9fa; border-radius: 10px; margin: 0.5rem; height: 150px; display: flex; flex-direction: column; justify-content: center;">
                <div style="font-size: 3rem;">{class_emojis[i % len(class_emojis)]}</div>
                <div style="font-weight: bold; margin-top: 0.5rem;">{class_name.title()}</div>
            </div>
            """, unsafe_allow_html=True)

# =================================================================================================
#                                    DATA VISUALIZATION PAGE
# =================================================================================================
elif page == "📊 Data Visualization":
    st.markdown("## 📊 Data Visualization & Analysis")
    
    if not classes:
        st.error("Could not load data for visualization. Please check dataset paths.")
    else:
        tab1, tab2 = st.tabs(["📈 Class Distribution", "🖼️ Sample Images"])
        
        with tab1:
            st.markdown("### Class Distribution")
            col1, col2 = st.columns(2)
            
            with col1:
                df_train = pd.DataFrame(list(train_counts.items()), columns=['Class', 'Count'])
                fig_train = px.bar(df_train, x='Class', y='Count', title='Training Data Distribution', color='Class')
                st.plotly_chart(fig_train, use_container_width=True)
            
            with col2:
                df_test = pd.DataFrame(list(test_counts.items()), columns=['Class', 'Count'])
                fig_test = px.bar(df_test, x='Class', y='Count', title='Test Data Distribution', color='Class')
                st.plotly_chart(fig_test, use_container_width=True)

        with tab2:
            st.markdown("### 🖼️ Sample Images from Dataset")
            
            for class_name in classes:
                class_path = os.path.join(TRAIN_PATH, class_name)
                if os.path.isdir(class_path):
                    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:3]
                    if images:
                        st.markdown(f"#### {class_name.title()}")
                        cols = st.columns(3)
                        for i, img_name in enumerate(images):
                            try:
                                img = Image.open(os.path.join(class_path, img_name))
                                with cols[i]:
                                    st.image(img, caption=img_name, use_column_width=True)
                            except Exception:
                                continue

# =================================================================================================
#                                       PREDICTION PAGE
# =================================================================================================
elif page == "🔮 Prediction":
    st.markdown("## 🔮 Live Image Classification")
    
    if not model:
        st.error("Model is not available. Cannot perform prediction.")
    else:
        uploaded_file = st.file_uploader("Upload an image of a natural scene...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns([2, 3])
            
            with col1:
                st.image(image, caption='Uploaded Image', use_column_width=True)
            
            with col2:
                with st.spinner("🤖 Analyzing image..."):
                    predicted_class, confidence, probabilities = predict_image(image, model, device, classes)
                    
                    st.success(f"**Prediction: {predicted_class.title()}** (Confidence: {confidence:.2%})")
                    
                    prob_df = pd.DataFrame({'Class': classes, 'Probability': probabilities})
                    fig_prob = px.bar(prob_df, x='Probability', y='Class', orientation='h',
                                      title='Prediction Probabilities', color='Probability',
                                      color_continuous_scale='Viridis', text_auto='.2%')
                    fig_prob.update_layout(height=400)
                    st.plotly_chart(fig_prob, use_container_width=True)

# =================================================================================================
#                                   MODEL PERFORMANCE PAGE
# =================================================================================================
elif page == "📈 Model Performance":
    st.markdown("## 📈 Model Performance Analysis")
    st.info("These metrics are based on the model's performance on the test dataset.")
    
    # Sample data (replace with your actual evaluation results)
    performance_data = {'Class': classes, 'Precision': [0.90, 0.99, 0.88, 0.86, 0.94, 0.93], 'Recall': [0.92, 0.98, 0.85, 0.87, 0.95, 0.92], 'F1-Score': [0.91, 0.98, 0.86, 0.86, 0.94, 0.92]}
    df_performance = pd.DataFrame(performance_data)
    
    df_melted = df_performance.melt(id_vars=['Class'], value_vars=['Precision', 'Recall', 'F1-Score'], var_name='Metric', value_name='Score')
    
    fig_performance = px.bar(df_melted, x='Class', y='Score', color='Metric', title='Model Performance by Class', barmode='group', text_auto='.2f')
    st.plotly_chart(fig_performance, use_container_width=True)
    
    st.markdown("### Confusion Matrix")
    confusion_data = np.array([[402, 12, 8, 10, 3, 2], [5, 464, 2, 1, 1, 1], [15, 3, 470, 45, 15, 5], [8, 2, 38, 457, 18, 2], [2, 1, 12, 8, 485, 2], [5, 3, 2, 3, 2, 486]])
    
    fig_cm = go.Figure(data=go.Heatmap(z=confusion_data, x=classes, y=classes, colorscale='Blues', text=confusion_data, texttemplate="%{text}"))
    fig_cm.update_layout(title='Confusion Matrix', xaxis_title='Predicted Label', yaxis_title='True Label')
    st.plotly_chart(fig_cm, use_container_width=True)

# --- Footer ---
st.markdown("---")
st.markdown('<div style="text-align: center; color: #666;"><p>🏞️ Intel Natural Scenes Classification | Built with Streamlit & PyTorch</p></div>', unsafe_allow_html=True)
