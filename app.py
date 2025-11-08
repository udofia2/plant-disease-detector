"""
Streamlit web application for Plant Disease Detector.
Provides user-friendly interface for uploading images and getting predictions.
"""

import os
import streamlit as st
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from predict import PlantDiseasePredictor, get_remedy_suggestion


# Page configuration
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #E8F5E9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .prediction-box h3 {
        color: #1B5E20;  /* Dark green color for better contrast */
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    # .prediction-item {
    #     padding: 0.8rem;
    #     margin: 0.5rem 0;
    #     background-color: #FFFFFF;
    #     border-radius: 8px;
    #     border: 1px solid #E0E0E0;
    #     box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    # }
    .prediction-item strong {
        color: #1B5E20;
        font-size: 1.1rem;
    }
    .prediction-item{
        color: #333333;
        font-size: 1.05rem;
        margin: 0.3rem 0;
    }
    .remedy-box {
        background-color: #FFF3E0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF9800;
        margin: 1rem 0;
    }
    .remedy-box h3 {
    color: #E65100;  /* Dark orange for better contrast */
    margin-bottom: 0.5rem;
    font-weight: bold;
    }
    .remedy-box p {
        color: #333333;  /* Dark gray for better readability */
        line-height: 1.4;
    }
    .confidence-high {
        color: #2E7D32;
        font-weight: bold;
    }
    .confidence-medium {
        color: #F57C00;
        font-weight: bold;
    }
    .confidence-low {
        color: #C62828;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path, model_type):
    """Load model with caching."""
    try:
        predictor = PlantDiseasePredictor(model_path, model_type=model_type)
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def get_confidence_class(confidence):
    """Get CSS class based on confidence level."""
    if confidence >= 80:
        return "confidence-high"
    elif confidence >= 50:
        return "confidence-medium"
    else:
        return "confidence-low"


def create_prediction_chart(top_predictions):
    """Create horizontal bar chart for predictions."""
    fig, ax = plt.subplots(figsize=(10, 4))
    
    classes = [pred[0] for pred in top_predictions]
    probs = [pred[1] for pred in top_predictions]
    
    # Truncate long class names
    classes_short = [c[:40] + '...' if len(c) > 40 else c for c in classes]
    
    colors = ['#4CAF50', '#8BC34A', '#CDDC39']
    y_pos = np.arange(len(classes_short))
    
    ax.barh(y_pos, probs, color=colors[:len(probs)])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes_short)
    ax.invert_yaxis()
    ax.set_xlabel('Confidence (%)', fontsize=12)
    ax.set_title('Top Predictions', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    
    for i, v in enumerate(probs):
        ax.text(v + 2, i, f'{v:.1f}%', va='center', fontweight='bold')
    
    plt.tight_layout()
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🌿 Plant Disease Detector</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a leaf image to detect diseases and get treatment recommendations</p>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    model_type = st.sidebar.selectbox(
        "Select Model Architecture",
        ["mobilenet", "resnet18", "cnn"],
        help="Choose the model architecture to use for prediction"
    )
    
    model_path = st.sidebar.text_input(
        "Model Path",
        "assets/trained_model/best_model.pth",
        help="Path to the trained model checkpoint"
    )
    
    top_k = st.sidebar.slider(
        "Number of Top Predictions",
        min_value=1,
        max_value=5,
        value=3,
        help="Number of top predictions to display"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This application uses deep learning to identify diseases in plant leaves. "
        "Upload a clear image of a leaf to get started."
    )
    
    st.sidebar.markdown("### Tips for Best Results")
    st.sidebar.markdown("""
    - Use clear, well-lit images
    - Focus on the affected leaf area
    - Avoid blurry or low-quality images
    - Ensure the leaf fills most of the frame
    """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of a plant leaf"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width='stretch')
            
            # Save temporarily
            temp_path = "temp_upload.jpg"
            image.save(temp_path)
    
    with col2:
        st.subheader("🔍 Prediction Results")
        
        if uploaded_file is not None:
            # Check if model exists
            if not os.path.exists(model_path):
                st.error(f"❌ Model not found at: {model_path}")
                st.info("Please train a model first using: `python train.py`")
                return
            
            # Load model
            with st.spinner("Loading model..."):
                predictor = load_model(model_path, model_type)
            
            if predictor is None:
                return
            
            # Make prediction
            with st.spinner("Analyzing image..."):
                try:
                    predicted_class, confidence, top_predictions = predictor.predict(
                        temp_path, top_k=top_k
                    )
                    
                    # Display main prediction
                    confidence_class = get_confidence_class(confidence)
                    st.markdown(f"""
                        <div class="prediction-box">
                            <h3>🎯 Detected Disease</h3>
                            <h2 style="color: #2E7D32; margin: 0.5rem 0;">{predicted_class}</h2>
                            <p class="{confidence_class}" style="font-size: 1.3rem; margin: 0;">
                                Confidence: {confidence:.2f}%
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Display remedy
                    remedy = get_remedy_suggestion(predicted_class)
                    st.markdown(f"""
                        <div class="remedy-box">
                            <h3>💊 Treatment Recommendation</h3>
                            <p style="font-size: 1.1rem; margin: 0;">{remedy}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Clean up
                    os.remove(temp_path)
                    
                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    return
        else:
            st.info("👈 Please upload an image to get started")
    
    # Display top predictions chart
    if uploaded_file is not None and predictor is not None:
        st.markdown("---")
        st.subheader("📊 Detailed Predictions")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = create_prediction_chart(top_predictions)
            st.pyplot(fig)
        
        with col2:
            st.markdown("### All Predictions")
            for i, (disease, prob) in enumerate(top_predictions, 1):
                confidence_class = get_confidence_class(prob)
                st.markdown(f"""
                    <div class="prediction-item" style="padding: 0.5rem; margin: 0.3rem 0; background-color: #f5f5f5; border-radius: 5px;">
                        <strong>{i}.</strong> {disease}<br>
                        <span class="{confidence_class}">{prob:.2f}%</span>
                    </div>
                """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #888; padding: 1rem;">
            <p>🌱 Plant Disease Detector | Powered by Deep Learning</p>
            <p style="font-size: 0.9rem;">
                For best results, ensure images are clear and well-lit. 
                This tool is for educational purposes and should not replace professional diagnosis.
            </p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
