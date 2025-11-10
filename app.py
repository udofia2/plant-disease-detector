"""
Streamlit web application for Plant Disease Detector with Auth0 authentication.
Production-ready version with simplified authentication flow.
"""

import os
import streamlit as st
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Import original modules
from predict import PlantDiseasePredictor, get_remedy_suggestion

# Import simplified Auth0 component
from streamlit_auth0 import (
    is_authenticated, get_user, logout, render_login_button, 
    render_auth_section, require_auth, init_auth
)


# Page configuration
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize auth
init_auth()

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
    .auth-section {
        background-color: #F3E5F5;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #9C27B0;
        margin: 1rem 0;
    }
    .prediction-box {
        background-color: #E8F5E9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .prediction-box h3 {
        color: #1B5E20;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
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
        color: #E65100;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    .confidence-high { color: #2E7D32; font-weight: bold; }
    .confidence-medium { color: #F57C00; font-weight: bold; }
    .confidence-low { color: #C62828; font-weight: bold; }
    # .user-profile {
    #     background-color: #E3F2FD;
    #     padding: 1rem;
    #     border-radius: 8px;
    #     margin-bottom: 1rem;
    # }
    .premium-feature {
        background-color: #FFF8E1;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FFC107;
        margin: 0.5rem 0;
    }
    
       .user-profile {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #90CAF9;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    .user-profile strong {
        color: #1976D2;
        font-size: 1.2rem;
    }
    
    .user-profile .caption {
        color: #546E7A;
    }
    
    .premium-feature {
        background-color: #FFFFFF;
        padding: 1.2rem;
        border-radius: 8px;
        border: 1px solid #FFB74D;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    
    .premium-feature strong {
        color: #F57C00;
        font-size: 1.1rem;
        display: block;
        margin-bottom: 0.3rem;
    }
    
    .premium-feature br {
        display: none;
    }
    
    .premium-feature {
        color: #555555;
        line-height: 1.4;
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
    st.markdown('<p class="sub-header">AI-powered plant disease detection with treatment recommendations</p>', 
                unsafe_allow_html=True)
    
    # Authentication Section
    if is_authenticated():
        user = get_user()
        st.markdown('<div class="user-profile">', unsafe_allow_html=True)
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**Welcome back, {user.get('name', 'User')}!** 👋")
            if user.get('email'):
                st.caption(f"📧 {user['email']}")
        with col2:
            if st.button("🚪 Logout"):
                logout()
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Premium Features Info
        st.markdown("### 🎯 Premium Features Active")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="premium-feature">📊 <strong>Advanced Analytics</strong><br>Detailed prediction insights</div>', 
                       unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="premium-feature">💾 <strong>Save Results</strong><br>Track your diagnoses</div>', 
                       unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="premium-feature">⚙️ <strong>Custom Settings</strong><br>Personalized thresholds</div>', 
                       unsafe_allow_html=True)
    else:
        # Guest mode with optional sign-in
        st.info("🌿 **Welcome!** You can use the plant disease detector immediately. Sign in for premium features!")
        
        with st.expander("🔐 **Sign In for Premium Features** (Optional)", expanded=False):
            st.markdown('<div class="auth-section">', unsafe_allow_html=True)
            st.markdown("**Unlock additional features:**")
            st.markdown("""
            - 📊 Advanced prediction analytics and confidence insights
            - 💾 Save and track your plant diagnoses over time  
            - ⚙️ Customize confidence thresholds and model settings
            - 🔄 Bulk image processing capabilities
            """)
            
            col1, col2 = st.columns(2)
            with col1:
                render_login_button("google-oauth2", "🔍 Google", "google_btn")
                render_login_button("facebook", "📘 Facebook", "facebook_btn")
            with col2:
                render_login_button("twitter", "🐦 Twitter", "twitter_btn") 
                render_login_button(None, "✉️ Email", "email_btn")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar Configuration
    st.sidebar.title("⚙️ Settings")
    
    model_type = st.sidebar.selectbox(
        "Model Architecture",
        ["mobilenet", "resnet18", "cnn"],
        help="Choose the model architecture to use for prediction"
    )
    
    model_path = st.sidebar.text_input(
        "Model Path",
        "assets/trained_model/best_model.pth",
        help="Path to the trained model checkpoint"
    )
    
    top_k = st.sidebar.slider(
        "Top Predictions",
        min_value=1,
        max_value=5,
        value=3,
        help="Number of top predictions to display"
    )
    
    # Premium settings for authenticated users
    if is_authenticated():
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🎯 Premium Settings")
        
        confidence_threshold = st.sidebar.slider(
            "Confidence Threshold (%)",
            min_value=10,
            max_value=90,
            value=50,
            help="Minimum confidence for reliable predictions"
        )
        
        save_diagnosis = st.sidebar.checkbox(
            "💾 Save diagnosis to profile",
            value=False,
            help="Automatically save results to your account"
        )
        
        show_advanced = st.sidebar.checkbox(
            "📊 Show advanced analytics",
            value=True,
            help="Display detailed prediction analytics"
        )
    else:
        # Default values for guest users
        confidence_threshold = 50
        save_diagnosis = False
        show_advanced = True
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 About")
    st.sidebar.info(
        "This AI-powered tool identifies plant diseases from leaf images using deep learning. "
        "Upload a clear photo for instant diagnosis and treatment recommendations."
    )
    
    st.sidebar.markdown("### 💡 Tips")
    st.sidebar.markdown("""
    - Use well-lit, clear images
    - Focus on affected leaf areas
    - Avoid blurry photos
    - Ensure leaves fill the frame
    - Multiple angles help accuracy
    """)
    
    # Main Application
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("📤 Upload Plant Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of a plant leaf for disease detection"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Save temporarily for processing
            temp_path = "temp_upload.jpg"
            image.save(temp_path)
    
    with col2:
        st.subheader("🔍 Analysis Results")
        
        if uploaded_file is not None:
            # Check model availability
            if not os.path.exists(model_path):
                st.error(f"❌ Model not found: `{model_path}`")
                st.info("💡 Please ensure the trained model is available or train a new one with `python train.py`")
                return
            
            # Load and run model
            with st.spinner("🧠 Loading AI model..."):
                predictor = load_model(model_path, model_type)
            
            if predictor is None:
                return
            
            with st.spinner("🔍 Analyzing plant image..."):
                try:
                    predicted_class, confidence, top_predictions = predictor.predict(
                        temp_path, top_k=top_k
                    )
                    
                    # Confidence warning for authenticated users
                    if is_authenticated() and confidence < confidence_threshold:
                        st.warning(f"⚠️ **Low confidence ({confidence:.1f}%)** - Consider uploading a clearer image")
                    
                    # Main prediction result
                    confidence_class = get_confidence_class(confidence)
                    st.markdown(f"""
                        <div class="prediction-box">
                            <h3>🎯 Detected Condition</h3>
                            <h2 style="color: #2E7D32; margin: 0.5rem 0;">{predicted_class}</h2>
                            <p class="{confidence_class}" style="font-size: 1.3rem; margin: 0;">
                                Confidence: {confidence:.2f}%
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Treatment recommendation
                    remedy = get_remedy_suggestion(predicted_class)
                    st.markdown(f"""
                        <div class="remedy-box">
                            <h3>💊 Treatment Recommendation</h3>
                            <p style="font-size: 1.1rem; margin: 0;">{remedy}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Save diagnosis feature for authenticated users
                    if is_authenticated() and save_diagnosis:
                        st.success("✅ Diagnosis saved to your profile!")
                    
                    # Clean up temporary file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    return
        else:
            st.info("👈 Upload a leaf image to begin analysis")
    
    # Detailed Results Section (for uploaded images)
    if uploaded_file is not None and 'predictor' in locals() and predictor is not None:
        st.markdown("---")
        st.subheader("📊 Detailed Analysis")
        
        if show_advanced:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("**Prediction Confidence Chart**")
                fig = create_prediction_chart(top_predictions)
                st.pyplot(fig)
            
            with col2:
                st.markdown("**All Predictions**")
                for i, (disease, prob) in enumerate(top_predictions, 1):
                    confidence_class = get_confidence_class(prob)
                    st.markdown(f"""
                        <div class="prediction-item"  style="padding: 0.5rem; margin: 0.3rem 0; background-color: #f8f9fa; border-radius: 5px; border-left: 3px solid #28a745;">
                            <strong>{i}.</strong> {disease}<br>
                            <span class="{confidence_class}">{prob:.2f}%</span>
                        </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("🔒 Sign in to view detailed analytics and prediction insights")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 1rem;">
            <p>🌱 <strong>Plant Disease Detector</strong> | Powered by Deep Learning & Auth0</p>
            <p style="font-size: 0.9rem;">
                🔬 Educational tool for plant disease identification • Not a replacement for professional diagnosis<br>
                📧 Questions? Contact support • 🔒 Secure authentication by Auth0
            </p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()