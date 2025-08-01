import streamlit as st
import joblib
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Spam Detector AI",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .spam-prediction {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .ham-prediction {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load the trained model and vectorizer with caching"""
    try:
        model = joblib.load("model_spam_classifier.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

def create_sample_emails():
    """Create sample emails for testing"""
    samples = {
        "Spam Example": """URGENT: You've won $1,000,000! Click here to claim your prize now!
        Limited time offer - don't miss out! 
        Reply with your bank details to receive your money immediately.""",
        
        "Ham Example": """Hi John,
        
        I hope this email finds you well. I wanted to follow up on our meeting from last week regarding the project timeline.
        
        Could you please send me the updated documents by Friday?
        
        Best regards,
        Sarah""",
        
        "Suspicious Email": """Dear Customer,
        
        Your account has been suspended due to suspicious activity. 
        Please verify your identity by clicking the link below and entering your personal information.
        
        Click here: http://suspicious-link.com/verify
        
        Best regards,
        Security Team"""
    }
    return samples

def main():
    # Load models
    model, vectorizer = load_models()
    
    if model is None or vectorizer is None:
        st.error("❌ Failed to load models. Please check if the model files exist.")
        return

    # Header
    st.markdown('<h1 class="main-header">📧 Spam Detector AI</h1>', unsafe_allow_html=True)
    st.markdown("### Intelligent Email Analysis — Spam or Ham?")
    
    # Sidebar
    st.sidebar.title("🔧 Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["🏠 Home", "📊 EDA Results", "🧪 Test Emails", "📈 Model Info", "ℹ️ About"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    
    elif page == "📊 EDA Results":
        show_eda_results()
    
    elif page == "🧪 Test Emails":
        show_test_page(model, vectorizer)
    
    elif page == "📈 Model Info":
        show_model_info()
    
    elif page == "ℹ️ About":
        show_about_page()

def show_home_page():
    """Display the home page with overview"""
    st.markdown("## 🎯 Welcome to Spam Detector AI")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Accuracy</h3>
            <h2>98.7%</h2>
            <p>Model performance on test set</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📧 Dataset</h3>
            <h2>31,716</h2>
            <p>Emails analyzed</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>⚡ Speed</h3>
            <h2>< 1s</h2>
            <p>Analysis time per email</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    ### 🚀 How it works
    
    This AI-powered spam detector uses advanced Natural Language Processing (NLP) techniques:
    
    1. **Text Preprocessing**: Cleans and normalizes email content
    2. **Feature Extraction**: Uses TF-IDF vectorization to convert text to numerical features
    3. **Machine Learning**: Linear Support Vector Classifier (SVC) trained on 31,716 emails
    4. **Real-time Analysis**: Provides instant spam/ham classification with confidence scores
    
    ### 🎯 Key Features
    
    - ✅ **High Accuracy**: 98.7% accuracy on test data
    - ⚡ **Fast Processing**: Real-time analysis
    - 🔍 **Confidence Scores**: See how confident the model is
    - 📊 **Visual Analytics**: Word clouds and data insights
    - 🧪 **Sample Testing**: Try with provided examples
    """)

def show_eda_results():
    """Display EDA results and visualizations"""
    st.markdown("## 📊 Exploratory Data Analysis Results")
    
    # Dataset Overview
    st.markdown("### 📈 Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Create a pie chart for class distribution
        labels = ['Ham', 'Spam']
        sizes = [49.04, 50.96]  # Based on the notebook analysis
        colors = ['#4caf50', '#f44336']
        
        fig = go.Figure(data=[go.Pie(labels=labels, values=sizes, hole=0.3, marker_colors=colors)])
        fig.update_layout(
            title="Email Class Distribution",
            showlegend=True,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Dataset statistics
        st.markdown("""
        ### 📊 Dataset Statistics
        
        - **Total Emails**: 31,716
        - **Ham Emails**: 15,556 (49.04%)
        - **Spam Emails**: 16,160 (50.96%)
        - **Features**: 5,000 TF-IDF features
        - **Missing Values**: Minimal (cleaned)
        """)
    
    st.markdown("---")
    
    # Word Clouds
    st.markdown("### ☁️ Word Clouds Analysis")
    st.markdown("Word clouds show the most frequent words in spam vs legitimate emails:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🚫 Spam Word Cloud")
        try:
            st.image("wordcloud_spam.png", use_column_width=True)
            st.caption("Most common words in spam emails")
        except:
            st.error("Word cloud image not found")
    
    with col2:
        st.markdown("#### ✅ Ham Word Cloud")
        try:
            st.image("wordcloud_ham.png", use_column_width=True)
            st.caption("Most common words in legitimate emails")
        except:
            st.error("Word cloud image not found")
    
    # Model Performance
    st.markdown("---")
    st.markdown("### 🎯 Model Performance")
    
    # Performance metrics
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Ham': [0.99, 0.99, 0.99, 0.99],
        'Spam': [0.99, 0.99, 0.99, 0.99]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics, use_container_width=True)

def show_test_page(model, vectorizer):
    """Display the email testing interface"""
    st.markdown("## 🧪 Email Analysis Tool")
    
    # Sample emails
    samples = create_sample_emails()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Enter Email Content")
        email_text = st.text_area(
            "Paste the email content here:",
            height=300,
            placeholder="Enter or paste email content to analyze..."
        )
        
        # Analysis button
        if st.button("🔍 Analyze Email", type="primary", use_container_width=True):
            if email_text.strip() == "":
                st.warning("⚠️ Please enter some text to analyze.")
            else:
                analyze_email(email_text, model, vectorizer)
    
    with col2:
        st.markdown("### 📋 Sample Emails")
        st.markdown("Try these examples:")
        
        for title, content in samples.items():
            if st.button(f"📄 {title}", key=title):
                st.session_state.sample_email = content
                st.rerun()
        
        if 'sample_email' in st.session_state:
            st.text_area("Sample Email:", st.session_state.sample_email, height=200, disabled=True)

def analyze_email(email_text, model, vectorizer):
    """Analyze the email and display results"""
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")
    
    # Preprocessing and prediction
    try:
        input_vect = vectorizer.transform([email_text])
        prediction = model.predict(input_vect)[0]
        
        # Get confidence score if available
        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = np.max(model.predict_proba(input_vect)) * 100
        elif hasattr(model, "decision_function"):
            # For SVM, use decision function to get confidence-like score
            decision_score = model.decision_function(input_vect)[0]
            confidence = min(100, max(0, (abs(decision_score) + 1) * 50))
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.markdown("""
                <div class="prediction-box spam-prediction">
                    <h2>🚫 SPAM DETECTED</h2>
                    <p>This email has been classified as spam.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="prediction-box ham-prediction">
                    <h2>✅ LEGITIMATE EMAIL</h2>
                    <p>This email appears to be legitimate (ham).</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            if confidence is not None:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🎯 Confidence Score</h3>
                    <h2>{confidence:.1f}%</h2>
                    <p>Model confidence in this prediction</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("ℹ️ Confidence score not available for this model type.")
        
        # Additional analysis
        st.markdown("---")
        st.markdown("### 📈 Detailed Analysis")
        
        # Text statistics
        word_count = len(email_text.split())
        char_count = len(email_text)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Word Count", word_count)
        
        with col2:
            st.metric("Character Count", char_count)
        
        with col3:
            st.metric("Average Word Length", f"{char_count/word_count:.1f}" if word_count > 0 else "0")
        
        # Common spam indicators
        spam_indicators = [
            "urgent", "free", "money", "winner", "click", "limited time",
            "bank details", "password", "verify", "suspended", "claim"
        ]
        
        found_indicators = [indicator for indicator in spam_indicators 
                          if indicator.lower() in email_text.lower()]
        
        if found_indicators:
            st.warning(f"⚠️ Potential spam indicators found: {', '.join(found_indicators)}")
        else:
            st.success("✅ No obvious spam indicators detected")
            
    except Exception as e:
        st.error(f"❌ Error during analysis: {e}")

def show_model_info():
    """Display model information and technical details"""
    st.markdown("## 📈 Model Information")
    
    st.markdown("### 🤖 Model Architecture")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Model Type**: Linear Support Vector Classifier (SVC)
        
        **Key Parameters**:
        - C: 1.0 (regularization parameter)
        - max_iter: 3000
        - dual: False
        
        **Training Data**: 25,332 emails (80% of dataset)
        **Test Data**: 6,333 emails (20% of dataset)
        """)
    
    with col2:
        st.markdown("""
        **Feature Extraction**: TF-IDF Vectorization
        
        **Features**: 5,000 most frequent terms
        
        **Preprocessing**:
        - Text cleaning and normalization
        - Stop word removal
        - Tokenization
        - Lowercase conversion
        """)
    
    st.markdown("---")
    
    st.markdown("### 🎯 Performance Metrics")
    
    # Create a performance comparison chart
    models_data = {
        'Model': ['Linear SVC', 'Naive Bayes', 'Decision Tree'],
        'Accuracy': [0.987, 0.975, 0.945],
        'F1-Score': [0.987, 0.975, 0.945]
    }
    
    df_models = pd.DataFrame(models_data)
    
    fig = px.bar(df_models, x='Model', y=['Accuracy', 'F1-Score'],
                 title="Model Performance Comparison",
                 barmode='group')
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### 🔧 Technical Implementation")
    
    st.code("""
# Model Training Process
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

# Feature extraction
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(processed_texts)

# Model training
model = LinearSVC(C=1, max_iter=3000, dual=False)
model.fit(X_train, y_train)

# Model saving
joblib.dump(model, "model_spam_classifier.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    """, language="python")

def show_about_page():
    """Display about page with project information"""
    st.markdown("## ℹ️ About This Project")
    
    st.markdown("""
    ### 📧 Spam Detector AI
    
    This is an intelligent email classification system that uses machine learning to distinguish between spam and legitimate emails.
    
    ### 🎯 Project Goals
    
    - **Automate Email Classification**: Reduce manual spam filtering
    - **High Accuracy**: Achieve >98% classification accuracy
    - **Real-time Processing**: Provide instant analysis results
    - **User-friendly Interface**: Easy-to-use web application
    
    ### 🛠️ Technology Stack
    
    - **Machine Learning**: Scikit-learn, Linear SVC
    - **Natural Language Processing**: NLTK, TF-IDF Vectorization
    - **Web Framework**: Streamlit
    - **Data Visualization**: Plotly, Matplotlib, Seaborn
    - **Data Processing**: Pandas, NumPy
    
    ### 📊 Dataset
    
    The model was trained on a dataset of 31,716 emails:
    - 15,556 legitimate emails (49.04%)
    - 16,160 spam emails (50.96%)
    
    ### 🔬 Methodology
    
    1. **Data Preprocessing**: Text cleaning, normalization, tokenization
    2. **Feature Engineering**: TF-IDF vectorization with 5,000 features
    3. **Model Selection**: Grid search with cross-validation
    4. **Evaluation**: Comprehensive metrics and confusion matrix analysis
    5. **Deployment**: Streamlit web application
    
    ### 📈 Results
    
    - **Accuracy**: 98.7%
    - **Precision**: 98.7%
    - **Recall**: 98.7%
    - **F1-Score**: 98.7%
    
    ### 👨‍💻 Development
    
    This project was developed as part of a Natural Language Processing study,
    focusing on practical applications of machine learning in email security.
    
    ### 📝 License
    
    This project is for educational and research purposes.
    """)

if __name__ == "__main__":
    main() 