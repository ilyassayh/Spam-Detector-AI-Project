# 📧 Spam Detector AI

An intelligent email classification system that uses machine learning to distinguish between spam and legitimate emails. Built with Streamlit for a user-friendly web interface.

## 🎯 Features

- **High Accuracy**: 98.7% classification accuracy
- **Real-time Analysis**: Instant email classification
- **Interactive Interface**: User-friendly Streamlit web app
- **Visual Analytics**: Word clouds and data insights
- **Sample Testing**: Built-in examples for testing
- **Confidence Scores**: Model confidence for predictions

## 🛠️ Technology Stack

- **Machine Learning**: Scikit-learn, Linear SVC
- **Natural Language Processing**: NLTK, TF-IDF Vectorization
- **Web Framework**: Streamlit
- **Data Visualization**: Plotly, Matplotlib, Seaborn
- **Data Processing**: Pandas, NumPy

## 📊 Dataset

The model was trained on a dataset of 31,716 emails:
- 15,556 legitimate emails (49.04%)
- 16,160 spam emails (50.96%)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

## 📁 Project Structure

```
nlp streamlit/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── model_spam_classifier.pkl       # Trained machine learning model
├── tfidf_vectorizer.pkl           # TF-IDF vectorizer
├── wordcloud_spam.png             # Spam word cloud visualization
├── wordcloud_ham.png              # Ham word cloud visualization
└── notebook_NLP.ipynb             # Jupyter notebook with analysis
```

## 🎮 How to Use

### 1. Home Page
- Overview of the project
- Key metrics and features
- How the system works

### 2. EDA Results
- Dataset statistics and distribution
- Word cloud visualizations
- Model performance metrics

### 3. Test Emails
- Paste email content for analysis
- Use sample emails for testing
- View detailed analysis results

### 4. Model Info
- Technical details about the model
- Performance comparisons
- Implementation code

### 5. About
- Project information and goals
- Technology stack details
- Methodology and results

## 🔬 Model Details

### Architecture
- **Model Type**: Linear Support Vector Classifier (SVC)
- **Feature Extraction**: TF-IDF Vectorization (5,000 features)
- **Preprocessing**: Text cleaning, normalization, tokenization

### Performance Metrics
- **Accuracy**: 98.7%
- **Precision**: 98.7%
- **Recall**: 98.7%
- **F1-Score**: 98.7%

## 📈 Results

The model achieves excellent performance across all metrics:

| Metric | Ham | Spam |
|--------|-----|------|
| Accuracy | 99% | 99% |
| Precision | 99% | 99% |
| Recall | 99% | 99% |
| F1-Score | 99% | 99% |

## 🧪 Testing Examples

The application includes sample emails for testing:

1. **Spam Example**: Contains typical spam indicators like "URGENT", "winner", "money"
2. **Ham Example**: Professional business email
3. **Suspicious Email**: Phishing attempt with security claims

## 🔧 Customization

### Adding New Features
- Modify `app.py` to add new pages or functionality
- Update the sidebar navigation in the `main()` function
- Add new analysis functions as needed

### Model Improvements
- Retrain the model with new data
- Experiment with different algorithms
- Adjust hyperparameters for better performance

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Feel free to contribute to this project by:
- Reporting bugs
- Suggesting new features
- Improving documentation
- Enhancing the model

## 📞 Support

If you encounter any issues or have questions:
1. Check the error messages in the terminal
2. Ensure all dependencies are installed correctly
3. Verify that model files are present in the project directory

## 🔄 Updates

- **v1.0**: Initial release with basic spam detection
- Enhanced UI with multiple pages
- Added visualizations and analytics
- Improved error handling and user experience

---

**Happy Spam Detection! 🚀** 