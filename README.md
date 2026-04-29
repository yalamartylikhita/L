# 📦 Demand & Forecasting in Supply Chain Management

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-8E75B2?style=for-the-badge&logo=google&logoColor=white)](https://aistudio.google.com/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

A comprehensive, AI-powered interactive dashboard designed for supply chain professionals. Built with **Streamlit** and driven by the **Google Gemini LLM**, this application provides in-depth demand forecasting, store performance analytics, and actionable supply chain insights using Walmart historical sales data.

## ✨ Features

- **📈 Sales Overview**: Visualize aggregate historical sales trends and compare average sales by month with interactive charts.
- **🏪 Store Analysis**: Compare performance across different stores (total sales, average sales, variance) and identify seasonal patterns via monthly heatmaps.
- **🔮 Forecasting Engine**: Predict future demand using multiple statistical models:
  - Moving Average
  - Exponential Smoothing
  - Linear Regression
- **🎄 Holiday Impact**: Analyze the "Holiday Premium" to see how holidays impact sales volume versus non-holiday weeks.
- **🔗 Correlation Analysis**: Discover how external factors like Temperature, CPI, Fuel Price, and Unemployment correlate with weekly sales.
- **🤖 AI-Powered Insights**: An integrated chatbot powered by **Google Gemini** to answer your questions about demand patterns, inventory optimization, and supply chain strategies.

## 🛠️ Tech Stack

- **Frontend/Framework**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Data Visualization**: Plotly
- **Large Language Model**: Google Generative AI (Gemini 1.5 Flash / Pro)

## 📂 Project Structure

```text
├── app.py               # Main Streamlit application
├── charts.py            # Plotly chart generation functions
├── utils.py             # Data loading, processing, and forecasting logic
├── requirements.txt     # Python dependencies
├── Walmart.csv          # Walmart historical sales dataset
└── README.md            # Project documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher installed
- A Google Gemini API key (Get one for free at [Google AI Studio](https://aistudio.google.com/apikey))

### Installation

1. **Clone the repository (or download the files):**
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. Start the Streamlit server:
   ```bash
   streamlit run app.py
   ```
2. The application will automatically open in your default web browser at `http://localhost:8501`.

## 💡 How to Use the AI Assistant

1. Navigate to the **🤖 LLM Insights** tab.
2. Enter your Gemini API key in the provided secure input field.
3. Click **"Test Connection"** to verify.
4. Use the quick prompts or ask custom questions like:
   - *"Analyze seasonal demand patterns and their impact on the supply chain."*
   - *"Which stores need inventory optimization and why based on the data?"*

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
