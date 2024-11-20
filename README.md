# ⚖️ AI Fake News Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Library](https://img.shields.io/badge/Library-HuggingFace%20Transformers-orange)
![Framework](https://img.shields.io/badge/Framework-Streamlit-red)

## 📌 Project Overview
This project is a **Deep Learning-based Fake News Detection System** that utilizes the **BERT (Bidirectional Encoder Representations from Transformers)** model to classify news articles as either **REAL** or **FAKE**. 

Unlike traditional machine learning models (like Logistic Regression), BERT understands the *context* of words in a sentence, making it highly effective for identifying misinformation.

## 🚀 Features
* **State-of-the-Art Model:** Fine-tuned `bert-base-uncased` model.
* **Interactive UI:** Built with **Streamlit** for real-time testing.
* **Confidence Score:** Displays the probability percentage of the prediction.
* **Bias Mitigation:** Trained on cleaned data to remove publisher bias (e.g., removing "Reuters" tags).

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/shivraut123/Fake-News-Detector.git](https://github.com/shivraut123/Fake-News-Detector.git)
cd Fake-News-Detector
## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.