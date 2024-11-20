import streamlit as st
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification

# 1. Page Configuration
st.set_page_config(
    page_title="AI Fake News Detector", 
    page_icon="⚖️",
    layout="centered"
)

# 2. Load Model & Tokenizer
@st.cache_resource
def load_model():
    model_path = "./bert_fake_news_model"
    try:
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertForSequenceClassification.from_pretrained(model_path)
        return tokenizer, model
    except OSError:
        st.error("Could not find the model folder. Make sure 'bert_fake_news_model' is in the same directory.")
        return None, None

tokenizer, model = load_model()

# 3. Prediction Function
def predict_news(text):
    device = torch.device("cpu")
    model.to(device)
    
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=512
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = F.softmax(outputs.logits, dim=1)
    pred_label = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred_label].item()
    
    return pred_label, confidence

# 4. The User Interface
st.title("⚖️ Fake News Detection with BERT")
st.markdown("This app uses a **Deep Learning Model (BERT)** trained to classify news as **Fake** or **True**.")

# --- DOMAIN BIAS DISCLAIMER (Added Section) ---
with st.expander("ℹ️ Read about Model Limitations (Domain Bias)"):
    st.info(
        """
        **Note:** This model was trained specifically on **US Political News** and **World Government News**.
        
        If you test it with Sports, Tech, or Entertainment news, it may give inaccurate results. 
        In Machine Learning, this is called **Domain Bias**.
        
        *"To make it work for Sports, we would need to retrain it with a Sports dataset."*
        """
    )
# -----------------------------------------------

# Input Box
news_text = st.text_area("Paste the news article here:", height=200, placeholder="Ex: United Nations officials are meeting today...")

if st.button("Analyze News"):
    if not news_text.strip():
        st.warning("Please enter some text first.")
    elif model is None:
        st.error("Model not loaded.")
    else:
        with st.spinner("Reading article..."):
            label, score = predict_news(news_text)
            
        # Display Results
        st.markdown("---")
        if label == 0:
            st.error(f"🚨 **FAKE NEWS DETECTED**")
            st.progress(score)
            st.write(f"Confidence: **{score*100:.2f}%**")
        else:
            st.success(f"✅ **TRUE NEWS**")
            st.progress(score)
            st.write(f"Confidence: **{score*100:.2f}%**")

# Footer
st.markdown("---")
st.caption("Powered by Hugging Face Transformers & Streamlit")
