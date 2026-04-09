import streamlit as st
import feedparser
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import plotly.express as px  # Добавили для красивых графиков

# --- Конфигурация ---
MODEL_PATH = "./models/rubert_news_sentiment"
LABEL_NAMES = ["NEUTRAL", "POSITIVE", "NEGATIVE"]
COLORS = {"POSITIVE": "#c8f7c5", "NEGATIVE": "#ffb3b3", "NEUTRAL": "#f0f2f6"}

st.set_page_config(page_title="News Sentiment Analyzer", layout="wide")

# --- Загрузка модели ---
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
    model.eval()
    return tokenizer, model, device

try:
    tokenizer, model, device = load_model()
except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}")
    st.stop()

# --- Функции ---
@st.cache_data(ttl=300)
def load_news(rss_url, max_items=30):
    try:
        feed = feedparser.parse(rss_url)
        if not feed.entries:
            return []
        items = []
        for entry in feed.entries[:max_items]:
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            link = entry.get("link", "#")
            text = f"{title}. {summary}"
            items.append({"title": title, "summary": summary, "text": text, "link": link})
        return items
    except Exception:
        return []

def predict_sentiment(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred_id = probs.argmax()
    return LABEL_NAMES[pred_id], float(probs[pred_id])

# --- Интерфейс ---
st.title("📊 Мониторинг настроений новостей (RuBERT)")

with st.sidebar:
    st.header("Настройки")
    rss_url = st.text_input("RSS лента", value="https://lenta.ru")
    max_news = st.slider("Количество новостей", 5, 50, 20)
    filter_label = st.multiselect("Фильтр по настроению", LABEL_NAMES, default=LABEL_NAMES)

if st.button("Анализировать новости", use_container_width=True):
    news_data = load_news(rss_url, max_news)
    
    if not news_data:
        st.warning("Не удалось загрузить новости. Проверьте URL ленты.")
    else:
        # Анализ
        processed_news = []
        for item in news_data:
            label, prob = predict_sentiment(item["text"])
            item["label"] = label
            item["prob"] = prob
            processed_news.append(item)

        # Статистика
        df = pd.DataFrame(processed_news)
        counts = df['label'].value_counts().reindex(LABEL_NAMES, fill_value=0).reset_index()
        counts.columns = ['Sentiment', 'Count']

        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Статистика")
            fig = px.pie(counts, values='Count', names='Sentiment', 
                         color='Sentiment', color_discrete_map=COLORS)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Лента новостей")
            # Фильтрация
            display_df = df[df['label'].isin(filter_label)]
            
            for _, row in display_df.iterrows():
                st.markdown(
                    f"""
                    <div style="background-color:{COLORS[row['label']]}; padding:15px; border-radius:10px; margin-bottom:10px; border: 1px solid #ddd">
                        <span style="color:#333; font-weight:bold;">{row['label']} ({row['prob']:.2%})</span><br>
                        <a href="{row['link']}" style="text-decoration:none; color:black; font-size:1.1em; font-weight:600;">{row['title']}</a><br>
                        <p style="color:#444; font-size:0.9em; margin-top:5px;">{row['summary']}</p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
