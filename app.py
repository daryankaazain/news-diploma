import streamlit as st
import feedparser
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd

# Загрузка обученной модели
MODEL_PATH = "./rubert_news_sentiment"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()

label_names = ["NEUTRAL", "POSITIVE", "NEGATIVE"]  # порядок 0,1,2

@st.cache_data(ttl=300)  # кешируем новости на 5 минут
def load_news(rss_url, max_items=30):
    feed = feedparser.parse(rss_url)
    items = []
    for entry in feed.entries[:max_items]:
        title = entry.get("title", "")
        summary = entry.get("summary", "")
        text = f"{title}. {summary}"
        items.append({"title": title, "summary": summary, "text": text})
    return items

def predict_sentiment(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred_id = int(probs.argmax())
    return label_names[pred_id], float(probs[pred_id])


st.title("Мониторинг настроений новостей (RuBERT)")

default_rss = "https://feeds.bbci.co.uk/news/world/rss.xml"
rss_url = st.text_input("RSS лента новостей", value=default_rss)

if st.button("Обновить новости"):
    news = load_news(rss_url)
    sentiments = []

    for item in news:
        label, prob = predict_sentiment(item["text"])
        item["label"] = label
        item["prob"] = prob
        sentiments.append(label)

    st.subheader("Распределение настроений")

    label_names = ["NEUTRAL", "POSITIVE", "NEGATIVE"]
    counts = [sentiments.count(l) for l in label_names]
    df_counts = pd.DataFrame({"label": label_names, "count": counts})

    st.bar_chart(df_counts, x="label", y="count")

    st.subheader("Новости")
    for item in news:
        # ✅ ИСПРАВЛЕНИЕ: комментарий перенесён после закрывающей скобки словаря
        color = {
            "POSITIVE": "#c8f7c5",   # ярко-зелёный
            "NEGATIVE": "#ffb3b3",   # ярко-красный/розовый
            "NEUTRAL": "#d9d9d9"     # ярко-серый
        }[item["label"]]
        
        st.markdown(
            f"<div style='background-color:{color}; padding:8px; margin-bottom:6px; border-radius:4px;'>"
            f"<b>{item['label']}</b> ({item['prob']:.2f})<br>"
            f"{item['title']}<br>"
            f"<span style='font-size:90%'>{item['summary']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
