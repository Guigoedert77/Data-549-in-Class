# DATA-549 Project: Twitter US Airline Sentiment Analysis

**Team:** Guilherme Goedert, Jeni Lopez, Ethan Schultz · Prof. Oscar Aguilar · Fall 2026

Sentiment analysis for marketing: what do customers like and dislike about U.S. airlines?

- **Kaggle (public):** https://www.kaggle.com/code/guilhermegoedert/data-549-twitter-us-airline-sentiment-analysis
- **Notebook:** [`DATA549_Airline_Sentiment_Project.ipynb`](DATA549_Airline_Sentiment_Project.ipynb)
- **Data:** [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- **App:** [Cabin Voice](https://cabinvoice.streamlit.app)

**Highlights:** TF-IDF (uni + bigrams) + VADER + meta features → tuned Linear SVM, **macro F1 = 0.776, accuracy = 82.6%** on the held-out test set (VADER baseline: 0.508). NMF topic modeling on negative tweets recovers the complaint categories without labels.
