# 💬 AI-Powered FAQ Customer Support Chatbot

An intelligent, self-learning chatbot that answers Frequently Asked Questions (FAQs) using a hybrid NLP approach. Built with Python and Streamlit, the bot improves over time by learning from user interactions.

---

## 📌 Features

- ✅ **Instant FAQ Responses** via semantic search and ML-based predictions  
- 🧠 **Hybrid Model** combining Sentence-BERT, KNN, GaussianNB & Cosine Similarity  
- 🪄 **Self-Learning Capability** – users can teach the bot new Q&A pairs  
- 📂 **Dynamic Knowledge Base** stored in `faq.json`  
- 🖼️ **User-Friendly Interface** built with Streamlit  
- 🚀 **No Login Required**, easy-to-use, real-time feedback loop

---

## 📁 Project Structure

```
├── app.py                # Streamlit-based frontend
├── chatbot_core.py       # Core logic for embedding, prediction & learning
├── faq.json              # Initial knowledge base of FAQs
├── knn_model.pkl         # Serialized KNN model
├── nb_model.pkl          # Serialized GaussianNB model
├── faq_embeddings.pkl    # Stored SBERT vectors
├── faq_answers.pkl       # Corresponding answers
```

---

## 🔄 Workflow

1. **Load Knowledge Base** from `faq.json`
2. **Preprocess & Embed** questions using Sentence-BERT
3. **Predict Answers** using:
   - K-Nearest Neighbors (KNN)
   - Gaussian Naive Bayes (GNB)
   - Cosine Similarity
4. **Confidence Averaging** to select final answer
5. **Learn New Data** when unsure – user can teach the chatbot
6. **Update & Retrain Models** dynamically

---

## 🛠️ Technologies Used

- Python  
- [Streamlit](https://streamlit.io/)  
- [Sentence-BERT](https://arxiv.org/abs/1908.10084)  
- scikit-learn (KNN, GNB)  
- NumPy, Joblib

---

## 💡 Future Enhancements

- 🔐 Add user login/authentication  
- 🗂️ Category-wise FAQ organization  
- 🗣️ Voice and multilingual support  
- 💾 Migrate knowledge base to a database (e.g., MongoDB)

---

## 🖼️ Sample Outputs

- ✅ Known question → auto-response  
- ❓ Unknown question → prompts for user input  
- 🧠 Learns new Q&A → updates models automatically  
- 📋 View all current FAQs with a single click  

---

## 📄 License

This project is part of an academic submission and is intended for educational and non-commercial use only.
