import json
import os
import numpy as np
import re
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics.pairwise import cosine_similarity


MODEL_PATH = "faq_model.pkl"
VECTORIZER_PATH = "faq_vectorizer.pkl"  # Not used anymore
FAQ_PATH = "faq.json"


# Load Sentence-BERT model
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')


# Load FAQs from the JSON file
def load_faqs():
   if not os.path.exists(FAQ_PATH):
       return []
   with open(FAQ_PATH, "r") as file:
       return json.load(file)


# Save FAQs
def save_faqs(faq_data):
   with open(FAQ_PATH, "w") as file:
       json.dump(faq_data, file, indent=2)


# Clean questions (remove punctuation, lowercase)
def clean(text):
   return re.sub(r"[^a-zA-Z0-9\s]", "", text.lower().strip())


# Convert sentence to embeddings using Sentence-BERT
def sentence_to_vector(sentence):
   return sentence_model.encode(clean(sentence))


# Train models using GaussianNB, KNN, and store embeddings for cosine similarity
def train_model(faq_data):
   questions = [item['question'] for item in faq_data]
   answers = [item['answer'] for item in faq_data]


   # Precompute the sentence embeddings
   X = np.array([sentence_to_vector(q) for q in questions])
   y = np.array(answers)


   # KNN Classifier
   knn_model = KNeighborsClassifier(n_neighbors=3, metric='cosine')
   knn_model.fit(X, y)


   # Gaussian Naive Bayes
   nb_model = GaussianNB()
   nb_model.fit(X, y)


   # Save models
   joblib.dump(knn_model, "knn_model.pkl")
   joblib.dump(nb_model, "nb_model.pkl")
   joblib.dump(X, "faq_embeddings.pkl")
   joblib.dump(y, "faq_answers.pkl")


# Load the trained models and embeddings
def load_model():
   faq_data = load_faqs()
   if not os.path.exists("knn_model.pkl") or not os.path.exists("nb_model.pkl"):
       if faq_data:
           train_model(faq_data)
   knn_model = joblib.load("knn_model.pkl")
   nb_model = joblib.load("nb_model.pkl")
   faq_embeddings = joblib.load("faq_embeddings.pkl")
   faq_answers = joblib.load("faq_answers.pkl")
   return knn_model, nb_model, faq_embeddings, faq_answers


# Predict the best answer using an ensemble of models with averaging
def get_best_answer(user_input, faq_data):
   if not faq_data:
       return None


   knn_model, nb_model, faq_embeddings, faq_answers = load_model()


   # User input vector
   user_vec = sentence_to_vector(user_input).reshape(1, -1)


   # 1. KNN prediction
   knn_predicted_answer = knn_model.predict(user_vec)[0]
   knn_confidence = np.max(knn_model.predict_proba(user_vec))


   # 2. GaussianNB prediction
   nb_predicted_answer = nb_model.predict(user_vec)[0]
   nb_confidence = np.max(nb_model.predict_proba(user_vec))


   # 3. Cosine Similarity-based prediction (Pure retrieval-based matching)
   cosine_similarities = cosine_similarity(user_vec, faq_embeddings)
   cosine_best_index = np.argmax(cosine_similarities)
   cosine_best_answer = faq_answers[cosine_best_index]
   cosine_confidence = cosine_similarities[0][cosine_best_index]


   # Averaging the confidence scores of the three models
   average_confidence = (knn_confidence + nb_confidence + cosine_confidence) / 3
   print(average_confidence)
   # Select the best answer based on averaging
   if average_confidence > 0.62:
       # Choose the most confident prediction
       answer_confidences = [knn_confidence, nb_confidence, cosine_confidence]
       max_confidence_index = np.argmax(answer_confidences)


       if max_confidence_index == 0:
           final_answer = knn_predicted_answer
       elif max_confidence_index == 1:
           final_answer = nb_predicted_answer
       else:
           final_answer = cosine_best_answer
   else:
       # If confidence is low, fallback to retrieval-based matching
       final_answer = None
  
   return final_answer


# Learn new Q&A and retrain models
def learn_new(user_q, user_a):
   faq_data = load_faqs()
   faq_data.append({"question": user_q, "answer": user_a})
   save_faqs(faq_data)
   train_model(faq_data)
