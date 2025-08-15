import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

# Load spaCy NLP model
nlp = spacy.load("en_core_web_md")

# Load FAQs from the JSON file
def load_faqs():
    with open("faq.json", "r") as file:
        return json.load(file)

# Save new Q&A to the FAQ JSON
def save_faqs(faq_data):
    with open("faq.json", "w") as file:
        json.dump(faq_data, file, indent=2)

# Get the best answer using TF-IDF + semantic similarity
def get_best_answer(user_input, faq_data):
    questions = [item['question'] for item in faq_data]
    answers = [item['answer'] for item in faq_data]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(questions)
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, tfidf_matrix)
    best_idx = np.argmax(similarity)
    tfidf_score = similarity[0][best_idx]

    # Semantic similarity using spaCy
    user_doc = nlp(user_input)
    faq_doc = nlp(questions[best_idx])
    semantic_score = user_doc.similarity(faq_doc)

    # Combine both scores
    final_score = 0.6 * tfidf_score + 0.4 * semantic_score

    if final_score > 0.5:
        return answers[best_idx]
    else:
        return None

# Let the bot learn a new Q&A
def learn_new(user_q, user_a):
    faq_data = load_faqs()
    faq_data.append({"question": user_q, "answer": user_a})
    save_faqs(faq_data)
