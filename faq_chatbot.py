from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# FAQ Data
faq_questions = [
    "What is AI?",
    "What is Machine Learning?",
    "What is Python?",
    "How do I install Python?",
    "What is Data Science?"
]

faq_answers = [
    "Artificial Intelligence is the simulation of human intelligence by machines.",
    "Machine Learning is a subset of AI that enables computers to learn from data.",
    "Python is a high-level programming language.",
    "You can install Python from the official website python.org.",
    "Data Science is the process of extracting useful insights from data."
]

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# Convert FAQs into vectors
faq_vectors = vectorizer.fit_transform(faq_questions)

# Chat Loop
while True:
    user_question = input("You: ")

    if user_question.lower() == "exit":
        print("Bot: Goodbye!")
        break

    # Convert user question into vector
    user_vector = vectorizer.transform([user_question])

    # Find similarity
    similarity = cosine_similarity(user_vector, faq_vectors)

    index = similarity.argmax()

    print("Bot:", faq_answers[index])
