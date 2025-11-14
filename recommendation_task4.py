import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = [
    {"title": "Deep Learning with TensorFlow", "tags": "deep learning neural networks tensorflow keras"},
    {"title": "Machine Learning with Scikit-learn", "tags": "machine learning scikit-learn classification regression clustering"},
    {"title": "Natural Language Processing with Transformers", "tags": "nlp transformers huggingface text generation sentiment analysis"},
    {"title": "Computer Vision with OpenCV", "tags": "computer vision opencv image processing object detection"},
    {"title": "AI Ethics and Responsible AI", "tags": "ethics fairness bias transparency accountability"},
    {"title": "Reinforcement Learning with Python", "tags": "reinforcement learning agents q-learning policy gradient"},
    {"title": "Generative AI with GANs", "tags": "generative adversarial networks gans image synthesis deep learning"},
    {"title": "Speech Recognition with DeepSpeech", "tags": "speech recognition audio processing deepspeech voice ai"},
    {"title": "AI for Healthcare", "tags": "healthcare diagnostics medical imaging deep learning ai"},
    {"title": "AI in Finance", "tags": "finance forecasting trading fraud detection machine learning"},
    {"title": "AI for Games", "tags": "game ai minimax reinforcement learning pathfinding"},
    {"title": "AI with Hugging Face", "tags": "huggingface transformers nlp pretrained models"},
    {"title": "AI for Beginners", "tags": "introduction basics machine learning deep learning ai"},
]

df = pd.DataFrame(data)


vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['tags'])

def recommend(user_input, top_n=5):
    
    user_vec = vectorizer.transform([user_input])
    

    similarity_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    

    ranked_indices = similarity_scores.argsort()[::-1][:top_n]
    
    print("\n🔍 Top AI Recommendations for You:\n")
    for i in ranked_indices:
        print(f"✅ {df.iloc[i]['title']} — Score: {similarity_scores[i]:.2f}")

if __name__ == "__main__":
    print("🧠 Welcome to the AI Recommendation System!")
    print("Tell me what you're interested in (e.g., 'I like NLP and transformers'):\n")
    user_input = input("Your interests: ")
    recommend(user_input)
