from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
from supabase import create_client, Client
from datetime import datetime
import nltk
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

class Analyzer:
    def __init__(self, text):
        self.text = text.lower().strip()
        self.lematized_text = ""
        self.sentiment_score = 0.0
        self.k = 3
        self.url: str = os.environ.get('SUPABASE_URL')
        self.key: str = os.environ.get('SUPABASE_KEY')
        self.supabase: Client = None
        if self.url and self.key:
            self.supabase = create_client(self.url, self.key)
        self.Time = datetime.now().strftime("%B %d, %Y %I:%M %p")
        self.X_train = []
        self.y_train = []

    # tokenization part:
    def tokenization(self):
        print("Processing text...")
        tokens = word_tokenize(self.text)
        stop = set(stopwords.words('english'))
        lem = WordNetLemmatizer()

        filtered = [lem.lemmatize(w) for w in tokens if w.isalpha() and w not in stop and len(w) >= 4]
        self.lematized_text = " ".join(filtered)
        print("Cleaned Lyrics:", self.lematized_text)
        return self.lematized_text

    def sentimental_analysis(self):
        if not self.lematized_text:
            print("No text to analyze")
            return 0.0

        analyzer = SentimentIntensityAnalyzer()
        scores = analyzer.polarity_scores(self.lematized_text)
        self.sentiment_score = scores['compound']

        print(f"Sentiment Score (Y-Axis): {self.sentiment_score}")
        return self.sentiment_score

    def loading_training_data(self):
        if not self.supabase:
            print("Supabase credentials missing, skipping training data load.")
            return

        print("Fetching training data from Supabase...")
        try:
            response = self.supabase.table('training_data').select("*").execute()
            data = response.data

            X_train = []
            y_train = []

            for row in data:
                X_train.append([row['bpm'], row['sentiment_score']])
                y_train.append(row['genre_label'])

            self.X_train = np.array(X_train)
            self.y_train = np.array(y_train)
            print("Data loaded successfully!")
        except Exception as e:
            print(f"Error loading training data: {e}")

    def _euclidean_distance(self, point1, point2):
        return np.sqrt(np.sum((point1 - point2)**2))

    def predict(self, new_song_bpm):
        if len(self.X_train) == 0:
            print("No training data loaded for prediction")
            return "Unknown"

        new_song_data = np.array([new_song_bpm, self.sentiment_score])

        distances = [self._euclidean_distance(new_song_data, x) for x in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_genres = [self.y_train[i] for i in k_indices]

        most_common = Counter(k_nearest_genres).most_common(1)
        predicted_genre = most_common[0][0]

        print(f"Predicted Genre: {predicted_genre}")
        return predicted_genre

    #Logs information to supabase
    def log_new_information(self, filename, bpm, genre):
        if not self.supabase:
            print("Supabase credentials missing, skipping logging.")
            return

        print(f"Logging {filename} to Supabase history...")
        new_record = {
            'filename': filename,
            'extracted_text': self.lematized_text,
            'calculated_bpm': bpm,
            'calculated_sentiment': self.sentiment_score,
            'predicted_genre': genre,
            'Date': self.Time
        }
        try:
            self.supabase.table("analysis_history").insert(new_record).execute()
            print("Successfully logged to database!")
        except Exception as e:
            print(f"Error logging to Supabase: {e}")
