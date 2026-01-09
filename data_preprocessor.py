import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

class DataPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords
        tokens = [word for word in tokens if word not in self.stop_words]
        
        # Lemmatization (optional - you can use stemming instead)
        # tokens = [self.lemmatizer.lemmatize(word) for word in tokens]
        
        return " ".join(tokens)
    
    def prepare_dataset(self, df, sample_size=None):
        """Prepare dataset for recommendation system"""
        # Remove unnecessary columns
        df = df.drop('link', axis=1, errors='ignore')
        
        # Sample data if needed
        if sample_size and sample_size < len(df):
            df = df.sample(sample_size, random_state=42)
        
        # Reset index
        df = df.reset_index(drop=True)
        
        # Preprocess lyrics
        print("Preprocessing lyrics...")
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        print(f"Dataset prepared. Shape: {df.shape}")
        return df
