import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MusicRecommendationSystem:
    def __init__(self, max_features=5000):
        self.tfidf_vectorizer = TfidfVectorizer(max_features=max_features)
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.df = None
        
    def train(self, df, text_column='cleaned_text'):
        """Train the recommendation system"""
        self.df = df
        print("Training TF-IDF vectorizer...")
        
        # Create TF-IDF matrix
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(df[text_column])
        
        # Calculate cosine similarity
        print("Calculating cosine similarity...")
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        print("Training completed!")
        return self
    
    def recommend_songs(self, song_name, top_n=5):
        """Recommend songs based on similarity"""
        if self.df is None or self.cosine_sim is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Find song index
        idx = self.df[self.df['song'].str.lower() == song_name.lower()].index
        
        if len(idx) == 0:
            # Try partial match
            matches = self.df[self.df['song'].str.contains(song_name, case=False, na=False)]
            if len(matches) > 0:
                print(f"Exact match not found. Showing matches for '{song_name}':")
                print(matches[['artist', 'song']].head())
                return None
            return pd.DataFrame({"Error": [f"Song '{song_name}' not found in dataset."]})
        
        idx = idx[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort by similarity score
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N recommendations (excluding the song itself)
        sim_scores = sim_scores[1:top_n + 1]
        
        # Get song indices
        song_indices = [i[0] for i in sim_scores]
        
        # Create recommendations dataframe
        recommendations = self.df[['artist', 'song']].iloc[song_indices].copy()
        recommendations['similarity_score'] = [i[1] for i in sim_scores]
        
        return recommendations
    
    def get_song_list(self, artist=None):
        """Get list of available songs"""
        if self.df is None:
            return pd.DataFrame()
        
        if artist:
            return self.df[self.df['artist'].str.contains(artist, case=False, na=False)][['artist', 'song']]
        else:
            return self.df[['artist', 'song']].sample(20)  # Show random 20 songs
