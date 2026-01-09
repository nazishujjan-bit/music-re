import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

def load_data(file_path):
    """Load dataset from CSV file"""
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None

def generate_wordcloud(text, config):
    """Generate and display word cloud"""
    wordcloud = WordCloud(**config).generate(text)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Lyrics Word Cloud', fontsize=16)
    plt.show()
    
    return wordcloud
