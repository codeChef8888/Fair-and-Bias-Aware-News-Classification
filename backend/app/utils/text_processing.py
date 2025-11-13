import re
import ssl
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt_tab')
    # nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

class TextPreprocessor:
    def __init__(self):
        self.stopwords_list = stopwords.words('english')
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """Remove punctuation, special characters, and convert to lowercase"""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """Split text into tokens"""
        return word_tokenize(text)
    
    def remove_stopwords_and_numbers(self, tokens):
        """Remove stopwords and numeric tokens"""
        return [token for token in tokens if token not in self.stopwords_list and not token.isdigit()]
    
    def lemmatize_tokens(self, tokens):
        """Lemmatize tokens to their root form"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_text(self, text, return_tokens=False):
        """Complete preprocessing pipeline"""
        cleaned_text = self.clean_text(text)
        tokens = self.tokenize(cleaned_text)
        tokens_no_stopwords = self.remove_stopwords_and_numbers(tokens)
        tokens_lemmatized = self.lemmatize_tokens(tokens_no_stopwords)
        
        if return_tokens:
            return tokens_lemmatized
        return ' '.join(tokens_lemmatized)

