import re
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

class TextPreprocessors:
    def __init__(self, vectorization='tfidf', max_features=20000, ngram_range=(1,2),
                 min_df=5, max_df=0.9, remove_stopwords=True, lemmatize=True, n_process=1):
        self.vectorization = vectorization
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.n_process = n_process

        if self.lemmatize:
            self.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

        if vectorization == 'bow':
            raise NotImplementedError("Use TF-IDF for batch processing")
        else:
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words=None,
                min_df=min_df,
                max_df=max_df,
                smooth_idf=True,
                sublinear_tf=True
            )

    @staticmethod
    def clean_text(text):
        text = text.lower().strip()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text

    def tokenize(self, texts):
        cleaned = [self.clean_text(t) for t in texts]
        if self.lemmatize:
            docs = self.nlp.pipe(cleaned, batch_size=1000, n_process=self.n_process)
            return [" ".join([tok.lemma_ for tok in doc if tok.is_alpha and not tok.is_stop]) for doc in docs]
        else:
            return [" ".join(re.findall(r'\b[a-zA-Z]+\b', t)) for t in cleaned]

    def fit_transform(self, texts):
        processed = self.tokenize(texts)
        return self.vectorizer.fit_transform(processed)

    def transform(self, texts):
        processed = self.tokenize(texts)
        return self.vectorizer.transform(processed)

    def batch_transform(self, texts, batch_size=50000):
        """Yield TF-IDF matrices in batches"""
        for start in range(0, len(texts), batch_size):
            yield self.transform(texts[start:start+batch_size])
