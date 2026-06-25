# nltk_utils.py
import numpy as np
import nltk
from nltk.stem.porter import PorterStemmer

# NLTK ka tokenizer model download karein (pehli dafa run karne par)
nltk.download('punkt')

stemmer = PorterStemmer()

def tokenize(sentence):
    """
    Sentence ko chote words (tokens) mein todta hai
    Example: "Kya Casio stock mein hai" -> ["Kya", "Casio", "stock", "mein", "hai"]
    """
    return nltk.word_tokenize(sentence)

def stem(word):
    """
    Word ki root form nikalta hai (e.g., 'watches', 'watching' -> 'watch')
    """
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, words):
    """
    Array return karta hai (1 agar word sentence mein hai, 0 agar nahi)
    """
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words: 
            bag[idx] = 1
    return bag