import re
from collections import Counter

def tokenize(text):
    # Convert to lowercase and split into words
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return tokens

def add_sentence_tokens(tokens):
    return ["<s>"] + tokens + ["</s>"]

def build_vocab(tokenized_texts, min_freq=2):
    # count word frequencies
    counter = Counter()

    for tokens in tokenized_texts:
        counter.update(tokens)

    # filter out low frequency words
    vocab = set()
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab.add(word)
    vocab.add("<UNK>")  # add unknown token
    return vocab

def replace_unk(tokens, vocab):
    return [word if word in vocab else "<UNK>" for word in tokens]