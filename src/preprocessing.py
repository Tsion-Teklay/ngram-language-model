import re
from collections import Counter

def tokenize(text):
    # Convert to lowercase and remove non-alphabetic characters
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return tokens

def add_sentence_tokens(tokens):
    # Standard markers for start and end of sentence
    return ["<s>", "<s>"] + tokens + ["</s>"] 
    # Note: We use two <s> for trigrams so we can always look back 2 steps

def build_vocab(tokenized_texts, min_freq=2):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)

    vocab = {word for word, freq in counter.items() if freq >= min_freq}
    vocab.add("<UNK>")
    vocab.add("<s>")
    vocab.add("</s>")
    return vocab

def replace_unk(tokens, vocab):
    return [word if word in vocab else "<UNK>" for word in tokens]