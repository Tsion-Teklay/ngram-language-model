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

def build_vocab(tokenized_texts, min_freq=1):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)
    
    # 1. Filter words by frequency
    vocab = {word for word, freq in counter.items() if freq >= min_freq}
    
    # 2. Logic to ensure <UNK> is actually useful:
    # If min_freq is 1, we manually force a small set of rare words 
    # to be <UNK> so the model "learns" its probability.
    if min_freq == 1:
        # Pick a few very rare words (frequency 1) to sacrifice to <UNK>
        rare_words = [word for word, freq in counter.items() if freq == 1]
        # Remove the first 5% of rare words from vocab so they become <UNK>
        sacrifice_count = max(1, len(rare_words) // 20) 
        for i in range(sacrifice_count):
            vocab.discard(rare_words[i])

    vocab.update(["<UNK>", "<s>", "</s>"])
    return vocab


def replace_unk(tokens, vocab):
    return [word if word in vocab else "<UNK>" for word in tokens]