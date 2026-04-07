from collections import defaultdict, Counter
import math

class NGramModel:
    def __init__(self):
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.trigram_counts = defaultdict(Counter)
        self.total_tokens = 0
        self.vocab = set()

    def train(self, tokenized_texts):
        for tokens in tokenized_texts:
            self.total_tokens += len(tokens)
            self.vocab.update(tokens)
            for i in range(len(tokens)):
                self.unigram_counts[tokens[i]] += 1
                if i > 0:
                    self.bigram_counts[tokens[i-1]][tokens[i]] += 1
                if i > 1:
                    self.trigram_counts[(tokens[i-2], tokens[i-1])][tokens[i]] += 1

    def unigram_prob(self, word):
        if self.total_tokens == 0: return float('-inf')
        prob = self.unigram_counts[word] / self.total_tokens
        return math.log(prob) if prob > 0 else float('-inf')

    def bigram_prob(self, w1, w2):
        count_w1 = self.unigram_counts[w1]
        count_w1_w2 = self.bigram_counts[w1][w2]
        if count_w1 == 0 or count_w1_w2 == 0:
            return float('-inf')
        return math.log(count_w1_w2 / count_w1)

    def trigram_prob(self, w1, w2, w3):
        count_w1_w2 = self.bigram_counts[w1][w2]
        count_w1_w2_w3 = self.trigram_counts[(w1, w2)][w3]
        if count_w1_w2 == 0 or count_w1_w2_w3 == 0:
            return float('-inf')
        return math.log(count_w1_w2_w3 / count_w1_w2)

    def get_log_probability(self, *args):
        """
        Flexible interface that handles 1, 2, or 3 arguments.
        *args can be (w3,), (w2, w3), or (w1, w2, w3)
        """
        n = len(args)
        if n == 3:
            w1, w2, w3 = args
            # Try trigram -> backoff to bigram -> backoff to unigram
            logp = self.trigram_prob(w1, w2, w3)
            if logp != float('-inf'): return logp
            logp = self.bigram_prob(w2, w3)
            if logp != float('-inf'): return logp
            return self.unigram_prob(w3)
        
        elif n == 2:
            w2, w3 = args
            logp = self.bigram_prob(w2, w3)
            if logp != float('-inf'): return logp
            return self.unigram_prob(w3)
            
        elif n == 1:
            return self.unigram_prob(args[0])
            
        else:
            raise ValueError(f"Invalid n-gram length: {n}. Expected 1, 2, or 3.")