import math

class InterpolatedModel:
    def __init__(self, ngram_model, lambdas=(0.6, 0.3, 0.1)):
        self.model = ngram_model
        # Ensure lambdas sum to 1 (good practice)
        self.l1, self.l2, self.l3 = lambdas

    def get_probability(self, *args):
        """
        Calculates the interpolated probability.
        Always falls back to unigram to ensure non-zero probabilities 
        for words in vocab.
        """
        n = len(args)
        
        # Extract words based on what was provided
        # We always care about the last word (w3) for unigram backoff
        w3 = args[-1]
        w2 = args[-2] if n >= 2 else None
        w1 = args[-3] if n >= 3 else None

        # Trigram component
        p_tri = 0
        if w1 and w2:
            log_tri = self.model.trigram_prob(w1, w2, w3)
            p_tri = math.exp(log_tri) if log_tri != float('-inf') else 0

        # Bigram component
        p_bi = 0
        if w2:
            log_bi = self.model.bigram_prob(w2, w3)
            p_bi = math.exp(log_bi) if log_bi != float('-inf') else 0

        # Unigram component
        log_uni = self.model.unigram_prob(w3)
        p_uni = math.exp(log_uni) if log_uni != float('-inf') else 0

        # Linear Interpolation Formula
        return self.l1 * p_tri + self.l2 * p_bi + self.l3 * p_uni

    def get_log_probability(self, *args):
        prob = self.get_probability(*args)
        return math.log(prob) if prob > 0 else float('-inf')