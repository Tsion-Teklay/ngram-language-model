import math

class InterpolatedModel:
    def __init__(self, ngram_model, lambdas=(0.6, 0.3, 0.1)):
        self.model = ngram_model
        self.l1, self.l2, self.l3 = lambdas

    def get_probability(self, w1, w2, w3):
        # Trigram
        log_tri = self.model.trigram_prob(w1, w2, w3)
        p_tri = math.exp(log_tri) if log_tri != float('-inf') else 0

        # Bigram
        log_bi = self.model.bigram_prob(w2, w3)
        p_bi = math.exp(log_bi) if log_bi != float('-inf') else 0

        # Unigram
        log_uni = self.model.unigram_prob(w3)
        p_uni = math.exp(log_uni) if log_uni != float('-inf') else 0

        return self.l1 * p_tri + self.l2 * p_bi + self.l3 * p_uni

    def get_log_probability(self, w1, w2, w3):
        prob = self.get_probability(w1, w2, w3)
        return math.log(prob) if prob > 0 else float('-inf')