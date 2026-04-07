import math

def calculate_perplexity(model, tokenized_texts):
    """
    Calculates the perplexity of a model over a set of tokenized sequences.
    Perplexity is the exponentiated negative average log-likelihood.
    """
    total_log_prob = 0
    total_words = 0

    for tokens in tokenized_texts:
        # We start at index 2 because we are using a Trigram context (w1, w2, w3)
        for i in range(2, len(tokens)):
            w1, w2, w3 = tokens[i-2], tokens[i-1], tokens[i]

            # Our standardized interface handles this call for both models
            log_prob = model.get_log_probability(w1, w2, w3)

            # If an unsmoothed model hits a zero-probability event
            if log_prob == float('-inf'):
                return float('inf')

            total_log_prob += log_prob
            total_words += 1

    if total_words == 0:
        return float('inf')

    # Perplexity = exp( -(1/N) * sum(log P(w_i)) )
    avg_log_prob = total_log_prob / total_words
    return math.exp(-avg_log_prob)