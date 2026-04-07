import math
import random

def generate_sentence(model, vocab, max_len=15):
    """
    Random Sampling Generator.
    Captures the 'stylistic DNA' of the training corpus.
    """
    sentence = ["<s>", "<s>"]
    vocab_list = list(vocab)
    
    for _ in range(max_len):
        w1, w2 = sentence[-2], sentence[-1]
        
        # Convert log-probabilities to raw probabilities for sampling
        probs = []
        for word in vocab_list:
            log_p = model.get_log_probability(w1, w2, word)
            probs.append(math.exp(log_p))
        
        # Sample the next word based on weights
        next_word = random.choices(vocab_list, weights=probs)[0]
        
        # Prevent the model from ending too early (optional but recommended)
        if next_word == "</s>" and len(sentence) < 5:
            continue
            
        sentence.append(next_word)
        
        if next_word == "</s>":
            break
            
    return " ".join(sentence[2:])