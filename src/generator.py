import math
import random

def generate_sentence(model, vocab, max_len=20):
    sentence = ["<s>", "<s>"]
    vocab_list = list(vocab)
    
    for _ in range(max_len):
        w1, w2 = sentence[-2], sentence[-1]
        
        # 1. Get all probabilities
        word_probs = []
        for word in vocab_list:
            lp = model.get_log_probability(w1, w2, word)
            word_probs.append((word, math.exp(lp)))
        
        # 2. Sort and keep only the top 50 words (Top-K Sampling)
        # This prevents the model from picking a word with 0.0001% prob
        word_probs.sort(key=lambda x: x[1], reverse=True)
        top_k = word_probs[:50] 
        
        top_words = [x[0] for x in top_k]
        top_weights = [x[1] for x in top_k]

        # 3. Sample from the best candidates
        next_word = random.choices(top_words, weights=top_weights)[0]
        
        # Don't let it end too early
        if next_word == "</s>" and len(sentence) < 8:
            continue
            
        sentence.append(next_word)
        if next_word == "</s>":
            break
            
    return " ".join(sentence[2:])