import nltk
from src.preprocessing import tokenize, build_vocab, replace_unk, add_sentence_tokens
from src.ngram import NGramModel
from src.smoothing import InterpolatedModel
from src.evaluation import calculate_perplexity
from src.generator import generate_sentence
from nltk.corpus import reuters, nps_chat

def main():
    nltk.download(['reuters', 'nps_chat', 'punkt', 'punkt_tab'], quiet=True)
    
    # --- DOMAIN A: FORMAL/FINANCIAL ---
    # Instead of filtering by category, we take the first 10,000 sentences
    # of the Reuters corpus. Reuters is 100% formal news/finance by default.
    formal_raw = reuters.sents()[:10000]

    # --- DOMAIN B: INFORMAL/CHAT ---
    # nps_chat contains real-time IRC logs
    chat_posts = nps_chat.xml_posts()
    chat_raw = [post.text.split() for post in chat_posts]

    # --- BALANCING ---
    # We balance the two datasets to ensure the comparison is fair.
    limit = min(len(formal_raw), len(chat_raw))
    
    f_data = formal_raw[:limit]
    c_data = chat_raw[:limit]

    print(f"\n[SUCCESS] Datasets balanced at {limit} sentences each.")

    def process(data):
        # We filter for sentences with at least 3 words to get actual grammar
        tokenized = [add_sentence_tokens(tokenize(" ".join(s))) for s in data if len(s) > 2]
        train = tokenized[:int(len(tokenized)*0.9)]
        test = tokenized[int(len(tokenized)*0.9):]
        vocab = build_vocab(train)
        return [replace_unk(s, vocab) for s in train], [replace_unk(s, vocab) for s in test], vocab

    f_tr, f_te, f_v = process(f_data)
    c_tr, c_te, c_v = process(c_data)

    # --- TRAINING ---
    m_formal = InterpolatedModel(NGramModel())
    m_formal.model.train(f_tr)
    
    m_chat = InterpolatedModel(NGramModel())
    m_chat.model.train(c_tr)

    # --- RESULTS ---
    print("\n" + "="*60)
    print(f"{'DOMAIN PERPLEXITY RESULTS':^60}")
    print("="*60)
    print(f"{'Test Set':<20} | {'Formal Model':<15} | {'Chat Model':<15}")
    print("-" * 60)
    # Using .format or f-strings for the table
    f_perp = calculate_perplexity(m_formal, f_te)
    fc_perp = calculate_perplexity(m_chat, f_te)
    cf_perp = calculate_perplexity(m_formal, c_te)
    c_perp = calculate_perplexity(m_chat, c_te)

    print(f"{'Formal (News)':<20} | {f_perp:<15.2f} | {fc_perp:<15}")
    print(f"{'Chat (Social)':<20} | {cf_perp:<15} | {c_perp:<15.2f}")

    print("\n" + "="*60)
    print(f"{'STYLIZED TEXT GENERATION':^60}")
    print("="*60)
    
    def clean(text):
        text = text.replace("<s>", "").replace("</s>", "")
        text = text.replace("<UNK>", "[word]") 
        return " ".join(text.split()).strip()

    print(f"FORMAL (REUTERS NEWS):\n> {clean(generate_sentence(m_formal, f_v))}\n")
    print(f"CHAT (INTERNET RELAY):\n> {clean(generate_sentence(m_chat, c_v))}")

if __name__ == "__main__":
    main()