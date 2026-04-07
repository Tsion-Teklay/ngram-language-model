import nltk
from src.preprocessing import tokenize, build_vocab, replace_unk, add_sentence_tokens
from src.ngram import NGramModel
from src.smoothing import InterpolatedModel
from src.evaluation import calculate_perplexity
from src.generator import generate_sentence
from nltk.corpus import gutenberg, reuters

def main():
    nltk.download(['gutenberg', 'reuters', 'punkt', 'punkt_tab'], quiet=True)
    
    # Load Data
    lit_raw = gutenberg.sents('shakespeare-macbeth.txt')
    news_raw = reuters.sents()[:2000]

    def process(data):
        tokenized = [add_sentence_tokens(tokenize(" ".join(s))) for s in data if len(s) > 2]
        train = tokenized[:int(len(tokenized)*0.9)]
        test = tokenized[int(len(tokenized)*0.9):]
        vocab = build_vocab(train)
        return [replace_unk(s, vocab) for s in train], [replace_unk(s, vocab) for s in test], vocab

    l_tr, l_te, l_v = process(lit_raw)
    n_tr, n_te, n_v = process(news_raw)

    # Training
    m_lit = InterpolatedModel(NGramModel())
    m_lit.model.train(l_tr)
    
    m_news = InterpolatedModel(NGramModel())
    m_news.model.train(n_tr)

    print("\n" + "="*50)
    print(f"{'DOMAIN PERPLEXITY RESULTS':^50}")
    print("="*50)
    print(f"{'Test Set':<15} | {'Shakespeare':<15} | {'News':<15}")
    print("-" * 50)
    print(f"{'Shakespeare':<15} | {calculate_perplexity(m_lit, l_te):<15.2f} | {calculate_perplexity(m_news, l_te):<15.2f}")
    print(f"{'News':<15} | {calculate_perplexity(m_lit, n_te):<15.2f} | {calculate_perplexity(m_news, n_te):<15.2f}")

    print("\n" + "="*50)
    print(f"{'STYLIZED TEXT GENERATION':^50}")
    print("="*50)
    
    def clean(text):
        text = text.replace("<s>", "").replace("</s>", "")
        text = text.replace("<UNK>", "[something]") # Keeps the grammar intact
        return " ".join(text.split()).strip()

    print(f"SHAKESPEARE:\n> {clean(generate_sentence(m_lit, l_v))}\n")
    print(f"NEWS:\n> {clean(generate_sentence(m_news, n_v))}")

if __name__ == "__main__":
    main()