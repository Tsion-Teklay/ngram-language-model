from src.ngram import NGramModel

def test_unigram():
    model = NGramModel()
    data = [["i", "love", "pizza"]]
    model.train(data)

    assert model.unigram_prob("i") != float('-inf')
    assert model.unigram_prob("pasta") == float('-inf')

def test_bigram():
    model = NGramModel()
    data = [["i", "love", "pizza"]]
    model.train(data)

    assert model.bigram_prob("i", "love") != float('-inf')
    assert model.bigram_prob("love", "i") == float('-inf')

def test_trigram():
    model = NGramModel()
    data = [["i", "love", "pizza"]]
    model.train(data)

    assert model.trigram_prob("i", "love", "pizza") != float('-inf')
    assert model.trigram_prob("love", "i", "pizza") == float('-inf')