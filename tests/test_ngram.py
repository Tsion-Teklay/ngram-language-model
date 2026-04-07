import math
from src.ngram import NGramModel


def setup_model():
    model = NGramModel()
    data = [
        ["i", "love", "pizza"],
        ["i", "love", "food"]
    ]
    model.train(data)
    return model


# 🔹 Unigram tests
def test_unigram_probability():
    model = setup_model()
    
    logp = model.unigram_prob("love")
    assert logp != float("-inf")
    assert logp <= 0  # log probability should be <= 0


# 🔹 Bigram tests
def test_bigram_probability_seen():
    model = setup_model()
    
    logp = model.bigram_prob("love", "pizza")
    assert logp != float("-inf")


def test_bigram_probability_unseen():
    model = setup_model()
    
    logp = model.bigram_prob("pizza", "love")
    assert logp == float("-inf")


# 🔹 Trigram tests
def test_trigram_probability_seen():
    model = setup_model()
    
    logp = model.trigram_prob("i", "love", "pizza")
    assert logp != float("-inf")


def test_trigram_probability_unseen():
    model = setup_model()
    
    logp = model.trigram_prob("love", "pizza", "i")
    assert logp == float("-inf")


# 🔹 General interface test
def test_get_log_probability_unigram():
    model = setup_model()
    
    logp = model.get_log_probability(("pizza",))
    assert logp != float("-inf")


def test_get_log_probability_bigram():
    model = setup_model()
    
    logp = model.get_log_probability(("love", "pizza"))
    assert logp != float("-inf")


def test_get_log_probability_trigram():
    model = setup_model()
    
    logp = model.get_log_probability(("i", "love", "pizza"))
    assert logp != float("-inf")


# 🔹 Edge case: unknown n-gram size
def test_invalid_ngram_length():
    model = setup_model()
    
    try:
        model.get_log_probability(("i", "love", "pizza", "today"))
    except ValueError:
        assert True
    else:
        assert False


# 🔹 Sanity check: probabilities behave correctly
def test_probability_order():
    model = setup_model()
    
    # P(pizza | love) should be higher than random unseen
    seen = model.bigram_prob("love", "pizza")
    unseen = model.bigram_prob("pizza", "love")
    
    assert seen > unseen