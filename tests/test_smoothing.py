from src.ngram import NGramModel
from src.smoothing import InterpolatedModel

def setup_model():
    model = NGramModel()
    # Note: Using the markers we defined in preprocessing
    data = [
        ["<s>", "<s>", "i", "love", "pizza", "</s>"],
        ["<s>", "<s>", "i", "love", "food", "</s>"]
    ]
    model.train(data)
    return model

def test_interpolation_seen():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)
    logp = interp.get_log_probability("i", "love", "pizza")
    assert logp != float("-inf")

def test_interpolation_unseen_trigram():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)
    # This trigram was never seen, but "food" unigram exists
    logp = interp.get_log_probability("pizza", "pizza", "food")
    assert logp != float("-inf")

def test_interpolation_prob_positive():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)
    prob = interp.get_probability("i", "love", "pizza")
    assert 0 < prob <= 1

def test_interpolation_flexibility():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)
    # Test that it doesn't crash with only 2 args
    logp = interp.get_log_probability("love", "pizza")
    assert logp != float("-inf")