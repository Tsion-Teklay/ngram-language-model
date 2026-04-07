from src.ngram import NGramModel
from src.smoothing import InterpolatedModel
from src.evaluation import calculate_perplexity

def setup_models():
    # Using double start tokens to support the Trigram window
    data = [
        ["<s>", "<s>", "i", "love", "pizza", "</s>"],
        ["<s>", "<s>", "i", "love", "food", "</s>"]
    ]

    base_model = NGramModel()
    base_model.train(data)

    # The InterpolatedModel will use (0.6, 0.3, 0.1) by default
    smooth_model = InterpolatedModel(base_model)

    return base_model, smooth_model, data

def test_perplexity_smoothed():
    _, smooth_model, data = setup_models()
    pp = calculate_perplexity(smooth_model, data)

    # Smoothed models should never result in infinite perplexity 
    # as long as words are in the vocabulary.
    assert pp > 0
    assert pp != float("inf")

def test_perplexity_unsmoothed():
    base_model, _, data = setup_models()
    pp = calculate_perplexity(base_model, data)

    # Unsmoothed models often return inf if a trigram is missing,
    # but on the training data itself, it should be a real number.
    assert pp >= 0