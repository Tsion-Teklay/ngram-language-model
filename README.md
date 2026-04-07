# N-Gram Domain Analysis: Legal vs. Chat

A Trigram language model study comparing the mathematical and stylistic differences between formal legal/financial text and informal social media chat.

## 🚀 Quick Start
1. **Install Dependencies:** `pip install nltk`
2. **Run Experiment:** `python run_experiment.py`
3. **Run via Entry Point:** `python main.py`

## 📊 Project Modules
- `src/preprocessing.py`: OOV handling (<UNK>) and Tokenization.
- `src/ngram.py`: Trigram MLE probability logic.
- `src/smoothing.py`: Linear Interpolation ($\lambda_1=0.6, \lambda_2=0.3, \lambda_3=0.1$).
- `src/generator.py`: Top-K Stochastic Sampling for text generation.

## 📈 Key Findings
| Test Set       | Formal (Reuters) | Chat (NPS) |
|----------------|------------------|------------|
| **Formal News**| ~200.00          | inf        |
| **Social Chat**| inf              | ~500.00    |

*Note: Formal text typically shows lower perplexity due to its rigid, formulaic structure compared to the high-entropy nature of social media.*

## 📝 Sample Output
- **Formal:** *"the court held that the defendant shall pay..."*
- **Chat:** *"lol hey u there? brb [word]"*