# TinyGPT

How I learned what's inside a language model: from a single neuron worked out by hand up to
a small GPT that writes in the style of Shakespeare. Python, PyTorch and Jupyter.

## How it was made

**1. Coding along with Andrej Karpathy (September 2026).** After watching his
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) videos, I coded along:

- `micrograd_to_pytorch.ipynb`: the ideas from micrograd, applied in PyTorch to a small
  made-up dataset of study hours and exam passes (`student_pass_dataset.csv`).
- `build_make_more.ipynb`: makemore, a character-level model that makes up new names
  (`names.txt`).
- `train_nb.ipynb`: the "Let's build GPT" lecture, trained on tiny Shakespeare (`input.txt`).

**2. Guided exercises (October 2026).** To check that I really understood it, I worked through
exercises where the steps, hints, check cells and experiment questions were set for me by an
AI tutor. I wrote the code for each step and answered the questions in the "Your notes" cells,
for example what changes when the learning rate goes up, or the causal mask comes out:

- `lesson1_single_neuron.ipynb`: a single neuron and a small network, with backpropagation
  by hand, gradients checked, then the same network rebuilt in PyTorch.
- `lesson5_tiny_transformer.ipynb`: a 110,145-parameter character-level GPT, from
  self-attention worked out by hand to training it and generating text.
- `pytorch_glossary.md`: my notes on the PyTorch pieces I used.

## What I found

From the experiments in my notes. The GPT runs are 3,000 training steps on tiny Shakespeare.

| GPT run | Train loss | Val loss | What it showed |
|---|---|---|---|
| Baseline | 1.77 | 1.89 | Text that looks like Shakespeare |
| Causal mask removed | 0.07 | 0.07 | Great loss, bad text: the model sees the next characters, so it copies instead of learning |
| No position embeddings | 2.02 | 2.12 | Worse: it knows which characters came before, but not in which order |
| Bigger (4 layers, 128-wide embeddings) | 1.54 | 1.70 | Better, but about 3 times slower, and the train/val gap grew from 0.12 to 0.16 as it began to memorise |

From the smaller networks:

- **A learning rate of 0.1 killed the neuron.** By epoch 5 the prediction was stuck at 0 and the loss
  at 1: ReLU turned the negative input into 0, so no gradient came back and it couldn't recover.
- **Without ReLU, the XOR network can't learn XOR.** It predicted 0.5 for every input (loss 0.25):
  two linear layers collapse into one, so its 33 parameters act like just 3.
- **Without `zero_grad()`, gradients pile up.** PyTorch adds new gradients to the old ones, so
  training stalled at a loss of 0.25.

## Running it

Open the notebooks in Jupyter with Python 3 and PyTorch installed. They use Apple's MPS
GPU when it's there and fall back to the CPU.

## Credits

The lectures, and the code they build, are by Andrej Karpathy (MIT licence).
`names.txt` comes from his makemore repository, and `input.txt` is the tiny Shakespeare
dataset from his char-rnn project.
