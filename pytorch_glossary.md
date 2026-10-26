# PyTorch glossary

PyTorch names for things already built by hand in Lessons 1–5.

## Tensors and gradients

| PyTorch term | What it really is | Where it was built by hand |
|---|---|---|
| **tensor** | A NumPy array that can track gradients | Every `np.array` in Lessons 1–3 |
| `requires_grad=True` | "Record what happens to this so you can compute its gradient" | Lesson 4, Step 1 |
| `loss.backward()` | Runs the whole backward pass (chain rule) | The 7-line backprop in Lesson 3 |
| `.grad` | Where a tensor's gradient is stored | `dW1`, `db1`, … |
| `.item()` | Turns a one-number tensor into a plain Python number | `loss.item()` |
| `.numel()` | How many numbers are in a tensor | Counting the 33 parameters |
| `torch.no_grad()` | "Don't record this" (used for weight updates and generation) | Lesson 4 update step |

## Building models

| PyTorch term | What it really is | Where it was built by hand |
|---|---|---|
| `nn.Module` | A container for weights plus a `forward` function | `Head`, `Block`, `TinyGPT` |
| `__init__` | **Create** the weights (runs once) | `W1 = rng.normal(...)` |
| `forward(x)` | **Use** the weights on an input (runs on every call) | The forward pass |
| `layer(x)` | Runs `forward`. Always call a module with `( )`, never `[ ]` | `emb(xb)`, `self.query(x)` |
| `nn.Linear(in, out)` | `x @ W + b`. Stores `W` as `[out, in]` (transposed) | `X @ W1 + b1` |
| `nn.Embedding(n, d)` | A lookup table: row `i` is the vector for token `i` | Lesson 5, Step 4 |
| `nn.Sequential(a, b, c)` | Run `a`, then `b`, then `c` | The layer chain in Lesson 3 |
| `nn.ModuleList([...])` | A list of modules that PyTorch knows to train | The heads in `MultiHeadAttention` |
| `nn.ReLU()` | `max(0, x)` as a module | `np.maximum(0, Z1)` |
| `nn.LayerNorm(d)` | Rescales each token's numbers to a healthy range | — |
| `register_buffer` | Stores a tensor in a module that is **not** trained | The causal mask `tril` |
| `model.parameters()` | Every trainable tensor in the model | `W1, b1, W2, b2` |

## Training

| PyTorch term | What it really is | Where it was built by hand |
|---|---|---|
| `nn.MSELoss()` | `((pred - target)**2).mean()` | Lessons 1–4 |
| `F.cross_entropy` | Softmax, then `-log(probability of the correct answer)` | Lesson 5, Step 3 |
| `torch.optim.SGD` | `W -= lr * W.grad` for every parameter | Lessons 2–4 |
| `torch.optim.AdamW` | Like SGD, but adapts each weight's step size | — |
| `optimizer.zero_grad()` | Reset every `.grad` to 0 | `.grad.zero_()` |
| `optimizer.step()` | Apply the update to every parameter | The update lines |

The training loop for almost every PyTorch model:

```python
loss = loss_fn(model(x), y)   # forward + loss
optimizer.zero_grad()         # 1. clear old gradients
loss.backward()               # 2. backprop
optimizer.step()              # 3. update the weights
```

## Shapes and dimensions

| PyTorch term | What it does | Example |
|---|---|---|
| `x.shape` | The size of every dimension | `[B, T, C]` = batch, tokens, features |
| `dim=-1` | "Along the last dimension" (negative counts from the end) | `softmax(scores, dim=-1)` |
| `.transpose(-2, -1)` | Swap the last two dimensions | `k.transpose(-2, -1)`: `[B, T, 16]` → `[B, 16, T]` |
| `.T` | Reverse **all** dimensions. Fine for 2D, avoid for 3D+ | `H.T` in Lesson 3 |
| `.view(...)` | Reshape without changing the order of the numbers | `logits.view(B * T, C)` |
| `torch.stack(list)` | Stack tensors into a **new** dimension | Four `[8]` → `[4, 8]` |
| `torch.cat(list, dim)` | Glue tensors **along an existing** dimension | Four `[B, T, 16]` → `[B, T, 64]` |
| `t[0, :3]` | Row 0, first 3 columns. A colon gives a range, a number gives one item | `xb[0, :t + 1]` |

## Operations

| PyTorch term | What it does |
|---|---|
| `@` | Matrix multiplication: `[a, b] @ [b, c]` → `[a, c]` |
| `*` | Element-wise multiplication: same position × same position |
| `torch.tril(m)` | Keep the lower triangle (on and below the diagonal), zero the rest |
| `t.masked_fill(cond, v)` | Wherever `cond` is True, put `v` instead |
| `torch.softmax(t, dim)` | Turn scores into probabilities that add up to 1 along `dim` |
| `torch.multinomial(probs, 1)` | Pick one item at random, using `probs` as the odds |

## Common mistakes seen so far

| Mistake | What happens |
|---|---|
| `optimizer.zero_grad` without `()` | Nothing runs, and there is no error |
| Forgetting `zero_grad()` | Gradients pile up and training goes wrong |
| A stale variable from an earlier cell | Wrong results, often with no error. Restart the kernel and run all |
| `NameError: name 'X' is not defined` | The cell that creates `X` hasn't been run |
| `.grad` is `None` after `backward()` | That tensor wasn't used to compute the loss |
| `[ ]` on a module (`emb[i]`) | "object is not subscriptable". Call it with `( )` |
