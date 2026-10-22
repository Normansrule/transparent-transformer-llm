"""
Stage 7, by hand and by tape: backpropagation on networks small enough to check every number.

1. THE CLASSIC EXAMPLE. Two inputs, two hidden units, one output, sigmoid everywhere, no biases, learning rate 1:
   the worked example in GeeksforGeeks' "Backpropagation in Neural Network". Every number of the forward pass, the
   error, the deltas and the new weights is computed here and printed next to the article's.

2. A TAPE, LIKE TENSORFLOW'S GradientTape. Frameworks record every operation of the forward pass on a "tape", then
   play the tape backwards, applying the chain rule at each step ("reverse-mode automatic differentiation").
   `Tape` below does exactly that in about 60 lines, for the handful of operations these examples need. It gives the
   same gradients as the hand-written formulas, and as TensorFlow (tools/check_with_tensorflow.py).

3. THE IRIS NETWORK of GeeksforGeeks' "Back Propagation with TensorFlow": 4 inputs, 32 ReLU units, 3 softmax
   outputs, plain gradient descent (learning rate 0.01, 1,000 steps on the whole training set), trained with the tape.

Run:  python -m transparent_transformer.backprop_by_hand
"""
from __future__ import annotations

import json

import numpy as np

from . import paths


# ------------------------------------------------------------------------------------------------ tensors
class Tensor:
    """A tensor is an n-dimensional array of numbers (here, a NumPy array) with a name.
    rank = number of dimensions (0 scalar, 1 vector, 2 matrix, 3+ higher); shape = size along each one; dtype = the
    kind of number. `trainable` marks a weight the optimizer may change (TensorFlow: tf.Variable, not tf.constant)."""

    def __init__(self, value, name: str = "", trainable: bool = False):
        self.value = np.asarray(value, dtype=np.float64)
        self.name, self.trainable = name, trainable

    rank = property(lambda self: self.value.ndim)
    shape = property(lambda self: self.value.shape)
    dtype = property(lambda self: self.value.dtype)

    def __repr__(self):
        return f"Tensor({self.name or '?'}, rank {self.rank}, shape {self.shape}, {self.dtype})"


# ------------------------------------------------------------------------------------------------ the tape
class Tape:
    """Records each operation of the forward pass with a rule for sending gradients back to its inputs.
    gradient() walks the record backwards from the loss: each step multiplies the incoming gradient by the step's
    local derivative (the chain rule) and ADDS it to whatever its inputs already received (a value used twice gets
    both shares). This is what tf.GradientTape and PyTorch's autograd do, minus speed and coverage."""

    def __init__(self):
        self.steps = []                                   # (output, inputs, backward rule)

    def constant(self, value, name=""):                   # tf.constant
        return Tensor(value, name)

    def variable(self, value, name=""):                   # tf.Variable: a weight
        return Tensor(value, name, trainable=True)

    def _record(self, value, inputs, back, name):
        out = Tensor(value, name)
        self.steps.append((out, inputs, back))
        return out

    # each rule receives dL/d(output) and returns dL/d(input) for every input
    def matmul(self, a, b, name="matmul"):                # y = a b
        return self._record(a.value @ b.value, (a, b), lambda g: (g @ b.value.T, a.value.T @ g), name)

    def add(self, a, b, name="add"):                      # y = a + b (b may be a bias added to every row)
        def back(g):
            gb = g.sum(axis=tuple(range(g.ndim - b.rank))) if b.rank < g.ndim else g
            return g, gb
        return self._record(a.value + b.value, (a, b), back, name)

    def sigmoid(self, a, name="sigmoid"):                 # y = 1 / (1 + e^-a),  dy/da = y (1 - y)
        y = 1.0 / (1.0 + np.exp(-a.value))
        return self._record(y, (a,), lambda g: (g * y * (1 - y),), name)

    def relu(self, a, name="relu"):                       # y = max(0, a),  dy/da = 1 where a > 0, else 0
        return self._record(np.maximum(a.value, 0), (a,), lambda g: (g * (a.value > 0),), name)

    def half_squared_error(self, y, target, name="loss"):  # L = 1/2 sum (target - y)^2,  dL/dy = y - target
        t = np.asarray(target, dtype=np.float64)
        return self._record(0.5 * np.sum((t - y.value) ** 2), (y,), lambda g: (g * (y.value - t),), name)

    def softmax_cross_entropy(self, logits, labels, name="loss"):
        """Mean of -log p(correct class), p = softmax(logits). dL/dlogits = (p - one_hot) / N (stage 6)."""
        z = logits.value - logits.value.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        n, labels = len(labels), np.asarray(labels)
        loss = -np.mean(np.log(p[np.arange(n), labels]))
        def back(g):
            d = p.copy(); d[np.arange(n), labels] -= 1
            return (g * d / n,)
        return self._record(loss, (logits,), back, name)

    def gradient(self, loss, sources):                    # tape.gradient(loss, variables)
        grads = {id(loss): np.ones_like(loss.value)}
        for out, inputs, back in reversed(self.steps):    # newest step first: backwards through the forward pass
            if id(out) not in grads:
                continue
            for inp, g in zip(inputs, back(grads[id(out)])):
                grads[id(inp)] = grads.get(id(inp), 0) + g
        return [grads.get(id(s), np.zeros_like(s.value)) for s in sources]


# ------------------------------------------------------------------------------- 1. the classic example
# GeeksforGeeks, "Backpropagation in Neural Network": weights w(i,j) from input i to hidden j; w(1,3), w(2,3) to the output
X = np.array([[0.35, 0.7]])
W1 = np.array([[0.2, 0.3],                                # row = input (x1, x2), column = hidden unit (h1, h2)
               [0.2, 0.3]])
W2 = np.array([[0.3],                                     # row = hidden unit, column = output
               [0.9]])
TARGET, LR = 0.5, 1.0
ARTICLE = {"y3": 0.5522, "y4": 0.5781, "y5": 0.665, "error": -0.165, "delta5": -0.0367, "delta3": -0.00273,
           "delta4": -0.0080, "w13": 0.2797, "w23": 0.8788, "w11": 0.19904, "w21": 0.19809, "w12": 0.29720,
           "w22": 0.29440, "y5_after": 0.6595, "error_after": -0.1595}


def classic_by_formula(W1=W1, W2=W2) -> dict:
    """The article's own formulas, one line each: deltas carry (target - output) backwards."""
    sig = lambda a: 1 / (1 + np.exp(-a))                                              # noqa: E731
    x1, x2 = X[0]
    y3, y4 = sig(W1[0, 0] * x1 + W1[1, 0] * x2), sig(W1[0, 1] * x1 + W1[1, 1] * x2)    # hidden outputs
    y5 = sig(W2[0, 0] * y3 + W2[1, 0] * y4)                                           # network output
    d5 = y5 * (1 - y5) * (TARGET - y5)                                                # output delta
    d3, d4 = y3 * (1 - y3) * W2[0, 0] * d5, y4 * (1 - y4) * W2[1, 0] * d5             # hidden deltas (old weights)
    new = {"w13": W2[0, 0] + LR * d5 * y3, "w23": W2[1, 0] + LR * d5 * y4,            # change = rate x delta x input
           "w11": W1[0, 0] + LR * d3 * x1, "w21": W1[1, 0] + LR * d3 * x2,
           "w12": W1[0, 1] + LR * d4 * x1, "w22": W1[1, 1] + LR * d4 * x2}
    return {"y3": y3, "y4": y4, "y5": y5, "error": TARGET - y5, "delta5": d5, "delta3": d3, "delta4": d4, **new}


def classic_by_tape() -> dict:
    """The same step with the tape: no deltas written by hand. Loss = 1/2 (target - y)^2, whose gradient is
    exactly minus the article's delta times the input, so  w - rate x gradient  equals the article's  w + change."""
    tape = Tape()
    x, w1, w2 = tape.constant(X, "x"), tape.variable(W1, "W1"), tape.variable(W2, "W2")
    h = tape.sigmoid(tape.matmul(x, w1), "hidden")
    y = tape.sigmoid(tape.matmul(h, w2), "output")
    loss = tape.half_squared_error(y, [[TARGET]])
    g1, g2 = tape.gradient(loss, [w1, w2])
    n1, n2 = W1 - LR * g1, W2 - LR * g2
    after = classic_by_formula(n1, n2)
    return {"y5": float(y.value[0, 0]), "loss": float(loss.value), "grad_W1": g1.tolist(), "grad_W2": g2.tolist(),
            "w11": n1[0, 0], "w21": n1[1, 0], "w12": n1[0, 1], "w22": n1[1, 1], "w13": n2[0, 0], "w23": n2[1, 0],
            "y5_after": after["y5"], "error_after": after["error"]}


# ------------------------------------------------------------------------------------ 3. the Iris network
def load_iris():
    """Fisher's Iris flowers (150, 4 measurements, 3 kinds), with the 80/20 split of the TensorFlow article
    (scikit-learn's train_test_split, test_size=0.2, random_state=42), stored in data/iris.csv."""
    rows = [l.split(",") for l in (paths.DATA / "iris.csv").read_text().splitlines()[1:]]
    X = np.array([[float(v) for v in r[:4]] for r in rows]); y = np.array([int(r[4]) for r in rows])
    test = np.array([r[5] == "test" for r in rows])
    return X[~test], y[~test], X[test], y[test]


def iris_init(seed: int = 0):
    """Keras' defaults: Glorot-uniform weights (limit sqrt(6 / (inputs + outputs))), zero biases."""
    rng = np.random.default_rng(seed)
    glorot = lambda i, o: rng.uniform(-np.sqrt(6 / (i + o)), np.sqrt(6 / (i + o)), (i, o))   # noqa: E731
    return {"W1": glorot(4, 32), "b1": np.zeros(32), "W2": glorot(32, 3), "b2": np.zeros(3)}


def iris_forward(tape, w, X, y):
    params = {k: tape.variable(v, k) for k, v in w.items()}
    h = tape.relu(tape.add(tape.matmul(tape.constant(X, "x"), params["W1"]), params["b1"]))
    logits = tape.add(tape.matmul(h, params["W2"]), params["b2"], "logits")
    return params, logits, tape.softmax_cross_entropy(logits, y)


def iris_train(epochs: int = 1000, lr: float = 0.01, seed: int = 0) -> dict:
    Xtr, ytr, Xte, yte = load_iris()
    w, curve = iris_init(seed), []
    for epoch in range(epochs):
        tape = Tape()                                     # a fresh tape every step, as with tf.GradientTape
        params, _, loss = iris_forward(tape, w, Xtr, ytr)
        grads = tape.gradient(loss, list(params.values()))
        for (k, p), g in zip(params.items(), grads):      # optimizer.apply_gradients: plain gradient descent
            w[k] = p.value - lr * g
        if epoch % 100 == 0 or epoch == epochs - 1:
            curve.append((epoch, float(loss.value)))
    acc = lambda X, y: float(np.mean(iris_forward(Tape(), w, X, y)[1].value.argmax(1) == y))    # noqa: E731
    return {"curve": curve, "train_accuracy": acc(Xtr, ytr), "test_accuracy": acc(Xte, yte), "train": len(ytr), "test": len(yte)}


# ---------------------------------------------------------------- 4. the tensors inside this repository's model
def transformer_tensors(prompt: str = "What is Los Angeles like in summer?") -> list[dict]:
    """Every kind of tensor that flows through the lesson model for one prompt, with its rank, shape and dtype:
    data (constants), weights (variables, trainable), activations, the loss, and a gradient."""
    from .loss import cross_entropy
    from .tokenizer import BPETokenizer
    from .transformer import GPT
    tok, model = BPETokenizer.load(paths.TOKENIZER), GPT.load(paths.BASE_MODEL)
    ids = np.array([tok.encode(prompt)])
    logits = model.forward(ids[:, :-1], capture=True)
    loss, dl = cross_entropy(logits, ids[:, 1:])
    model.backward(dl)
    c, p, g = model.captured, model.parameters(), model.gradients()
    rows = [("token ids (the prompt)", ids, "data"), ("token table", p["embed.tok"], "weight"),
            ("one layer norm's gains", p["block0.ln1.g"], "weight"), ("residual stream after block 1", c["stream"][1], "activation"),
            ("attention weights, block 1", c["attention"][0], "activation"), ("next-token scores (logits)", logits, "activation"),
            ("loss", np.array(loss), "result"), ("gradient of the token table", g["embed.tok"], "gradient")]
    return [{"tensor": n, "kind": k, "rank": int(np.ndim(a)), "shape": list(np.shape(a)), "dtype": str(np.asarray(a).dtype)} for n, a, k in rows]


def main() -> None:
    f, t = classic_by_formula(), classic_by_tape()
    rows = [("hidden output y3", "y3"), ("hidden output y4", "y4"), ("network output y5", "y5"), ("error = target - y5", "error"),
            ("output delta", "delta5"), ("hidden delta, h1", "delta3"), ("hidden delta, h2", "delta4"),
            ("new w(1,3)", "w13"), ("new w(2,3)", "w23"), ("new w(1,1)", "w11"), ("new w(2,1)", "w21"),
            ("new w(1,2)", "w12"), ("new w(2,2)", "w22"), ("output after the update", "y5_after"), ("error after", "error_after")]
    print("1. THE CLASSIC EXAMPLE (2 inputs, 2 hidden, 1 output, sigmoid, learning rate 1)")
    print(f"   {'':<28}{'article':>10}{'formulas':>11}{'tape':>11}")
    for label, k in rows:
        fv = f.get(k, t.get(k)); tv = t.get(k)
        print(f"   {label:<28}{ARTICLE[k]:>10}{fv:>11.5f}" + (f"{tv:>11.5f}" if tv is not None else ""))
    print("   The tape never saw a delta formula; it recorded the forward pass and played it backwards.")
    r = iris_train()
    print(f"\n2. THE IRIS NETWORK (4 -> 32 ReLU -> 3 softmax), gradient descent with the tape, learning rate 0.01")
    for epoch, loss in r["curve"]:
        print(f"   step {epoch:>4}  loss {loss:.4f}")
    print(f"   right answers: {r['train_accuracy']:.0%} of {r['train']} training flowers, {r['test_accuracy']:.0%} of {r['test']} test flowers")
    tens = transformer_tensors()
    print("\n3. THE TENSORS INSIDE THE LESSON MODEL, for one prompt")
    for row in tens:
        print(f"   {row['tensor']:<34} rank {row['rank']}  shape {str(tuple(row['shape'])):<16} {row['dtype']:<8} {row['kind']}")
    out = {"classic": {"article": ARTICLE, "formulas": {k: float(v) for k, v in f.items()}, "tape": {k: v for k, v in t.items()}},
           "iris": r, "tensors": tens}
    (paths.ARTIFACTS / "backprop_by_hand.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
