"""
Checks stage 7's hand-made tape (transparent_transformer/backprop_by_hand.py) against TensorFlow's GradientTape,
on the same networks with the same weights. TensorFlow is NOT needed anywhere else in this repository.
    pip install tensorflow-cpu      (or tensorflow)
    python tools/check_with_tensorflow.py      -> artifacts/tensorflow_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transparent_transformer import backprop_by_hand as bh  # noqa: E402

tf.keras.utils.set_random_seed(0)
out = {"tensorflow": tf.__version__}

# 1. the classic example: tf.Variable weights, tf.constant input, gradients from tape.gradient
x = tf.constant(bh.X)
W1, W2 = tf.Variable(bh.W1), tf.Variable(bh.W2)
with tf.GradientTape() as tape:
    y = tf.sigmoid(tf.sigmoid(x @ W1) @ W2)
    loss = 0.5 * tf.reduce_sum((bh.TARGET - y) ** 2)
g1, g2 = tape.gradient(loss, [W1, W2])
ours = bh.classic_by_tape()
out["classic"] = {"max_difference": float(max(np.abs(g1.numpy() - ours["grad_W1"]).max(), np.abs(g2.numpy() - ours["grad_W2"]).max())),
                  "tensorflow_new_w13": float(bh.W2[0, 0] - bh.LR * g2.numpy()[0, 0])}

# 2. the Iris network of the TensorFlow article, with OUR starting weights, in 64-bit floats
Xtr, ytr, Xte, yte = bh.load_iris()
tf.keras.backend.set_floatx("float64")
model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dense(3, activation="softmax")])
w = bh.iris_init(0)
model.set_weights([w["W1"], w["b1"], w["W2"], w["b2"]])
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
with tf.GradientTape() as tape:
    loss = loss_fn(ytr, model(Xtr))
tf_grads = [g.numpy() for g in tape.gradient(loss, model.trainable_variables)]
t = bh.Tape()
params, _, our_loss = bh.iris_forward(t, w, Xtr, ytr)
our_grads = t.gradient(our_loss, list(params.values()))
out["iris_first_step"] = {"loss_tensorflow": float(loss), "loss_tape": float(our_loss.value),
                          "max_gradient_difference": float(max(np.abs(a - b).max() for a, b in zip(tf_grads, our_grads)))}

# ... and 1,000 steps of plain gradient descent, as in the article (SGD, learning rate 0.01, the whole training set)
opt = tf.keras.optimizers.SGD(learning_rate=0.01)
for _ in range(1000):
    with tf.GradientTape() as tape:
        loss = loss_fn(ytr, model(Xtr))
    opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
ours = bh.iris_train()
acc = lambda X, y: float(np.mean(model(X).numpy().argmax(1) == y))          # noqa: E731
out["iris_after_1000_steps"] = {"loss_tensorflow": float(loss), "loss_tape": ours["curve"][-1][1],
                                "test_accuracy_tensorflow": acc(Xte, yte), "test_accuracy_tape": ours["test_accuracy"]}
(ROOT / "artifacts" / "tensorflow_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
