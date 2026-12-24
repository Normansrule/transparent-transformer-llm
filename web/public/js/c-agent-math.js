/* Track C capstone, part two of three: all the math at once (Angle 3) and section by section (Angle 4).
   "All at once": every equation of the agent on one sheet, each written in symbols and again with the real numbers:
   the XOR network's forward pass, loss, derivation, backward pass and update for the whole batch of four points; the
   language model's forward and backward pass (the tiny model of "Every step of a small language model", the same
   equations as the agent's model at a quarter of the width); the context window; the harness; the agent loop.
   "Section by section": one walker through the same equations, one at a time, each worked out on one number. */
(function () {
  "use strict";
  const $ = s => document.querySelector(s), $$ = s => Array.from(document.querySelectorAll(s));
  const AM = window.AGENTMATH, M = window.MUI, MO = window.MO, AG = window.AG;
  const { f, tf, tn, esc } = M, dotTex = (a, b, o = {}) => M.dotTex(a, b, Object.assign({ per: 2 }, o)), { pm, col, vis, texs } = AG, XOR = AG.TASKS.xor;
  const sup = l => `^{(${l})}`;
  const fnTex = a => ({ linear: "\\mathrm{id}", sigmoid: "\\sigma", tanh: "\\tanh", relu: "\\mathrm{ReLU}", leaky: "\\mathrm{leaky}", gelu: "\\mathrm{GELU}", silu: "\\mathrm{SiLU}" })[a];
  const card = (title, sym, nums, note, extra = "") => `<div class="ag-eq"><h4>${title}</h4>${sym ? M.tex(sym) : ""}${nums ? M.tex(nums) : ""}${note ? `<p class="small">${note}</p>` : ""}${extra}</div>`;

  // ================================================================== all at once: the XOR network
  function allNet() {
    const n = AG.net(), S = AG.S, acts = S.acts, P = n.P0, F = n.F, B = n.B, Xb = XOR.x, Y = XOR.y, nB = Y.length;
    let h = `<p class="ag-sub">The whole batch of four XOR points goes through at once, so each step is one matrix product. Starting weights (seed ${AM.WALK_SEED}), activations ${acts.map(a => AM.NAMES[a]).join(", ")}. Row <i>i</i> of every matrix belongs to point <i>i</i>: (0, 0), (0, 1), (1, 0), (1, 1).</p>`;
    h += `<h3 class="ag-h3">Forward</h3>`;
    for (let l = 1; l <= 4; l++) {
      const Ain = F.A[l - 1], Z = F.Z[l - 1], A = F.A[l], last = l === 4, a = last ? "sigmoid" : acts[l - 1];
      h += card(`${last ? "Output" : `Hidden layer ${l}`}: weighted sums`, String.raw`Z${sup(l)} = A${sup(l - 1)} W${sup(l)} + \mathbf{1}\, \mathbf{b}${sup(l)}${l === 1 ? String.raw`, \quad A^{(0)} = X` : ""}`,
        String.raw`\begin{gathered}Z${sup(l)} = ${pm(Z)} \\ = ${pm(Ain)} ${pm(P[l - 1].W)} + ${pm([P[l - 1].b])}\end{gathered}`, `${Ain.length} × ${Ain[0].length} times ${P[l - 1].W.length} × ${P[l - 1].W[0].length}, plus the bias row added to every point: ${Z.length} × ${Z[0].length}.`);
      h += card(`${last ? "Output" : `Hidden layer ${l}`}: activation`, String.raw`A${sup(l)} = ${fnTex(a)}\big(Z${sup(l)}\big)${last ? String.raw` = \hat{\mathbf{y}}` : ""}`, String.raw`${pm(A)}`, `${AM.NAMES[a]}, number by number: ${M.K ? "" : ""}<span class="ag-inl" data-tex="${esc(AM.TEX[a][0])}"></span>`);
    }
    const terms = AM.lossTerms(F, Y);
    h += card("The loss: binary cross-entropy", String.raw`L = -\frac{1}{${nB}}\sum_{i=1}^{${nB}} \Big[y_i \log \hat{y}_i + (1 - y_i)\log(1 - \hat{y}_i)\Big]`,
      String.raw`L = \tfrac{1}{4}\big(${terms.map(t => tn(t, 4)).join(" + ")}\big) = ${tn(n.L, 5)}`, `Targets y = (${Y.join(", ")}). A sure right answer costs 0; a coin toss costs log 2 = 0.6931 per point.`);
    h += `<h3 class="ag-h3">Derivation: where the backward pass comes from</h3>`;
    h += card("1. The output delta (sigmoid and cross-entropy together)", String.raw`\frac{\partial L_i}{\partial \hat{y}_i} = -\frac{y_i}{\hat{y}_i} + \frac{1 - y_i}{1 - \hat{y}_i}, \qquad \frac{\partial \hat{y}_i}{\partial z_i} = \hat{y}_i (1 - \hat{y}_i)`,
      String.raw`\frac{\partial L_i}{\partial z_i} = \Big(-\frac{y_i}{\hat{y}_i} + \frac{1 - y_i}{1 - \hat{y}_i}\Big)\hat{y}_i(1 - \hat{y}_i) = -y_i(1 - \hat{y}_i) + (1 - y_i)\hat{y}_i = \hat{y}_i - y_i`,
      "The two fractions cancel against the sigmoid's slope. With the mean over n points: D⁽⁴⁾ = (ŷ − y) / n.");
    h += card("2. The slope of a weight matrix", String.raw`Z_{ij} = \sum_k A_{ik} W_{kj} + b_j \;\Rightarrow\; \frac{\partial L}{\partial W_{kj}} = \sum_i \frac{\partial L}{\partial Z_{ij}} \frac{\partial Z_{ij}}{\partial W_{kj}} = \sum_i A_{ik} D_{ij}`,
      String.raw`\frac{\partial L}{\partial W} = A^{\top} D, \qquad \frac{\partial L}{\partial \mathbf{b}} = \mathbf{1}^{\top} D`, "D = ∂L/∂Z, one row per point. Each weight collects, over the points, the value it carried times the delta it fed.");
    h += card("3. Carrying the error back", String.raw`\frac{\partial L}{\partial A_{ik}} = \sum_j D_{ij} W_{kj} \;\Rightarrow\; E = D\, W^{\top}`,
      String.raw`D^{(l)} = E^{(l)} \odot f_l'\big(Z^{(l)}\big), \qquad E^{(l)} = D^{(l+1)} W^{(l+1)\top}`, "The chain rule through the activation, number by number (⊙ multiplies matching entries). The same weight that carried a value forward carries the blame back: that is the transpose.");
    h += `<h3 class="ag-h3">Backward</h3>`;
    for (let l = 4; l >= 1; l--) {
      const D = B.D[l - 1], g = B.g[l - 1], Ain = F.A[l - 1];
      if (l === 4) h += card("Output delta", String.raw`D^{(4)} = \frac{1}{${nB}}\big(\hat{\mathbf{y}} - \mathbf{y}\big)`, String.raw`${col(D.map(r => r[0]))} = \tfrac14\Big(${col(F.p)} - ${col(Y)}\Big)`, "");
      else h += card(`Hidden layer ${l}: delta`, String.raw`E^{(${l})} = D^{(${l + 1})} W^{(${l + 1})\top}, \qquad D^{(${l})} = E^{(${l})} \odot ${fnTex(acts[l - 1])}'\big(Z^{(${l})}\big)`,
        String.raw`\begin{gathered}D^{(${l})} = ${pm(D)} \\ = ${pm(B.E[l - 1])} \odot ${pm(B.S[l - 1])}\end{gathered}`, `${AM.NAMES[acts[l - 1]]}'s slope: <span class="ag-inl" data-tex="${esc(AM.TEX[acts[l - 1]][1])}"></span>`);
      h += card(`Layer ${l}: slopes of the weights and biases`, String.raw`\frac{\partial L}{\partial W^{(${l})}} = A^{(${l - 1})\top} D^{(${l})}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(${l})}} = \mathbf{1}^{\top} D^{(${l})}`,
        String.raw`\begin{gathered}\tfrac{\partial L}{\partial W^{(${l})}} = ${pm(g.W, 4)} \\ = ${pm(AM.T(Ain))} ${pm(D, 4)} \\ \tfrac{\partial L}{\partial \mathbf{b}^{(${l})}} = ${pm([g.b], 4)}\end{gathered}`, "");
    }
    h += `<h3 class="ag-h3">Update</h3>`;
    h += card("One step of gradient descent, every layer", String.raw`W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial L}{\partial W^{(l)}}, \qquad \eta = ${AM.LR}`,
      String.raw`\begin{gathered}` + [1, 2, 3, 4].map(l => String.raw`W^{(${l})}: ${pm(P[l - 1].W)} - ${AM.LR}\, ${pm(B.g[l - 1].W, 4)} \\ = ${pm(n.P1[l - 1].W)}`).join(String.raw` \\[10pt] `) + String.raw`\end{gathered}`,
      `The loss goes from ${f(n.L, 5)} to ${f(n.L1, 5)} after this one step; ${AM.EPOCHS.toLocaleString("en")} steps take it to ${f(n.Lt, 5)}.`);
    const fd = AM.finiteDiff(P, Xb, Y, acts);
    h += `<p class="note">Checked in your browser just now: all ${AM.nParams()} slopes agree with central differences, (L(w + ε) − L(w − ε)) / 2ε with ε = 10⁻⁶, to within ${fd.toExponential(1)}.</p>`;
    const box = $("#ag-all-net"); box.innerHTML = h; renderInline(box); M.texAll(box);
  }
  function renderInline(box) { box.querySelectorAll(".ag-inl").forEach(el => M.K(el.dataset.tex, el, false)); }

  // ================================================================== all at once: the language model
  function allLLM() {
    const s = AG.slm(), C = s.C, G = s.G, cfg = s.cfg, d = cfg.d, H = cfg.heads, hd = d / H, ff = cfg.ff, T = s.inp.length, V = s.m.tok.size;
    const box = $("#ag-all-llm");
    const items = [
      ["Embedding", String.raw`X^{0} = E[\text{ids}] + P_{1:T}`, `${T} × ${d}`, C.x0],
    ];
    C.blocks.forEach((B, l) => {
      const p = `B${l + 1}`;
      items.push(
        [`${p}: layer norm 1`, String.raw`N_1 = \gamma \odot \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta`, `${T} × ${d}`, B.n1],
        [`${p}: queries, keys, values`, String.raw`[Q\,K\,V] = N_1 W_{qkv} + b_{qkv}`, `${T} × ${3 * d}`, B.qkv],
        [`${p}: scores, head 1`, String.raw`S_1 = \frac{Q_1 K_1^{\top}}{\sqrt{${hd}}} + M`, `${T} × ${T}, masked above the diagonal`, B.scores[0]],
        [`${p}: attention, head 1`, String.raw`A_1 = \mathrm{softmax}_{\text{row}}(S_1)`, `${T} × ${T}`, B.att[0]],
        [`${p}: heads mixed and joined`, String.raw`Y = [A_1 V_1 \,\Vert\, A_2 V_2]`, `${T} × ${d}`, B.mix],
        [`${p}: projection + residual`, String.raw`X' = X + Y W_o + b_o`, `${T} × ${d}`, B.x_mid],
        [`${p}: MLP up + GELU`, String.raw`U = \mathrm{GELU}(\mathrm{LN}_2(X') W_{\uparrow} + b_{\uparrow})`, `${T} × ${ff}`, B.up],
        [`${p}: MLP down + residual`, String.raw`X'' = X' + U W_{\downarrow} + b_{\downarrow}`, `${T} × ${d}`, B.x_out]);
    });
    items.push(["Final norm", String.raw`H = \mathrm{LN}_f(X^{2})`, `${T} × ${d}`, C.hf],
      ["Logits (tied)", String.raw`Z = H E^{\top}`, `${T} × ${V}`, C.logits],
      ["Log-probabilities", String.raw`\log p_{t,v} = Z_{t,v} - \log\textstyle\sum_u e^{Z_{t,u}}`, `${T} × ${V}`, C.logp]);
    const back = [
      ["∂L/∂logits", String.raw`G_Z = \tfrac{1}{T}\big(\mathrm{softmax}(Z) - \mathrm{onehot}(\text{targets})\big)`, `${T} × ${V}`, G.dlogits],
      ["∂L/∂H", String.raw`G_H = G_Z E, \qquad \partial E \mathrel{+}= G_Z^{\top} H`, `${T} × ${d}`, G.dhf],
      ["B2: MLP, through GELU", String.raw`G_{\text{pre}} = (G_{X''} W_{\downarrow}^{\top}) \odot \mathrm{GELU}'(\text{pre})`, `${T} × ${ff}`, G.blocks[1].pre],
      ["B2: attention weights", String.raw`G_{A_h} = G_{Y_h} V_h^{\top}`, `${T} × ${T}`, G.blocks[1].att[0]],
      ["B2: through softmax", String.raw`G_{S} = A \odot \big(G_A - \mathrm{rowsum}(G_A \odot A)\big)`, `${T} × ${T}`, G.blocks[1].scores[0]],
      ["B2: queries, keys, values", String.raw`G_Q = \tfrac{G_S K}{\sqrt{${hd}}},\ G_K = \tfrac{G_S^{\top} Q}{\sqrt{${hd}}},\ G_V = A^{\top} G_Y`, `${T} × ${3 * d}`, G.blocks[1].qkv],
      ["B1: residual stream in", String.raw`G_X = G_{X'} + \mathrm{LN}_1^{\text{back}}(G_{N_1})`, `${T} × ${d}`, G.blocks[0].x_in],
      ["Slope of W↑ in block 1", String.raw`\partial W_{\uparrow} = N_2^{\top} G_{\text{pre}}`, `${d} × ${ff}`, G["block0.mlp.up.W"]],
      ["Slope of the embedding table", String.raw`\partial E = G_Z^{\top} H + \textstyle\sum_t \mathbf{e}_{\text{id}_t} G_{X^0, t}`, `${V} × ${d}`, G["embed.tok"]],
    ];
    const sheet = (list, cls) => `<div class="ag-sheet ${cls}">${list.map((it, i) => `<div class="ag-cell-c" data-i="${i}"><h4>${esc(it[0])}</h4>${M.tex(it[1])}<p class="small">${esc(it[2])}</p><div class="ag-hm"></div></div>`).join("")}</div>`;
    box.innerHTML = `<p class="ag-sub">The tiny model reads <q>${esc(s.line.slice(0, -2))}</q> one character at a time (${T} inputs, each predicting the next character) and its mean loss is <b>${f(s.loss, 4)}</b>. Width ${d}, ${H} heads, MLP ${ff}, ${cfg.layers} blocks: the agent's model has the very same equations at width 64, 4 heads, MLP 256.</p>
      <h3 class="ag-h3">Forward: every tensor</h3>${sheet(items, "fwd")}<h3 class="ag-h3">Backward: the slopes, from the loss back to the embedding</h3>${M.tex(String.raw`\begin{gathered}\mathrm{LN}^{\text{back}}: \ \hat{g} = g \odot \gamma, \quad \partial x = \frac{1}{\sigma}\Big(\hat{g} - \overline{\hat{g}} - \hat{x}\,\overline{\hat{g} \odot \hat{x}}\Big) \\ \mathrm{GELU}'(z) = \tfrac12(1 + \tanh u) + \tfrac12 z (1 - \tanh^2 u)\sqrt{2/\pi}(1 + 3 \cdot 0.044715 z^2)\end{gathered}`)}${sheet(back, "bwd")}`;
    const draw = (list, cls) => $$(`#ag-all-llm .ag-sheet.${cls} .ag-cell-c`).forEach(el => { const it = list[+el.dataset.i]; M.matrix(el.querySelector(".ag-hm"), it[3], { title: "", rowNums: false, max: 8, ch: 4, rowMark: false }); });
    draw(items, "fwd"); draw(back, "bwd"); M.texAll(box);
  }

  // ================================================================== all at once: context, harness, agent
  function allAgent() {
    const t = AG.turn(), E = t.E, CTX = E.config.context_length, c1 = t.c1, c2 = t.c2, m = c1.math;
    const lens1 = c1.steps.map((_, k) => Math.min(CTX, c1.tokens.length + k)), lens2 = c2.steps.map((_, k) => Math.min(CTX, c2.tokens.length + k));
    $("#ag-all-ctx").innerHTML = [
      card("The window", String.raw`c_n = (t_{\max(1,\, n-${CTX}+1)}, \dots, t_n), \qquad |c_n| \le ${CTX}`, String.raw`|c| = ${c1.tokens.length} \text{ (first prompt)}, \quad ${c2.tokens.length} \text{ (second prompt)}`, "Only the last 64 tokens are ever seen; older ones fall out of the window."),
      card("The causal mask", String.raw`M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}, \qquad e^{-\infty} = 0`, "", "Position i can read itself and earlier positions only, so writing left to right never peeks at the future."),
      card("Work without and with a key/value cache", String.raw`\text{plain} = \sum_{\text{steps}} |c_n|, \qquad \text{cached} = \sum_{\text{steps}} \big(|c_n| - \text{shared prefix}\big)`,
        String.raw`\begin{aligned} \text{plain} &= (${lens1.join("+")}) \\ &\quad + (${lens2.map((v, k) => (k && k % 10 === 0 ? "\\\\ &\\qquad " : "") + v).join("+")}) \\ &= ${t.T.plain} \\ \text{cached} &= ${t.T.cached}\end{aligned}`, "With the cache, each new token costs one new position; the keys and values of the old ones are kept."),
    ].join("");
    $("#ag-all-harness").innerHTML = [
      card("Template", String.raw`\begin{aligned}\text{prompt}(q, \tau) = {} & \texttt{<|user|>}\,q\,\texttt{<|assistant|>} \\ &\quad \Vert_{(a, r) \in \tau}\; \text{␣}a\,\texttt{<|end|><|user|>result: }r\,\texttt{<|assistant|>}\end{aligned}`, String.raw`|\text{prompt}(q, \varnothing)| = ${c1.tokens.length}, \quad |\text{prompt}(q, \tau_1)| = ${c2.tokens.length} \text{ tokens}`, "τ is the transcript: every call so far with its result."),
      card("Parse", String.raw`\text{parse}(y) = \begin{cases} \text{tool}(n, a) & y \text{ matches the call pattern} \\ \text{malformed} & y \text{ starts with } \texttt{<} \text{ but does not match} \\ \text{final}(y) & \text{otherwise} \end{cases}`,
        String.raw`\text{parse}(\texttt{${texs(c1.reply)}}) = \text{tool}(\text{weather}, \text{“${c1.arg}”})`, "The call pattern is the regular expression <code>^&lt;tool&gt;([a-z]+) ([^&lt;&gt;]{1,40})&lt;/tool&gt;$</code>: a lower-case tool name, a space, and an argument of 1 to 40 characters."),
      card("Tool", String.raw`h = \sum_{k=1}^{|s|} k \cdot \text{code}(s_k), \quad t = 35 + (h \bmod 70), \quad \text{sky} = \text{SKIES}[h \bmod 8]`,
        String.raw`\begin{aligned} h &= ${m.terms.map((x, j) => `${j && j % 6 === 0 ? "\\\\ &\\quad " : ""}${x.k}\\cdot${x.cp}`).join(" + ")} \\ &= ${m.h} \\ t &= ${m.t},\ \text{${m.sky}}\end{aligned}`, ""),
    ].join("");
    $("#ag-all-loop").innerHTML = [
      card("The policy: the language model", String.raw`\pi_\theta(v \mid c) = \mathrm{softmax}\big(\mathrm{LN}_f(\mathrm{Block}_2(\mathrm{Block}_1(E[c] + P)))_{|c|}\, E^{\top}\big)_v`, "", "θ is all 153,344 weights. Everything above, in one line."),
      card("Writing one reply", String.raw`y_{k+1} = \arg\max_v \pi_\theta(v \mid c \Vert y_{1:k}) \quad \text{until } y_{k+1} = \texttt{<|end|>}`, String.raw`\begin{gathered}y^{(1)} = \texttt{${texs(c1.reply)}} \ (${c1.steps.length} \text{ tokens}) \\ y^{(2)} = \text{“${texs(c2.reply)}”} \ (${c2.steps.length} \text{ tokens})\end{gathered}`, ""),
      card("The loop", String.raw`\begin{aligned} &\tau_0 = \varnothing \\ &y^{(n)} = \text{write}\big(\text{prompt}(q, \tau_{n-1})\big) \\ &\text{if parse}(y^{(n)}) = \text{tool}(n, a):\ \tau_n = \tau_{n-1} \Vert (y^{(n)}, \text{tool}_n(a)); \ \text{else stop}\end{aligned}`,
        String.raw`\begin{gathered}\tau_1 = \big(\texttt{${texs(c1.reply)}},\ \text{“${c1.result}”}\big) \\ \to\; \text{answer: “${texs(t.T.answer)}”}\end{gathered}`, "At most 3 tool calls; then the harness gives up. That is the whole agent."),
    ].join("");
    ["#ag-all-ctx", "#ag-all-harness", "#ag-all-loop"].forEach(s => M.texAll($(s)));
  }

  // ================================================================== section by section: one walker for everything
  let STEPS = [], walk = null;
  function buildSteps() {
    const S = AG.S, acts = S.acts, steps = [];
    const N = (title, o) => steps.push(Object.assign({ group: "Network", kind: o.back ? "back" : "fwd", title }, o));
    N("The inputs: four points", { reach: 1, active: 0, run: (box, n, i) => ({ eq: String.raw`X = ${pm(XOR.x, 0)}, \qquad \mathbf{y} = ${pm(XOR.y.map(v => [v]), 0)}`, text: `XOR is 1 when exactly one input is 1. No straight line separates the 1s from the 0s, which is why the network needs hidden layers that bend. We follow point (${XOR.x[i].join(", ")}), target ${XOR.y[i]}.` }) });
    for (let l = 1; l <= 4; l++) {
      const last = l === 4, a = last ? "sigmoid" : acts[l - 1], name = last ? "Output" : `Hidden layer ${l}`;
      N(`${name}: weighted sums`, { reach: l + 1, active: l, show: { [l]: "z" }, focus: [l, 0], run: (box, n, i) => {
        const P = n.P0, F = n.F, Ain = F.A[l - 1][i];
        return { eq: String.raw`\mathbf{z}${sup(l)} = \mathbf{a}${sup(l - 1)} W${sup(l)} + \mathbf{b}${sup(l)}`, num: dotTex(Ain, P[l - 1].W.map(r => r[0]), { bias: P[l - 1].b[0], lhs: `z${sup(l)}_1`, out: F.Z[l - 1][i][0] }),
          text: `Each of the ${P[l - 1].W[0].length} neurons takes every value of the layer before, times its own weight, plus its bias. Here is neuron 1; the whole row is (${F.Z[l - 1][i].map(v => f(v)).join(", ")}).` };
      } });
      N(`${name}: ${AM.NAMES[a]}`, { reach: l + 1, active: 0, focus: [l, 0], curve: last ? null : l - 1, run: (box, n, i) => {
        const z = n.F.Z[l - 1][i][0], av = n.F.A[l][i][0];
        return { eq: AM.TEX[a][0], num: String.raw`${fnTex(a)}(${tn(z)}) = ${tn(av, 4)}`, text: last ? `The sigmoid squeezes the score into a chance between 0 and 1: the network says ${f(100 * av, 1)}% that the answer is 1.` : `The bend. Without it, layer after layer would collapse into one matrix product, and one matrix can only draw a straight border. Row: (${n.F.A[l][i].map(v => f(v)).join(", ")}).` };
      } });
    }
    N("The loss for this point", { reach: 5, active: 0, kind: "err", run: (box, n, i) => {
      const p = n.F.p[i], y = XOR.y[i], t = AM.lossTerms(n.F, XOR.y);
      return { eq: String.raw`L_i = -\big[y_i \log \hat{y}_i + (1 - y_i)\log(1 - \hat{y}_i)\big]`, num: String.raw`L_{${i + 1}} = -\log ${y ? tn(p, 4) : `(1 - ${tn(p, 4)})`} = ${tn(t[i], 4)}; \qquad L = \tfrac14\textstyle\sum_i L_i = ${tn(n.L, 4)}`, text: "How wrong the network is: small when it gives the right answer a high chance." };
    } });
    N("Output delta: ŷ − y", { reach: 5, active: 4, back: true, backFrom: 4, run: (box, n, i) => ({ eq: String.raw`\delta^{(4)}_i = \frac{\partial L}{\partial z^{(4)}_i} = \frac{\hat{y}_i - y_i}{n}`, num: String.raw`\delta^{(4)}_{${i + 1}} = \frac{${tn(n.F.p[i], 4)} - ${XOR.y[i]}}{4} = ${tn(n.B.D[3][i][0], 5)}`, text: "The derivation in the sheet above: the sigmoid's slope cancels the fractions of the cross-entropy, leaving prediction minus target." }) });
    for (let l = 4; l >= 1; l--) {
      const name = l === 4 ? "Output layer" : `Hidden layer ${l}`;
      if (l < 4) {
        N(`${name}: carry the error back`, { reach: 5, active: l + 1, back: true, backFrom: l + 1, focus: [l, 0], run: (box, n, i) => ({ eq: String.raw`e^{(${l})}_k = \sum_j \delta^{(${l + 1})}_j W^{(${l + 1})}_{kj}`, num: dotTex(n.B.D[l][i], n.P0[l].W[0], { lhs: `e^{(${l})}_1`, out: n.B.E[l - 1][i][0], d: 4 }), text: "Neuron 1 of this layer fed every neuron of the next one; it collects their deltas through the same weights." }) });
        N(`${name}: times the slope of ${AM.NAMES[acts[l - 1]]}`, { reach: 5, active: 0, back: true, backFrom: l, focus: [l, 0], curve: l - 1, run: (box, n, i) => ({ eq: String.raw`\delta^{(${l})}_k = e^{(${l})}_k \cdot ${fnTex(acts[l - 1])}'\big(z^{(${l})}_k\big)`, num: String.raw`\delta^{(${l})}_1 = ${tf(n.B.E[l - 1][i][0], 5)} \times ${tf(n.B.S[l - 1][i][0], 4)} = ${tn(n.B.D[l - 1][i][0], 5)}`, text: `${AM.TEX[acts[l - 1]] ? "" : ""}A flat part of the curve (slope near 0) stops the error here: that is a vanishing gradient. ReLU's slope is exactly 0 for negative sums, so such a neuron learns nothing from this point.` }) });
      }
      N(`${name}: slopes of the weights`, { reach: 5, active: l, back: true, backFrom: l, focus: [l, 0], run: (box, n) => {
        const Ain = n.F.A[l - 1], D = n.B.D[l - 1];
        return { eq: String.raw`\frac{\partial L}{\partial W^{(${l})}_{11}} = \sum_{i=1}^{4} a^{(${l - 1})}_{i1}\, \delta^{(${l})}_{i1}`, num: dotTex(Ain.map(r => r[0]), D.map(r => r[0]), { d: 4, out: n.B.g[l - 1].W[0][0] }), text: `Summed over all four points: each point's value on the first input of this layer times its delta at neuron 1. The bias slope is just the sum of the deltas: ${f(n.B.g[l - 1].b[0], 5)}.` };
      } });
    }
    N("One step of gradient descent", { reach: 5, active: "all", kind: "learn", run: (box, n) => ({ eq: String.raw`w \leftarrow w - \eta\, \frac{\partial L}{\partial w}, \qquad \eta = ${AM.LR}`, num: String.raw`\begin{gathered}W^{(1)}_{11}: \ ${tn(n.P0[0].W[0][0], 5)} - ${AM.LR} \times ${tf(n.B.g[0].W[0][0], 5)} = ${tn(n.P1[0].W[0][0], 5)} \\ L: ${tn(n.L, 5)} \to ${tn(n.L1, 5)}\end{gathered}`, text: `All ${AM.nParams()} numbers move a little against their slopes at once.` }) });
    N(`${AM.EPOCHS.toLocaleString("en")} steps`, { reach: 5, active: "all", kind: "learn", trained: true, chart: true, run: (box, n) => ({ eq: String.raw`L_0 = ${tn(n.L, 4)} \;\to\; L_{${AM.EPOCHS}} = ${tn(n.Lt, 6)}`, text: n.run.first >= 0 ? `Every point is right and the loss is below ${AM.SOLVED} from step ${n.run.first}. Final chances: ${n.Ft.p.map((p, i) => `(${XOR.x[i].join(",")}) ${f(p, 3)}`).join(", ")}.` : `With these activations the network does not solve XOR from this start: ${n.run.right} of 4 points right. Try another activation in the picture above.` }) });

    // ---------------------------------------------------------------- the language model
    const L = (title, o) => steps.push(Object.assign({ group: "LLM", kind: o.back ? "back" : "enc", title }, o));
    const s = AG.slm(), C = s.C, G = s.G, cfg = s.cfg, d = cfg.d, hd = d / cfg.heads, Tn = s.inp.length, t = Tn - 1, P = s.P, B0 = C.blocks[0], tgt = s.tg[t];
    const mx = (Mx, title, o = {}) => box => M.matrix(box, Mx, Object.assign({ title, rowLabels: s.labels, row: t, sweep: true, max: 14 }, o));
    L("Characters to ids", { run: () => ({ eq: String.raw`\begin{gathered}\text{“${texs(s.line.slice(0, -1))}”} \\ \downarrow \\ (${s.ids.slice(0, 12).join(", ")}, \dots)\end{gathered}`, text: `${s.ids.length} characters, a vocabulary of ${s.m.tok.size}. The inputs are the first ${Tn}; each one must predict the next.` }) });
    L("Embedding", { viz: mx(C.x0, "X⁰"), run: () => ({ eq: String.raw`X^{0}_{t} = E_{\text{id}_t} + P_t`, num: String.raw`X^{0}_{${t + 1},1} = ${tf(P["embed.tok"][s.inp[t]][0], 4)} + ${tf(P["embed.pos"][t][0], 4)} = ${tn(C.x0[t][0], 4)}`, text: `Row ${t + 1} is “${s.piece(s.inp[t])}”.` }) });
    const xr = C.x0[t], mu = xr.reduce((a, b) => a + b, 0) / d, va = xr.reduce((a, b) => a + (b - mu) ** 2, 0) / d;
    L("Layer norm", { viz: mx(B0.n1, "N₁ (block 1)"), run: () => ({ eq: String.raw`\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + 10^{-5}}}, \quad n = \gamma \odot \hat{x} + \beta`, num: String.raw`\begin{gathered}\mu = ${tn(mu, 4)},\ \sigma^2 = ${tn(va, 4)} \\ n_1 = ${tf(P["block0.ln1.g"][0], 3)} \cdot \frac{${tf(xr[0], 4)} - ${tf(mu, 4)}}{${tn(Math.sqrt(va + 1e-5), 4)}} + ${tf(P["block0.ln1.b"][0], 3)} = ${tn(B0.n1[t][0], 4)}\end{gathered}`, text: "Each row is centred and scaled to unit spread, then stretched and shifted by learned γ and β." }) });
    L("Query, key, value", { viz: mx(B0.qkv, "[Q K V] (block 1)"), run: () => ({ eq: String.raw`q_t = n_t W_{qkv}[:, 1{:}${d}] + b`, num: dotTex(B0.n1[t].slice(0, 4), P["block0.attn.qkv.W"].slice(0, 4).map(r => r[0]), { lhs: "q_{t,1}", d: 3, out: B0.qkv[t][0] }).replace(/&= [^&]+\\end\{aligned\}$/, `&\\quad + \\dots \\\\ &= ${tn(B0.qkv[t][0], 4)}\\end{aligned}`), text: `One product makes all three: ${3 * d} columns, the first ${d} are queries, then keys, then values. (Only the first 4 of ${d} terms shown.)` }) });
    const j0 = B0.att[0][t].indexOf(Math.max(...B0.att[0][t]));
    L("Attention score", { viz: mx(B0.scores[0], "S₁ (block 1, head 1)", { sel: [t, j0] }), run: () => ({ eq: String.raw`S_{tj} = \frac{q_t \cdot k_j}{\sqrt{${hd}}}, \quad j \le t`, num: String.raw`\begin{aligned} S_{${t + 1},${j0 + 1}} &= \tfrac{1}{\sqrt{${hd}}}\big(${B0.qkv[t].slice(0, hd).map((v, k) => `${k && k % 4 === 0 ? "\\\\ &\\qquad " : ""}${tf(v, 2)}\\cdot${tf(B0.qkv[j0][d + k], 2)}`).join(" + ")}\big) \\ &= ${tn(B0.scores[0][t][j0], 4)}\end{aligned}`, text: `How well position ${t + 1}'s question matches position ${j0 + 1}'s key (“${s.piece(s.inp[j0])}”). Later positions are masked to −∞.` }) });
    L("Softmax over the row", { viz: mx(B0.att[0], "A₁ (block 1, head 1)", { sel: [t, j0] }), run: () => ({ eq: String.raw`A_{tj} = \frac{e^{S_{tj}}}{\sum_{u \le t} e^{S_{tu}}}`, num: String.raw`A_{${t + 1},${j0 + 1}} = ${tn(B0.att[0][t][j0], 4)}, \quad \textstyle\sum_j A_{${t + 1},j} = 1`, text: "The scores become weights that add up to 1: where this position looks." }) });
    L("Mix the values, project, add", { viz: mx(B0.x_mid, "X′ = X + Y Wₒ + bₒ"), run: () => ({ eq: String.raw`y_t = \sum_{j \le t} A_{tj} v_j, \qquad x'_t = x_t + y_t W_o + b_o`, num: String.raw`y_{t,1} = ${tn(B0.mix[t][0], 4)}, \quad x'_{t,1} = ${tf(xr[0], 4)} + ${tf(B0.proj[t][0], 4)} = ${tn(B0.x_mid[t][0], 4)}`, text: "The residual: attention only adds to the stream, it never replaces it." }) });
    const kk = B0.pre[t].indexOf(Math.max(...B0.pre[t]));
    L("An MLP neuron", { viz: mx(B0.up, "U = GELU(…) (block 1)", { sel: [t, kk] }), run: () => ({ eq: String.raw`u_{tk} = \mathrm{GELU}\big(n'_t \cdot W_{\uparrow}[:, k] + b_k\big)`, num: String.raw`z = ${tn(B0.pre[t][kk], 4)} \;\to\; \mathrm{GELU}(z) = ${tn(B0.up[t][kk], 4)}`, text: `Neuron ${kk + 1} of ${cfg.ff}: exactly the unit of the XOR network, with GELU as its activation.` }) });
    L("Down and add", { viz: mx(B0.x_out, "X″ (block 1 out)"), run: () => ({ eq: String.raw`x''_t = x'_t + u_t W_{\downarrow} + b_{\downarrow}`, num: String.raw`x''_{t,1} = ${tf(B0.x_mid[t][0], 4)} + ${tf(B0.down[t][0], 4)} = ${tn(B0.x_out[t][0], 4)}`, text: "Block 2 repeats all of this with its own weights." }) });
    L("Logit of the right next character", { viz: mx(C.logits, "Z = H Eᵀ", { sel: [t, tgt] }), run: () => ({ eq: String.raw`Z_{tv} = h_t \cdot E_v`, num: String.raw`Z_{${t + 1},\text{“${texs(s.piece(tgt))}”}} = ${tn(C.logits[t][tgt], 4)}`, text: `The final vector is scored against every row of the embedding table. The target after “${s.piece(s.inp[t])}” is “${s.piece(tgt)}”.` }) });
    L("Softmax and the loss", { kind: "err", run: () => ({ eq: String.raw`\log p_{t,v} = Z_{tv} - \log \textstyle\sum_u e^{Z_{tu}}, \qquad L = -\frac{1}{T}\sum_t \log p_{t,\text{target}_t}`, num: String.raw`p = e^{${tn(C.logp[t][tgt], 4)}} = ${tn(Math.exp(C.logp[t][tgt]), 4)}; \quad L = ${tn(s.loss, 4)}`, text: `Averaged over all ${Tn} positions.` }) });
    L("Backward: logits", { back: true, viz: mx(G.dlogits, "∂L/∂Z", { sel: [t, tgt] }), run: () => ({ eq: String.raw`\frac{\partial L}{\partial Z_{tv}} = \frac{p_{tv} - [v = \text{target}_t]}{T}`, num: String.raw`\frac{${tn(Math.exp(C.logp[t][tgt]), 4)} - 1}{${Tn}} = ${tn(G.dlogits[t][tgt], 5)}`, text: "Exactly the XOR network's output delta, p − y, now with a softmax over every character." }) });
    const D1 = G.blocks[1];
    L("Backward: through GELU", { back: true, viz: mx(D1.pre, "∂L/∂pre (block 2)"), run: () => { const z = C.blocks[1].pre[t][0], sl = s.SLM.geluSlope(z); return { eq: String.raw`\frac{\partial L}{\partial z} = \frac{\partial L}{\partial u} \cdot \mathrm{GELU}'(z)`, num: String.raw`${tf(D1.up[t][0], 6)} \times ${tf(sl, 4)} = ${tn(D1.pre[t][0], 6)}`, text: "The same rule as the XOR network's hidden layers." }; } });
    L("Backward: through softmax", { back: true, viz: mx(D1.scores[0], "∂L/∂S (block 2, head 1)"), run: () => { const A = C.blocks[1].att[0][t], dA = D1.att[0][t], r = A.reduce((s2, a, j) => s2 + a * dA[j], 0); return { eq: String.raw`\frac{\partial L}{\partial S_{tj}} = A_{tj}\Big(\frac{\partial L}{\partial A_{tj}} - \sum_u A_{tu}\frac{\partial L}{\partial A_{tu}}\Big)`, num: String.raw`${tn(A[t], 4)} \times \big(${tf(dA[t], 6)} - ${tf(r, 6)}\big) = ${tn(D1.scores[0][t][t], 7)}`, text: "Softmax's slope: a weight can only grow if another shrinks, so each slope is measured against the row's average." }; } });
    L("Backward: a weight's slope", { back: true, viz: box => M.matrix(box, G["block0.mlp.up.W"], { title: "∂L/∂W↑ (block 1)", sweep: true, max: 10 }), run: () => ({ eq: String.raw`\frac{\partial L}{\partial W_{\uparrow,ik}} = \sum_t n'_{ti}\, \frac{\partial L}{\partial z_{tk}}`, num: String.raw`\frac{\partial L}{\partial W_{\uparrow,1,1}} = ${tn(G["block0.mlp.up.W"][0][0], 7)}`, text: `Summed over all ${Tn} positions, as the XOR slopes were summed over four points.` }) });
    L("One step for the whole model", { kind: "learn", run: () => { const Q = s.SLM.sgdStep(P, G, 0.1), L2 = s.SLM.loss(s.SLM.forward(Q, s.inp, cfg), s.tg); return { eq: String.raw`\theta \leftarrow \theta - \eta \nabla_\theta L, \qquad \eta = 0.1`, num: String.raw`L: ${tn(s.loss, 5)} \to ${tn(L2, 5)}`, text: "Every weight of the language model moves against its slope, exactly as in the XOR network. Pretraining is this step, many thousands of times." }; } });

    // ---------------------------------------------------------------- context, harness, agent
    const tt = AG.turn(), c1 = tt.c1, c2 = tt.c2, m = c1.math;
    const O = (group, kind, title, o) => steps.push(Object.assign({ group, kind, title }, o));
    O("Context", "enc", "The window", { run: () => ({ eq: String.raw`|c| = ${c1.tokens.length} \le 64`, text: `The first prompt fills ${c1.tokens.length} of 64 positions; the second ${c2.tokens.length}. Everything else the agent knows (the tool's result, the earlier call) has to be pasted into this window by the harness.` }) });
    O("Context", "enc", "The causal mask, in the agent's model", { viz: box => M.matrix(box, tt.cap.attention[0][1], { title: "Block 1, head 2 of the agent's model", rowLabels: c1.tokens.map((x, i) => `${i + 1}: ${vis(x.piece)}`), row: c1.tokens.length - 1, sweep: true }), run: () => ({ eq: String.raw`A_{ij} = 0 \text{ for } j > i`, text: "Everything above the diagonal is exactly 0: no position reads the future." }) });
    O("Context", "enc", "The key/value cache", { run: () => ({ eq: String.raw`${tt.T.plain} \text{ positions} \to ${tt.T.cached}`, text: `The same answer with ${(tt.T.plain / tt.T.cached).toFixed(1)} times less work: keys and values of positions already seen are kept.` }) });
    O("Harness", "learn", "The template", { run: () => ({ eq: String.raw`\texttt{<|user|>What is the weather in Los Angeles?<|assistant|>}`, text: `${c1.tokens.length} tokens: ${c1.tokens.map(x => `${vis(x.piece)} (${x.id})`).join(", ")}.` }) });
    O("Harness", "learn", "Parse the reply", { run: () => ({ eq: String.raw`\texttt{${texs(c1.reply)}} \mapsto \text{tool}(\text{weather}, \text{“${c1.arg}”})`, text: `The model wrote ${c1.steps.length} tokens; its least sure was “${vis(c1.steps.reduce((a, b) => (b.p < a.p ? b : a)).piece)}” at ${f(100 * Math.min(...c1.steps.map(x => x.p)), 2)}%.` }) });
    O("Harness", "learn", "Run the tool by hand", { run: () => ({ eq: String.raw`\begin{aligned} h &= ${m.terms.map((x, j) => `${j && j % 6 === 0 ? "\\\\ &\\quad " : ""}${x.k}\\times${x.cp}`).join(" + ")} \\ &= ${m.h}\end{aligned}`, num: String.raw`\begin{gathered}t = 35 + (${m.h} \bmod 70) = 35 + ${m.h % 70} = ${m.t} \\ \text{SKIES}[${m.h} \bmod 8 = ${m.sky_i}] = \text{${m.sky}}\end{gathered}`, text: `Each letter's code point times its position (L = 76, o = 111, …).` }) });
    O("Harness", "learn", "Paste the result back", { run: () => ({ eq: String.raw`\text{prompt}(q, \tau_1): ${c2.tokens.length} \text{ tokens}`, text: `${c2.prompt}` }) });
    O("Agent", "out", "The loop, end to end", { run: () => ({ eq: String.raw`\begin{gathered}q \xrightarrow{\text{template}} c_0 \xrightarrow{\pi_\theta} \texttt{${texs(c1.reply)}} \\ \xrightarrow{\text{parse, tool}} \text{“${c1.result}”} \xrightarrow{\text{template}} c_1 \xrightarrow{\pi_\theta} \text{answer}\end{gathered}`, text: `“${tt.T.answer}” Two model calls, one tool call, ${c1.steps.length + c2.steps.length} tokens written. The model never ran the tool and never saw the internet: the harness did the acting, the model did the choosing.` }) });
    return steps;
  }

  function showStep(k) {
    const st = STEPS[k], box = $("#ag-sstep"), n = AG.net(), i = AG.S.pt;
    const r = st.run(box, n, i) || {};
    box.innerHTML = `<p class="ns-t"><span class="ns-g" data-g="${st.kind}">${esc(st.group)}</span>${esc(st.title)}</p>
      ${r.text ? `<p>${esc(r.text)}</p>` : ""}${r.eq ? M.tex(r.eq) : ""}${r.num ? M.tex(r.num) : ""}
      ${st.group === "Network" ? `<svg id="ag-snet" viewBox="0 0 770 330" role="img" aria-label="The XOR network at this step"></svg>` : ""}
      <div class="ag-svz"></div>${st.chart ? `<div class="ag-two"><canvas id="ag-scurve" role="img" aria-label="Training loss over ${AM.EPOCHS} steps"></canvas><figure class="ag-fd"><canvas id="ag-sfield"></canvas><figcaption></figcaption></figure></div>` : ""}`;
    if (st.group === "Network") AG.netSVG($("#ag-snet"), { P: st.trained ? n.Pt : n.P0, F: st.trained ? n.Ft : n.F, B: n.B, reach: st.reach, active: st.active, back: st.back, backFrom: st.backFrom, show: st.show, focus: st.focus, animate: true });
    if (st.viz) st.viz(box.querySelector(".ag-svz"));
    if (st.chart) {
      const cv = $("#ag-scurve"), c = n.run.curve;
      if (MO && MO.on()) MO.tween(p => M.chart(cv, [{ v: c, colour: M.css("--accent") }], { p, min: 0, max: Math.max(0.8, ...c), xlabel: `step 0 to ${AM.EPOCHS}`, h: 180 }), { duration: 900 });
      else M.chart(cv, [{ v: c, colour: M.css("--accent") }], { min: 0, max: Math.max(0.8, ...c), xlabel: `step 0 to ${AM.EPOCHS}`, h: 180 });
      AG.field($("#ag-sfield"), n.Pt, "after training");
    }
    M.texAll(box);
    if (MO) MO.reveal(box.querySelectorAll(":scope > p, .mx-tex"), { gap: 45 });
  }

  function rebuild(keep) {
    STEPS = buildSteps();
    const k = keep && walk ? walk.k : 0;
    walk = M.walker($("#ag-swalk"), STEPS, showStep, { ms: 3200, start: Math.min(k, STEPS.length - 1) });
  }

  AG.mathReady = function () {
    allNet(); allLLM(); allAgent(); rebuild(false);
    AG.on(() => { allNet(); rebuild(true); });
    // the sheet's tabs: show one part at a time
    $$("#ag-tabs button").forEach(b => b.addEventListener("click", () => {
      $$("#ag-tabs button").forEach(x => x.setAttribute("aria-selected", String(x === b)));
      $$(".ag-pane").forEach(p => { p.hidden = p.id !== b.getAttribute("aria-controls"); });
      if (MO) MO.reveal($$(`#${b.getAttribute("aria-controls")} .ag-eq, #${b.getAttribute("aria-controls")} .ag-cell-c`).slice(0, 12), { gap: 30 });
    }));
    $$(".ag-jump").forEach(b => b.addEventListener("click", () => { const k = STEPS.findIndex(s => s.group === b.dataset.group); if (k >= 0) walk.go(k); }));
  };
})();
