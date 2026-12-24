/*
 * steps.js - every step of one forward pass, written out three ways side by side:
 *     the equation  |  the same equation with this sentence's real numbers  |  the tensor it fills in
 *
 *   Steps.build(trace, { pos, layer, head })   -> [{ id, group, title, plain, eq, work, op, cells, value, model }]
 *   Steps.render(container, steps, trace, inspector)
 *
 * Built live from the lesson model (engine.js + trace.js), so your own sentence works. Each step also carries
 * `value` (what the worked arithmetic gives) and `model` (the same number read from the model's own tensor);
 * the page prints the gap. transparent_transformer/open_trace.py builds the same records in Python, for the
 * lesson model (tests/test_steps.py compares the two) and for open 1-2 billion parameter models.
 */
(function (root) {
  "use strict";
  const E = () => root.Engine;
  // ------------------------------------------------------------------ number formatting for TeX
  const f = (v, d = 3) => {
    if (!isFinite(v)) return v > 0 ? "\\infty" : "-\\infty";
    const a = Math.abs(v);
    let s = a !== 0 && (a >= 1e4 || a < 1e-3) ? v.toExponential(2).replace(/e([+-])(\d+)/, (m, sg, ex) => `\\times 10^{${sg === "-" ? "-" : ""}${+ex}}`) : v.toFixed(a >= 100 ? 1 : d);
    if (/^-0\.0+$/.test(s)) s = s.slice(1);
    return s;
  };
  const p = v => (v < 0 ? `(${f(v)})` : f(v));                         // parenthesise negatives inside products
  const terms = (list, n, extra = "") => {                             // a + b + c + ... + z  (n terms in total)
    if (list.length <= 4 || n <= 4) return list.join(" + ") + extra;
    return `${list.slice(0, 3).join(" + ")} + \\cdots + ${list[list.length - 1]}${extra}`;
  };
  const vec = (a, n = 3) => `[${Array.from(a.slice(0, n), v => f(v)).join(",\\ ")},\\ \\ldots,\\ ${f(a[a.length - 1])}]`;
  const tok = s => `\\text{“${String(s).replace(/\\/g, "\\textbackslash ").replace(/[{}$&#%_^~]/g, c => "\\" + c).replace(/ /g, "}{\\scriptstyle\\sqcup}\\text{")}”}`;   // a visible mark for spaces (KaTeX has no glyph for ␣)

  // ------------------------------------------------------------------ helpers over flat row-major arrays
  const row = (data, r, width) => data.subarray(r * width, r * width + width);
  const col = (W, nin, nout, j) => Float32Array.from({ length: nin }, (_, k) => W[k * nout + j]);
  const DOT = "\\,{\\cdot}\\,";                                       // a multiplication dot that never starts a new line
  const dotTerms = (a, b, n) => Array.from({ length: n }, (_, k) => `${p(a[k])}${DOT}${p(b[k])}`);
  const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
  const argmax = a => { let m = -Infinity, k = 0; for (let i = 0; i < a.length; i++) if (a[i] > m) { m = a[i]; k = i; } return k; };
  const argmaxAbs = a => { let m = -1, k = 0; for (let i = 0; i < a.length; i++) if (Math.abs(a[i]) > m) { m = Math.abs(a[i]); k = i; } return k; };

  function build(tr, o = {}) {
    const Eng = E(), w = Eng.weights(o.model || "aligned"), D = tr.D, T = tr.T, HD = tr.HD, FF = tr.FF;
    const i = o.pos ?? T - 1, l = o.layer ?? 0, h = o.head ?? 0, L = `L${l}.`, B = `block${l}.`;
    const steps = [], add = s => steps.push(s);
    const name = tr.pieces[i];

    // ---------------------------------------------------------------- input
    const bytes = Array.from(new TextEncoder().encode(tr.prompt));
    add({ id: "bytes", group: "input", title: "Text becomes bytes", plain: "UTF-8 turns every character into one to four whole numbers between 0 and 255. Ordinary letters take one byte each.",
      eq: "b = \\operatorname{UTF8}(\\text{text}) \\in \\{0, \\dots, 255\\}^{n}",
      work: `${Array.from(tr.prompt.slice(0, 4), c => `${tok(c)} \\to ${new TextEncoder().encode(c)[0]}`).join(",\\ ")},\\ \\ldots \\quad n = ${bytes.length}`,
      op: "bytes", cells: [[0, 0], [0, 1], [0, 2], [0, 3]], value: bytes.length, model: tr.byId.bytes.data.length });

    const wordIdx = tr.pieces.reduce((best, s, k) => (!s.startsWith("<|") && s.length > tr.pieces[best].length ? k : best), 1);
    const word = tr.pieces[wordIdx], ms = Eng.mergeSteps(word).map(ids => ids.map(Eng.piece));
    add({ id: "bpe", group: "input", title: "Bytes merge into tokens", plain: `Byte-pair encoding (BPE) repeatedly glues together the neighbouring pair that was most common in the training text (the lowest merge rank). Here is the word ${JSON.stringify(word)}.`,
      eq: "(a, b) = \\arg\\min_{\\text{adjacent pairs}} \\operatorname{rank}(a, b), \\qquad a\\,b \\to ab",
      work: ms.map(s => s.map(x => tok(x)).join("\\,")).slice(0, 7).join(" \\;\\to\\; ") + (ms.length > 7 ? " \\to \\cdots" : ""),
      op: "tokens", cells: [[0, wordIdx]], value: ms.length - 1, model: ms.length - 1 });

    add({ id: "template", group: "input", title: "The chat template wraps the question", plain: "Two special tokens tell the model who is speaking. The model answers after <|assistant|>.",
      eq: "t = [\\,\\texttt{<|user|>},\\ \\operatorname{BPE}(\\text{question}),\\ \\texttt{<|assistant|>}\\,]",
      work: `t = [${tr.ids.slice(0, 3).join(",\\ ")},\\ \\ldots,\\ ${tr.ids[T - 1]}] \\quad T = ${T}`, op: "tokens", cells: [[0, 0], [0, T - 1]], value: T, model: tr.ids.length });

    // ---------------------------------------------------------------- embedding
    const e = row(tr.byId.tok_emb.data, i, D), pe = row(tr.byId.pos_emb.data, i, D), x0 = row(tr.byId.x0.data, i, D);
    add({ id: "tok_emb", group: "embedding", title: "Look up the token's vector", plain: `Token ${JSON.stringify(name)} has id ${tr.ids[i]}, so its vector is row ${tr.ids[i]} of the embedding table. No arithmetic: a lookup.`,
      eq: "e_i = W_E[t_i] \\in \\mathbb{R}^{d}", work: `e_{${i}} = W_E[${tr.ids[i]}] = ${vec(e)}`, op: "tok_emb", cells: [[i, 0], [i, 1], [i, 2]], value: e[0], model: w["embed.tok"][tr.ids[i] * D] });
    add({ id: "pos_emb", group: "embedding", title: "Look up the position's vector", plain: `Position ${i} has its own learned vector, so the model can tell first from last.`,
      eq: "p_i = W_P[i]", work: `p_{${i}} = W_P[${i}] = ${vec(pe)}`, op: "pos_emb", cells: [[i, 0], [i, 1], [i, 2]], value: pe[0], model: w["embed.pos"][i * D] });
    add({ id: "x0", group: "embedding", title: "Add them: the residual stream starts", plain: "Number by number, token vector plus position vector.",
      eq: "x^{(0)}_i = e_i + p_i", work: `x^{(0)}_{${i}} = [${[0, 1].map(k => `${p(e[k])} + ${p(pe[k])}`).join(",\\ ")},\\ \\ldots] = ${vec(x0, 2)}`,
      op: "x0", cells: [[i, 0], [i, 1]], value: e[0] + pe[0], model: x0[0] });

    // ---------------------------------------------------------------- block l: attention
    const xin = row(l === 0 ? tr.byId.x0.data : tr.byId[`L${l - 1}.x_out`].data, i, D);
    lnSteps(add, `${L}ln1`, xin, w[B + "ln1.g"], w[B + "ln1.b"], row(tr.byId[L + "ln1"].data, i, D), i, l, "attention", "x");
    const n1 = row(tr.byId[L + "ln1"].data, i, D), Wqkv = w[B + "attn.qkv.W"], bqkv = w[B + "attn.qkv.b"], c = h * HD;
    const qCol = col(Wqkv, D, 3 * D, c), qv = dot(n1, qCol) + bqkv[c];
    add({ id: "q", group: `block ${l} · attention`, title: "One query number", plain: `Every query number is a weighted sum of the ${D} normalised numbers: column ${c} of W_Q gives the weights. This is the first number of head ${h}'s query for ${JSON.stringify(name)}.`,
      eq: "q_{i,j} = \\sum_{k=1}^{d} \\hat{x}_{i,k}\\, (W_Q)_{k,j} + b_j",
      work: `q_{${i},${c}} = ${terms(dotTerms(n1, qCol, D), D)} + ${p(bqkv[c])} = ${f(qv)}`, op: L + "Q", cells: [[i, c]], value: qv, model: tr.byId[L + "Q"].data[i * D + c] });
    const kCol = col(Wqkv, D, 3 * D, D + c), vCol = col(Wqkv, D, 3 * D, 2 * D + c);
    const kv = dot(n1, kCol) + bqkv[D + c], vv = dot(n1, vCol) + bqkv[2 * D + c];
    add({ id: "kv", group: `block ${l} · attention`, title: "Its key and value: same recipe, other weights", plain: "Keys and values come out of the same normalised row, through their own matrices.",
      eq: "k_{i,j} = \\hat{x}_i \\cdot (W_K)_{:,j} + b^K_j, \\qquad v_{i,j} = \\hat{x}_i \\cdot (W_V)_{:,j} + b^V_j",
      work: `k_{${i},${c}} = ${terms(dotTerms(n1, kCol, D), D)} + ${p(bqkv[D + c])} = ${f(kv)} \\\\ v_{${i},${c}} = ${terms(dotTerms(n1, vCol, D), D)} + ${p(bqkv[2 * D + c])} = ${f(vv)}`,
      op: L + "K", cells: [[i, c]], value: kv, model: tr.byId[L + "K"].data[i * D + c] });

    // attention for head h, row i
    const Q = tr.byId[L + "Q"].data, K = tr.byId[L + "K"].data, V = tr.byId[L + "V"].data;
    const qh = Float32Array.from({ length: HD }, (_, k) => Q[i * D + c + k]);
    const kh = j => Float32Array.from({ length: HD }, (_, k) => K[j * D + c + k]);
    const scores = Array.from({ length: T }, (_, j) => (j <= i ? dot(qh, kh(j)) / Math.sqrt(HD) : -Infinity));
    const A = tr.byId[`${L}A${h}`].data, js = argmax(Array.from({ length: i + 1 }, (_, j) => A[i * T + j]));
    add({ id: "score", group: `block ${l} · attention`, title: "How well one key answers the query", plain: `Head ${h} compares ${JSON.stringify(name)}'s 16-number query with ${JSON.stringify(tr.pieces[js])}'s key, the one it ends up attending to most. Dividing by √16 = 4 keeps scores from growing with the head size.`,
      eq: "s_{i,j} = \\frac{q^{(h)}_i \\cdot k^{(h)}_j}{\\sqrt{d_k}} = \\frac{1}{\\sqrt{d_k}} \\sum_{c=1}^{d_k} q^{(h)}_{i,c}\\, k^{(h)}_{j,c}",
      work: `s_{${i},${js}} = \\tfrac{1}{4}\\big(${terms(dotTerms(qh, kh(js), HD), HD)}\\big) = \\tfrac{${f(dot(qh, kh(js)))}}{4} = ${f(scores[js])}`,
      op: `${L}A${h}`, cells: [[i, js]], value: scores[js], model: null });
    add({ id: "mask", group: `block ${l} · attention`, title: "Mask the future", plain: `Position ${i} may only look at positions 0 to ${i}. Later positions get minus infinity, so softmax gives them exactly zero.`,
      eq: "S_{i,j} \\leftarrow -\\infty \\quad \\text{for } j > i",
      work: `S_{${i}} = [${scores.slice(0, Math.min(3, i + 1)).map(v => f(v)).join(",\\ ")}${i + 1 > 3 ? ",\\ \\ldots" : ""}${i < T - 1 ? `,\\ ${f(scores[i])},\\ -\\infty,\\ \\ldots` : ""}]`,
      op: `${L}A${h}`, cells: Array.from({ length: T - i - 1 }, (_, k) => [i, i + 1 + k]), value: scores.filter(isFinite).length, model: i + 1 });
    const mx = Math.max(...scores.slice(0, i + 1)), ex = scores.slice(0, i + 1).map(s => Math.exp(s - mx)), Z = ex.reduce((a, b) => a + b, 0);
    const order = [...ex.keys()].sort((a, b) => ex[b] - ex[a]);
    add({ id: "softmax_attn", group: `block ${l} · attention`, title: "Softmax: scores become weights", plain: "Exponentiate each allowed score (after subtracting the largest, which changes nothing but avoids overflow), then divide by the total so the row sums to 1.",
      eq: "a_{i,j} = \\frac{e^{s_{i,j} - \\max_{j'} s_{i,j'}}}{\\sum_{j' \\le i} e^{s_{i,j'} - \\max_{j'} s_{i,j'}}}",
      work: `\\textstyle\\sum_{j \\le ${i}} e^{s_{${i},j} - ${p(mx)}} = ${terms(ex.map(v => f(v)), ex.length)} = ${f(Z)} \\\\ a_{${i},${js}} = \\tfrac{${f(ex[js])}}{${f(Z)}} = ${f(ex[js] / Z)}${order[1] !== undefined ? `, \\quad a_{${i},${order[1]}} = \\tfrac{${f(ex[order[1]])}}{${f(Z)}} = ${f(ex[order[1]] / Z)}` : ""}`,
      op: `${L}A${h}`, cells: [[i, js]], value: ex[js] / Z, model: A[i * T + js] });
    const vcol = Array.from({ length: i + 1 }, (_, j) => V[j * D + c]), zval = vcol.reduce((s, v, j) => s + A[i * T + j] * v, 0);
    add({ id: "mix", group: `block ${l} · attention`, title: "Blend the values", plain: "The head's output is an average of the value vectors, weighted by attention. One number of it:",
      eq: "z^{(h)}_{i,c} = \\sum_{j \\le i} a_{i,j}\\, v^{(h)}_{j,c}",
      work: `z_{${i},${c}} = ${terms(vcol.map((v, j) => `${f(A[i * T + j])}${DOT}${p(v)}`), vcol.length)} = ${f(zval)}`,
      op: L + "heads", cells: [[i, c]], value: zval, model: tr.byId[L + "heads"].data[i * D + c] });
    const zrow = row(tr.byId[L + "heads"].data, i, D), Wo = w[B + "attn.proj.W"], bo = w[B + "attn.proj.b"];
    const kf = argmaxAbs(row(tr.byId[L + "attn_out"].data, i, D)), oCol = col(Wo, D, D, kf), ov = dot(zrow, oCol) + bo[kf];
    add({ id: "proj", group: `block ${l} · attention`, title: "Join the heads and project", plain: `The ${tr.H} heads' outputs sit side by side (${D} numbers), and W_O mixes them back into the stream's ${D} features. Feature ${kf}, the one attention changes most here:`,
      eq: "o_{i,k} = \\sum_{c=1}^{d} z_{i,c}\\, (W_O)_{c,k} + b^O_k",
      work: `o_{${i},${kf}} = ${terms(dotTerms(zrow, oCol, D), D)} + ${p(bo[kf])} = ${f(ov)}`, op: L + "attn_out", cells: [[i, kf]], value: ov, model: tr.byId[L + "attn_out"].data[i * D + kf] });
    const xmid = row(tr.byId[L + "x_mid"].data, i, D);
    add({ id: "res1", group: `block ${l} · attention`, title: "Add to the stream (residual)", plain: "Attention's result is added to what was there. Nothing is overwritten.",
      eq: "x'_{i} = x_{i} + o_{i}", work: `x'_{${i},${kf}} = ${p(xin[kf])} + ${p(ov)} = ${f(xin[kf] + ov)}`, op: L + "x_mid", cells: [[i, kf]], value: xin[kf] + ov, model: xmid[kf] });

    // ---------------------------------------------------------------- block l: MLP
    lnSteps(add, `${L}ln2`, xmid, w[B + "ln2.g"], w[B + "ln2.b"], row(tr.byId[L + "ln2"].data, i, D), i, l, "MLP", "x'");
    const n2 = row(tr.byId[L + "ln2"].data, i, D), W1 = w[B + "mlp.up.W"], b1 = w[B + "mlp.up.b"], W2 = w[B + "mlp.down.W"], b2 = w[B + "mlp.down.b"];
    const act = row(tr.byId[L + "mlp_act"].data, i, FF), nn = argmax(act), u1 = col(W1, D, FF, nn), uval = dot(n2, u1) + b1[nn];
    add({ id: "up", group: `block ${l} · MLP`, title: "Widen: one hidden neuron", plain: `The MLP widens ${D} numbers to ${FF}. Neuron ${nn} is the most active one for ${JSON.stringify(name)}:`,
      eq: "u_{i,n} = \\sum_{k=1}^{d} \\hat{x}'_{i,k}\\, (W_1)_{k,n} + (b_1)_n",
      work: `u_{${i},${nn}} = ${terms(dotTerms(n2, u1, D), D)} + ${p(b1[nn])} = ${f(uval)}`, op: L + "mlp_pre", cells: [[i, nn]], value: uval, model: tr.byId[L + "mlp_pre"].data[i * FF + nn] });
    const gv = 0.5 * uval * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (uval + 0.044715 * uval ** 3)));
    add({ id: "gelu", group: `block ${l} · MLP`, title: "Bend it: GELU", plain: "GELU (Gaussian Error Linear Unit) lets positive values through almost unchanged and squashes negative ones towards zero. It is what makes the network more than one big matrix.",
      eq: "g = \\tfrac{1}{2} u \\left(1 + \\tanh\\!\\left[\\sqrt{2/\\pi}\\,\\big(u + 0.044715\\,u^{3}\\big)\\right]\\right)",
      work: `g = \\tfrac{1}{2}${DOT}${p(uval)}\\left(1 + \\tanh\\!\\left[0.798${DOT}\\big(${p(uval)} + 0.044715${DOT}${p(uval)}^{3}\\big)\\right]\\right) = ${f(gv)}`,
      op: L + "mlp_act", cells: [[i, nn]], value: gv, model: act[nn] });
    const d1 = col(W2, FF, D, kf), mval = dot(act, d1) + b2[kf];
    add({ id: "down", group: `block ${l} · MLP`, title: "Narrow: back to the stream's width", plain: `All ${FF} bent neurons are mixed back into ${D} features. Feature ${kf} again:`,
      eq: "m_{i,k} = \\sum_{n=1}^{d_{\\text{ff}}} g_{i,n}\\, (W_2)_{n,k} + (b_2)_k",
      work: `m_{${i},${kf}} = ${terms(dotTerms(act, d1, FF), FF)} + ${p(b2[kf])} = ${f(mval)}`, op: L + "mlp_out", cells: [[i, kf]], value: mval, model: tr.byId[L + "mlp_out"].data[i * D + kf] });
    const xout = row(tr.byId[L + "x_out"].data, i, D);
    add({ id: "res2", group: `block ${l} · MLP`, title: "Add to the stream again", plain: `The block's output. ${l < tr.L - 1 ? `Block ${l + 1} starts from here and repeats every step above with its own weights.` : "This was the last block."}`,
      eq: "x^{(\\ell+1)}_{i} = x'_{i} + m_{i}", work: `x^{(${l + 1})}_{${i},${kf}} = ${p(xmid[kf])} + ${p(mval)} = ${f(xmid[kf] + mval)}`,
      op: L + "x_out", cells: [[i, kf]], value: xmid[kf] + mval, model: xout[kf] });

    // ---------------------------------------------------------------- output (always from the last position)
    const last = row(tr.byId[`L${tr.L - 1}.x_out`].data, T - 1, D), hfin = tr.byId.h_final.data;
    lnSteps(add, "final", last, w["ln_f.g"], w["ln_f.b"], hfin, T - 1, null, "output", "x^{(L)}");
    const z = tr.byId.logits.data, v1 = tr.top[0].id, v2 = tr.top[1].id, Wv1 = row(w["embed.tok"], v1, D);
    add({ id: "logit", group: "output", title: "Score every token in the vocabulary", plain: `Only the last position predicts. Its vector is compared with each of the ${tr.V} rows of the same embedding table (weight tying). The highest score:`,
      eq: "z_v = h \\cdot W_E[v] = \\sum_{k=1}^{d} h_k\\, (W_E)_{v,k}",
      work: `z_{${tok(tr.top[0].piece)}} = ${terms(dotTerms(hfin, Wv1, D), D)} = ${f(dot(hfin, Wv1))} \\\\ z_{${tok(tr.top[1].piece)}} = h \\cdot W_E[${v2}] = ${f(z[v2])}`,
      op: "logits", cells: [[0, v1]], value: dot(hfin, Wv1), model: z[v1] });
    const zmax = Math.max(...z); let Zs = 0; for (const v of z) Zs += Math.exp(v - zmax);
    add({ id: "softmax", group: "output", title: "Softmax over the whole vocabulary", plain: `Scores become probabilities that add up to 1 across all ${tr.V} tokens.`,
      eq: "P(v) = \\frac{e^{z_v - z_{\\max}}}{\\sum_{u} e^{z_u - z_{\\max}}}",
      work: `\\textstyle\\sum_{u=1}^{${tr.V}} e^{z_u - ${p(zmax)}} = ${f(Zs)} \\\\ P(${tok(tr.top[0].piece)}) = \\tfrac{e^{${f(z[v1] - zmax)}}}{${f(Zs)}} = ${f(Math.exp(z[v1] - zmax) / Zs)}, \\quad P(${tok(tr.top[1].piece)}) = \\tfrac{e^{${f(z[v2] - zmax)}}}{${f(Zs)}} = ${f(Math.exp(z[v2] - zmax) / Zs)}`,
      op: "probs", cells: [[0, v1], [0, v2]], value: Math.exp(z[v1] - zmax) / Zs, model: tr.byId.probs.data[v1] });

    // ---------------------------------------------------------------- sampling
    const tau = o.temperature ?? 0.8, zt = Array.from(z, v => (v - zmax) / tau), mt = Math.max(...zt); let Zt = 0; for (const v of zt) Zt += Math.exp(v - mt);
    const pt = zt.map(v => Math.exp(v - mt) / Zt), ord = [...pt.keys()].sort((a, b) => pt[b] - pt[a]);
    const u = o.draw ?? 0.42; let cum = 0, pick = ord[ord.length - 1], kpick = 0;
    for (let k = 0; k < ord.length; k++) { cum += pt[ord[k]]; if (u <= cum) { pick = ord[k]; kpick = k; break; } }
    const cums = []; let cc = 0; for (let k = 0; k <= Math.min(kpick + 1, 3); k++) { cc += pt[ord[k]]; cums.push(cc); }
    add({ id: "sample", group: "sampling", title: "Pick the next token", plain: `Greedy decoding takes the top token. Sampling divides the scores by a temperature τ = ${tau}, then draws: walk down the tokens adding up probabilities until the total passes a random number u = ${u}.`,
      eq: "P_\\tau(v) = \\frac{e^{z_v/\\tau}}{\\sum_u e^{z_u/\\tau}}, \\qquad \\text{pick the first } v \\text{ with } \\sum_{v' \\preceq v} P_\\tau(v') \\ge u",
      work: `P_{${tau}}: ${ord.slice(0, 3).map(v => `${tok(Eng.piece(v))}\\ ${f(pt[v])}`).join(",\\ ")},\\ \\ldots \\\\ \\text{running total } ${cums.map(v => f(v)).join(",\\ ")} \\ \\Rightarrow\\ u = ${u} \\text{ picks } ${tok(Eng.piece(pick))}`,
      op: "probs", cells: [[0, pick]], value: pick, model: pick });
    add({ id: "detok", group: "sampling", title: "Back to text", plain: "The chosen id is looked up in the vocabulary, its bytes are decoded as UTF-8, and the new token is appended to the input for the next round.",
      eq: "\\text{text} = \\operatorname{UTF8}^{-1}\\big(\\operatorname{bytes}(t_{T+1})\\big), \\qquad t \\leftarrow [t,\\ t_{T+1}]",
      work: `t_{${T}} = ${v1} \\to ${tok(tr.top[0].piece)} \\quad \\text{then run all steps again with } T = ${T + 1}`,
      op: "probs", cells: [[0, v1]], value: v1, model: tr.top[0].id });

    // ---------------------------------------------------------------- learning from this one example
    const y = o.target ?? v2, py = Math.exp(z[y] - zmax) / Zs, g1 = Math.exp(z[v1] - zmax) / Zs;
    add({ id: "loss", group: "learning", title: "If the right answer were another token: the loss", plain: `Training compares the prediction with the real next token. Suppose it should have been ${JSON.stringify(Eng.piece(y))}. Cross-entropy is minus the log of the probability given to it: small when the model was confident and right.`,
      eq: "\\mathcal{L} = -\\log P(y)", work: `\\mathcal{L} = -\\log ${f(py)} = ${f(-Math.log(py))}`, op: "probs", cells: [[0, y]], value: -Math.log(py), model: -Math.log(tr.byId.probs.data[y]) });
    add({ id: "grad", group: "learning", title: "Which way to nudge each score", plain: "The gradient of softmax followed by cross-entropy is strikingly simple: predicted probability minus 1 for the right token, minus 0 for every other. Backpropagation (stage 7) carries this signal back through every step above.",
      eq: "\\frac{\\partial \\mathcal{L}}{\\partial z_v} = P(v) - [v = y]",
      work: `\\tfrac{\\partial \\mathcal{L}}{\\partial z_{${tok(Eng.piece(y))}}} = ${f(py)} - 1 = ${f(py - 1)}, \\qquad \\tfrac{\\partial \\mathcal{L}}{\\partial z_{${tok(tr.top[0].piece)}}} = ${f(g1)} - 0 = ${f(g1)}`,
      op: "logits", cells: [[0, y], [0, v1]], value: py - 1, model: tr.byId.probs.data[y] - 1 });
    return steps;
  }

  // three layer-norm steps (mean, variance, one normalised number); reused for ln1, ln2 and the final norm
  function lnSteps(add, op, x, g, b, out, i, l, part, sym) {
    const D = x.length, grp = l === null ? "output" : `block ${l} · ${part}`;
    let mu = 0; for (const v of x) mu += v; mu /= D;
    let va = 0; for (const v of x) va += (v - mu) ** 2; va /= D;
    const k = argmaxAbs(out), val = g[k] * (x[k] - mu) / Math.sqrt(va + 1e-5) + b[k];
    const sub = op === "final" ? "f" : op.endsWith("ln1") ? "1" : "2";
    add({ id: op + ".mean", group: grp, title: op === "final" ? "Final layer norm: the mean" : "Layer norm: the mean", plain: `Layer norm rescales each row on its own. First the average of its ${D} numbers.`,
      eq: `\\mu_i = \\frac{1}{d} \\sum_{k=1}^{d} ${sym}_{i,k}`, work: `\\mu_{${i}} = \\tfrac{1}{${D}}\\big(${terms(Array.from(x, v => p(v)), D)}\\big) = ${f(mu)}`,
      op, cells: [[op === "final" ? 0 : i, 0]], value: mu, model: null });
    add({ id: op + ".var", group: grp, title: "Layer norm: the spread", plain: "Then the variance: the average squared distance from the mean.",
      eq: `\\sigma_i^2 = \\frac{1}{d} \\sum_{k=1}^{d} (${sym}_{i,k} - \\mu_i)^2`, work: `\\sigma_{${i}}^2 = \\tfrac{1}{${D}}\\big(${terms(Array.from(x, v => `(${f(v - mu)})^2`), D)}\\big) = ${f(va)}`,
      op, cells: [[op === "final" ? 0 : i, 0]], value: va, model: null });
    add({ id: op + ".norm", group: grp, title: "Layer norm: one normalised number", plain: `Subtract the mean, divide by the spread, then apply the learned scale γ and shift β. Feature ${k}:`,
      eq: `\\hat{${sym.replace(/\^\{\(L\)\}/, "")}}_{i,k} = \\gamma^{(${sub})}_k \\, \\frac{${sym}_{i,k} - \\mu_i}{\\sqrt{\\sigma_i^2 + \\epsilon}} + \\beta^{(${sub})}_k, \\quad \\epsilon = 10^{-5}`,
      work: `${p(g[k])} \\cdot \\frac{${p(x[k])} - ${p(mu)}}{\\sqrt{${f(va)} + 10^{-5}}} + ${p(b[k])} = ${f(val)}`,
      op, cells: [[op === "final" ? 0 : i, k]], value: val, model: out[k] });
  }

  // split TeX into lines at top-level "\\" (and "\qquad" for equations), never inside \begin{...}...\end{...}
  function splitLines(tex, qquad) {
    const out = []; let depth = 0, cur = "", k = 0;
    while (k < tex.length) {
      if (tex.startsWith("\\begin{", k)) depth++;
      if (tex.startsWith("\\end{", k)) depth--;
      if (depth === 0 && tex.startsWith("\\\\", k) && /\s/.test(tex[k + 2] || " ")) { out.push(cur); cur = ""; k += 2; continue; }
      if (depth === 0 && qquad && tex.startsWith("\\qquad", k)) { out.push(cur); cur = ""; k += 7; continue; }
      cur += tex[k++];
    }
    out.push(cur);
    return out.map(x => x.trim().replace(/,$/, "")).filter(Boolean);
  }

  // ------------------------------------------------------------------ render
  // each part of the pipeline has its own riso ink (riso.css); the second name is the text colour that reads on it
  const GROUP_HUE = { input: ["--g-input", "--on-a-dark"], embedding: ["--g-embed", "--on-a-dark"], attention: ["--g-attn", "--on-a-dark"], MLP: ["--g-mlp", "--on-a-light"],
                      output: ["--g-out", "--on-a-light"], sampling: ["--g-sample", "--on-a-dark"], learning: ["--g-learn", "--on-a-light"] };
  function render(box, steps, tr, ins, opts = {}) {
    const I = root.Inspector, K = (t, el) => root.katex ? root.katex.render(t, el, { displayMode: true, throwOnError: false, trust: false, strict: "ignore" }) : (el.textContent = t);
    box.innerHTML = ""; let lastGroup = null, n = 0;
    for (const s of steps) {
      const hueKey = Object.keys(GROUP_HUE).find(k => s.group.includes(k)) || "input";
      if (s.group !== lastGroup) {
        const h = document.createElement("h2"); h.className = "grp"; h.id = "g-" + s.group.replace(/\W+/g, "-");
        h.style.setProperty("--g", `var(${GROUP_HUE[hueKey][0]})`); h.style.setProperty("--g-on", `var(${GROUP_HUE[hueKey][1]})`);
        h.textContent = s.group.replace(/^./, c => c.toUpperCase()); box.append(h); lastGroup = s.group;
      }
      n++;
      const art = document.createElement("article"); art.className = "step"; art.id = "s-" + s.id; art.style.setProperty("--g", `var(${GROUP_HUE[hueKey][0]})`); art.style.setProperty("--g-on", `var(${GROUP_HUE[hueKey][1]})`);
      const gap = s.model === null || s.model === undefined ? null : Math.abs(s.value - s.model);
      art.innerHTML = `<header><span class="n num">${n}</span><h3>${I.esc(s.title)}</h3><p>${I.esc(s.plain)}</p></header>
        <div class="cols"><figure class="c-eq"><figcaption>The equation</figcaption><div class="tex"></div></figure>
        <figure class="c-work"><figcaption>With this sentence's numbers</figcaption><div class="tex"></div>${gap === null ? "" : `<p class="chk ${gap < 1e-3 ? "ok" : "bad"}"><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${gap < 1e-3 ? "M4 12.5l5 5L20 6.5" : "M6 6l12 12M18 6L6 18"}"/></svg>${gap < 1e-3 ? "Matches the model's own tensor" : "Differs from the model's tensor"}: gap <span class="num">${gap.toExponential(1)}</span></p>`}</figure>
        <figure class="c-ten"><figcaption>${s.op && tr.byId[s.op] ? I.esc(tr.byId[s.op].label) : ""}</figcaption></figure></div>`;
      // long equations are split at \qquad into separate lines so the equation column never needs a scrollbar
      const eqBox = art.querySelector(".c-eq .tex");
      for (const line of splitLines(s.eq, true)) {
        const d = document.createElement("div"); d.className = "line"; eqBox.append(d);
        root.katex ? root.katex.render("\\displaystyle " + line, d, { displayMode: false, throwOnError: false, strict: "ignore" }) : (d.textContent = line);
      }
      // worked lines are typeset inline (\displaystyle) so long sums wrap at + and = instead of scrolling sideways
      const wk = art.querySelector(".c-work .tex");
      for (const line of splitLines(s.work, false)) {
        const d = document.createElement("div"); d.className = "line"; wk.append(d);
        root.katex ? root.katex.render("\\displaystyle " + line, d, { displayMode: false, throwOnError: false, strict: "ignore" }) : (d.textContent = line);
      }
      const op = tr.byId[s.op];
      if (op) {
        const g = I.grid(op), b = document.createElement("button"); b.type = "button"; b.className = "mini press";
        b.setAttribute("aria-label", `Open ${op.label} in the Tensor Inspector; highlighted: ${s.cells.length} cell${s.cells.length === 1 ? "" : "s"}`);
        const frame = document.createElement("span"); frame.className = "mini-c"; b.append(frame);
        const cv = document.createElement("canvas"); I.heat(cv, op); frame.append(cv);
        const cells = s.cells.slice(0, 24);
        for (let [r, cc] of cells) {
          if (op.shape.length === 1) { const idx = r * op.shape[0] + cc; r = Math.floor(idx / g.cols); cc = idx % g.cols; }   // 1-D cells are [0, index]
          const m = document.createElement("i"); m.style.left = `${(cc / g.cols) * 100}%`; m.style.top = `${(r / g.rows) * 100}%`; m.style.width = `max(4px, ${100 / g.cols}%)`; m.style.height = `max(4px, ${100 / g.rows}%)`; frame.append(m); }
        b.insertAdjacentHTML("beforeend", `<span class="shape num">${op.shape.join(" × ")}</span>`);
        b.addEventListener("click", () => ins && ins.open(s.op, b));
        art.querySelector(".c-ten").append(b);
      }
      box.append(art);
    }
    return n;
  }
  root.Steps = { build, render, fmt: f };
})(typeof window !== "undefined" ? window : globalThis);
