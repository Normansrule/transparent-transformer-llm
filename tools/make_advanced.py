"""
Packs the advanced track's measurements into docs/advanced_data.js for the advanced lab (docs/advanced.html).
Run after:  python -m transparent_transformer.scaling [--corpus docs] / .modern / .inference
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transparent_transformer import paths  # noqa: E402
from transparent_transformer.inference import REAL  # noqa: E402


def load(name):
    f = paths.ARTIFACTS / name
    return json.loads(f.read_text()) if f.exists() else None


def ladder(res):
    if not res:
        return None
    return {"train_tokens": res["train_tokens"], "val_tokens": res["val_tokens"], "samples": res.get("samples", {}),
            "runs": [{"name": n, **{k: r[k] for k in ("params", "best_val", "train_loss_at_best", "best_step", "stopped_at", "seconds")},
                      "d_model": r["config"]["d_model"], "n_layers": r["config"]["n_layers"],
                      "val_steps": r["val_steps"], "val_loss": [round(v, 4) for v in r["val_loss"]]} for n, r in res["runs"].items()]}


def group(files):
    rungs = []
    for f in files:
        for r in json.loads(f.read_text())["rungs"]:
            g = next((x for x in rungs if x["name"] == r["name"]), None)
            if g is None:
                g = {"name": r["name"], "params": r["params"], "flags": r["flags"], "vals": []}
                rungs.append(g)
            g["vals"].append(r["best_val"])
    return rungs


rungs = group([f for f in [paths.ARTIFACTS / "modern_ladder.json"] if f.exists()])
rungs_books = group(sorted(paths.ARTIFACTS.glob("modern_ladder_books*.json")))
inf = load("inference_log.json") or {}
out = {"weather": ladder(load("scaling.json")), "books": ladder(load("scaling_books.json")), "modern": rungs, "modern_books": rungs_books,
       "moe": load("moe.json"), "long": load("long_context.json"), "modern_kv": inf.get("modern_kv"), "spec_sample": inf.get("spec_sample"),
       "kv": inf.get("kv", []), "spec": inf.get("spec", []), "real": REAL}
(ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
print("wrote docs/advanced_data.js")


# ---- the same numbers into the chapters, so prose tables never drift from the measurements
def fill(md: Path, tag: str, body: str) -> None:
    import re
    t = md.read_text()
    block = f"<!-- {tag} -->\n{body}\n<!-- /{tag} -->"
    t = re.sub(rf"<!-- {tag} -->(.*?<!-- /{tag} -->)?", lambda _: block, t, count=1, flags=re.S)
    md.write_text(t)


def scale_table(L, label):
    rows = [f"| {label} | parameters | blocks × width | tokens per parameter | held-out loss | training loss | gap | best step |",
            "|---|--:|:-:|--:|--:|--:|--:|--:|"]
    best = min(L["runs"], key=lambda r: r["best_val"])
    for r in L["runs"]:
        b = "**" if r is best else ""
        rows.append(f"| {b}{r['name']}{b} | {r['params']:,} | {r['n_layers']} × {r['d_model']} | {L['train_tokens'] / r['params']:.2f} | "
                    f"{b}{r['best_val']:.3f}{b} | {r['train_loss_at_best']:.3f} | {r['best_val'] - r['train_loss_at_best']:+.3f} | {r['best_step']:,} |")
    return "\n".join(rows)


ADV = ROOT / "advanced"
if out["weather"] and out["books"]:
    fill(ADV / "01-more-parameters.md", "SCALE_TABLE",
         f"**Weather text** ({out['weather']['train_tokens']:,} training tokens):\n\n{scale_table(out['weather'], 'size')}\n\n"
         f"**Eight novels** ({out['books']['train_tokens']:,} training tokens, their own 768-token tokenizer):\n\n{scale_table(out['books'], 'size')}\n\n"
         "Bold: the best size on held-out text. *Gap* = held-out minus training loss at the kept checkpoint: how much the model memorised.")
def modern_table(rs):
    lines = ["| design | parameters | held-out loss, each run | average |", "|---|--:|:-:|--:|"]
    for r in rs:
        lines.append(f"| {r['name']} | {r['params']:,} | {', '.join(f'{v:.3f}' for v in r['vals'])} | **{sum(r['vals']) / len(r['vals']):.3f}** |")
    return "\n".join(lines)


if rungs or rungs_books:
    fill(ADV / "02-the-modern-block.md", "MODERN_TABLE",
         (f"**Eight novels** (much more to learn):\n\n{modern_table(rungs_books)}\n\n" if rungs_books else "")
         + (f"**Weather text** (little to learn):\n\n{modern_table(rungs)}" if rungs else ""))
print("filled the advanced chapters' tables")

if out["moe"]:
    order = ["dense, same work per token", "4 experts, top-1", "4 experts, top-1, renormalised weights", "4 experts, top-2", "dense, same total size"]
    runs = out["moe"]["runs"]
    names = sorted(dict.fromkeys(r["name"] for r in runs), key=lambda n: order.index(n) if n in order else 99)
    rows = ["| model | parameters | used per token | held-out loss, each run | average |", "|---|--:|--:|:-:|--:|"]
    for n in names:
        rs = [r for r in runs if r["name"] == n]
        rows.append(f"| {n} | {rs[0]['params']:,} | {rs[0]['active']:,} | {', '.join(f'{r['best_val']:.3f}' for r in rs)} | "
                    f"**{sum(r['best_val'] for r in rs) / len(rs):.3f}** |")
    fill(ADV / "06-mixture-of-experts.md", "MOE_TABLE", "\n".join(rows))
    ex = next((r["experts"] for r in runs if r.get("experts") and r["name"] == "4 experts, top-1"), None)
    if ex:
        lines = ["What the router learned, in the last block of a top-1 model (held-out text): each expert's share of tokens, "
                 "and tokens it gets far more often than average, with how often that token goes to it.", "",
                 "| expert | share of tokens | typical tokens |", "|:-:|:-:|---|"]
        for i, e in enumerate(ex, 1):
            toks = ", ".join(f"`{t.strip() or repr(t)}` {round(100 * h)}%" for t, h in list(zip(e["tokens"], e["how_often"]))[:6])
            lines.append(f"| {i} | {round(100 * e['share'])}% | {toks} |")
        fill(ADV / "06-mixture-of-experts.md", "MOE_EXPERTS", "\n".join(lines))
if out["long"]:
    rows = ["| variant | positions 0–63 (trained) | 64–127 | 128–255 |", "|---|:-:|:-:|:-:|"]
    for n, b in out["long"]["bands"].items():
        rows.append(f"| {n} | {b[0]:.3f} | {b[1]:.3f} | {b[2]:.3f} |")
    fill(ADV / "07-long-context.md", "LONG_TABLE", "\n".join(rows) + "\n\nAverage loss over each band of positions; lower is better.")
print("filled advanced 6 and 7")


# ---- advanced 8: other model families
def families():
    runs = [r for f in sorted(paths.ARTIFACTS.glob("families_seeds*.json")) for r in json.loads(f.read_text())["runs"]]
    if not runs:
        return None
    rows = []
    for name in dict.fromkeys(r["name"] for r in runs):
        rs = sorted((r for r in runs if r["name"] == name), key=lambda r: r["seed"])
        rows.append({"name": name, "kind": rs[0]["flags"]["kind"], "params": rs[0]["params"], "vals": [r["best_val"] for r in rs],
                     "seconds": sum(r["seconds"] for r in rs) / len(rs), "state_bytes": rs[0]["state_bytes"], "sample": rs[0]["sample"]})
    # the two transformers of advanced 2, same novels, same training budget; KV cache = layers x (K and V) x K/V width x 2 bytes per token
    for name, rung, kv_width in [("transformer, GPT-2 style", "GPT-2 block (stages 1-10)", 64), ("transformer, LLaMA style", "+ GQA, 2 K/V groups (LLaMA-style)", 32)]:
        g = next((x for x in rungs_books if x["name"] == rung), None)
        if g:
            secs = [r["seconds"] for f in sorted(paths.ARTIFACTS.glob("modern_ladder_books*.json"))
                    for r in json.loads(f.read_text())["rungs"] if r["name"] == rung and r.get("seconds")]
            rows.append({"name": name, "kind": "attention", "params": g["params"], "vals": g["vals"], "seconds": sum(secs) / max(1, len(secs)),
                         "kv_bytes_per_token": 2 * 2 * kv_width * 2, "long_ok": rung != "GPT-2 block (stages 1-10)"})
    return {"rows": rows, "ngram": load("ngram_books.json"), "profile": load("families_profile.json"), "longer": load("families_longer.json"),
            "copy": load("families_copy.json")}


fam = families()
if fam:
    out["families"] = fam
    (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    md = ADV / "08-other-model-families.md"

    def kb(b):
        return f"{b:,} bytes" if b < 1000 else f"{b / 1000:,.0f} KB"
    rows = ["| model | how it remembers the past | parameters | held-out loss, each run | average | memory while writing token 1,000 |",
            "|---|---|--:|:-:|--:|--:|"]
    how = {"rnn": "one state vector, squashed by tanh", "lstm": "a state plus a gated memory lane",
           "ssm": "a state mixed by an input-dependent gate", "attention": "keeps every earlier token and looks back"}
    best = min(fam["rows"], key=lambda r: sum(r["vals"]) / len(r["vals"]))
    for r in fam["rows"]:
        mem = kb(r["state_bytes"]) + ", fixed" if "state_bytes" in r else kb(1000 * r["kv_bytes_per_token"]) + ", grows" + ("" if r.get("long_ok") else " (and it cannot read past 64)")
        b = "**" if r is best else ""
        rows.append(f"| {b}{r['name']}{b} | {how[r['kind']]} | {r['params']:,} | {', '.join(f'{v:.3f}' for v in r['vals'])} | "
                    f"**{sum(r['vals']) / len(r['vals']):.3f}** | {mem} |")
    cp = fam["copy"]
    if cp and cp["runs"]:
        L = max(r["length"] for r in cp["runs"].values())
        best = {r["name"]: r["accuracy"] for r in cp["runs"].values() if r["length"] == L}
        rec = max(v for n, v in best.items() if "transformer" not in n)
        fam["copy_take"] = (f"Repeating {L} random tokens: the LLaMA-style transformer gets <b>{100 * best.get('transformer, LLaMA style', 0):.0f}%</b> right; "
                            f"the best recurrent model <b>{100 * rec:.0f}%</b> (guessing: {100 / cp['symbols']:.0f}%). A small fixed state cannot hold them all. "
                            "Reading 256 tokens is the other way round: the recurrent models barely notice, while the transformer falls apart.")
        (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    fill(md, "FAMILY_TABLE", "\n".join(rows) + "\n\nSame novels, same tokenizer, same 3,000 training steps of 16 pieces × 64 tokens, two runs each. "
         "Memory counts 16-bit numbers.")
    if fam["ngram"]:
        rows = ["| count table | numbers stored | held-out loss |", "|---|--:|--:|"]
        for n, r in fam["ngram"].items():
            rows.append(f"| {n}-gram (looks at the last {int(n) - 1} token{'s' if int(n) > 2 else ''}) | {r['numbers']:,} | {r['loss']:.3f} |")
        fill(md, "NGRAM_TABLE", "\n".join(rows))
    p, cp = fam["profile"], fam["copy"]
    if cp and cp["runs"]:
        lens = sorted({r["length"] for r in cp["runs"].values()})
        rows = ["| model | " + " | ".join(f"repeat {n} random tokens" for n in lens) + " |", "|---|" + ":-:|" * len(lens)]
        for name in dict.fromkeys(r["name"] for r in cp["runs"].values()):
            cells = [cp["runs"].get(f"{name} | {n}") for n in lens]
            rows.append(f"| {name} | " + " | ".join(f"{100 * c['accuracy']:.0f}%" if c else "–" for c in cells) + " |")
        fill(md, "COPY_TABLE", "\n".join(rows) + f"\n\nShare of the repeated tokens predicted exactly, on 256 new test sequences. Each model was trained "
             f"from scratch on this task for {cp['steps']:,} steps. Tokens come from {cp['symbols']} symbols, so guessing gets about {100 / cp['symbols']:.0f}% right.")
    if p:
        rows = [f"| model | positions 0–63 (trained) | 64–127 | 128–{p['length'] - 1} |", "|---|:-:|:-:|:-:|"]
        for n, b in p["long"].items():
            rows.append(f"| {n} | {b[0]:.3f} | {b[1]:.3f} | {b[2]:.3f} |")
        fill(md, "FAMILY_LONG", "\n".join(rows) + "\n\nAverage held-out loss over each band of positions; lower is better. "
             "The GPT-2-style transformer is missing: its position table stops at 64.")
    if fam["longer"]:
        rows = ["| model | at step 3,000 of 15,000 | best in 15,000 steps | at step |", "|---|:-:|:-:|--:|"]
        for n, r in fam["longer"].items():
            at3k = r["val_loss"][r["val_steps"].index(3000)] if 3000 in r["val_steps"] else float("nan")
            rows.append(f"| {n} | {at3k:.3f} | **{r['best_val']:.3f}** | {r['best_step']:,} |")
        fill(md, "FAMILY_LONGER", "\n".join(rows))
    print("filled advanced 8")


# ---- advanced 9: hybrids and the flagship
books = load("scaling_books.json")


def flagship_data():
    st, h, a = load("hybrid_study.json"), load("flagship_hybrid.json"), load("flagship_attention.json")
    if not (st or h):
        return None
    from transparent_transformer.hybrid import power_law
    sizes = [{"name": n, "params": r["params"], "best_val": r["best_val"]} for n, r in books["runs"].items()] if books else []
    pw = power_law(books["runs"]) if books else None
    keep = lambda L: L and {k: L[k] for k in ("params", "config", "val_steps", "val_loss", "best_val", "best_step", "seconds", "step", "samples") if k in L}
    long9 = {k: keep(load(f"flagship_{k}_9000.json")) for k in ("hybrid", "attention")}
    lib9 = {k: keep(load(f"flagship_{k}_library_9000.json")) for k in ("hybrid", "attention")}
    return {"study": st, "hybrid": keep(h), "attention": keep(a), "sizes": sizes, "power": pw, "quant": load("flagship_quant.json"),
            "long9": long9 if any(long9.values()) else None, "lib9": lib9 if any(lib9.values()) else None}


fl = flagship_data()
if fl:
    out["flagship"] = fl
    (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    md = ADV / "09-the-flagship.md"
    fam_rows = {r["name"]: r for r in (fam["rows"] if fam else [])}
    st = fl["study"]
    if st and st["runs"] and fam:
        cp = (fam.get("copy") or {}).get("runs", {})
        rows = ["| design | blocks | parameters | held-out loss, each run | average | copy 8 tokens | copy 32 tokens | tokens 128–255, full attention | with a 64-token window |",
                "|---|:-:|--:|:-:|--:|:-:|:-:|:-:|:-:|"]
        lw = st.get("long_window", {})
        prof = fam.get("profile") or {}

        def pct(c):
            return f"{100 * c['accuracy']:.0f}%" if c else "–"
        for name, label, pat, ch in [("transformer, LLaMA style", "attention only", "aa", "advanced 2"), ("gated linear recurrence (2 blocks, width 64)", "recurrence only", "rr", "advanced 8")]:
            r = fam_rows.get(name)
            if r:
                lb = prof.get("long", {}).get(name)
                w = lb if pat == "rr" else lw.get(label)
                rows.append(f"| {label} ({ch}) | `{pat}` | {r['params']:,} | {', '.join(f'{v:.3f}' for v in r['vals'])} | **{sum(r['vals']) / len(r['vals']):.3f}** | "
                            f"{pct(cp.get(f'{name} | 8'))} | {pct(cp.get(f'{name} | 32'))} | {f'{lb[2]:.3f}' if lb else '–'} | {f'{w[2]:.3f}' if w else '–'} |")
        for name in dict.fromkeys(r["name"] for r in st["runs"]):
            rs = [r for r in st["runs"] if r["name"] == name]
            lb = st["long"].get(name)
            rows.append(f"| {name} | `{rs[0]['pattern']}` | {rs[0]['params']:,} | {', '.join(f'{r['best_val']:.3f}' for r in rs)} | "
                        f"**{sum(r['best_val'] for r in rs) / len(rs):.3f}** | {pct(st['copy'].get(f'{name} | 8'))} | {pct(st['copy'].get(f'{name} | 32'))} | "
                        f"{f'{lb[2]:.3f}' if lb else '–'} | {f'{lw[name][2]:.3f}' if name in lw else '–'} |")
        fill(md, "STUDY_TABLE", "\n".join(rows) + "\n\nBlocks: `a` = attention, `r` = recurrence, from the bottom up. Same novels and training as advanced 8. "
             "Copy: share of 32-symbol random tokens repeated exactly (guessing gets 3%). Last two columns: average loss at positions 128–255 when reading 256 tokens after training on 64, "
             "with attention over everything or over the last 64 tokens only (recurrence only has no attention to limit).")
    if fl["hybrid"] or fl["attention"]:
        pw = fl["power"]
        pred = lambda n: pw["E"] + pw["A"] * n ** -pw["alpha"]
        rows = ["| model | blocks | parameters | held-out loss | memory while writing token 1,000 |", "|---|:-:|--:|--:|--:|"]
        big = (books or {}).get("runs", {}).get("large")
        if big:
            bc = big["config"]
            rows.append(f"| GPT-2 style, the largest of advanced 1 | {bc['n_layers']} attention | {big['params']:,} | {big['best_val']:.3f} | "
                        f"{2 * bc['n_layers'] * bc['d_model'] * 1000 * 2 / 1e6:.2f} MB, but it cannot read past 64 |")
        for key, label in (("attention", "rival: attention in every block"), ("hybrid", "**flagship: hybrid**")):
            L = fl[key]
            if L:
                c = L["config"]
                from transparent_transformer.hybrid import HybridConfig, HybridLM
                m = HybridLM(HybridConfig(**c))
                done = "" if L.get("step", 3000) >= 3000 else f" (step {L['step']:,} of 3,000)"
                rows.append(f"| {label} | {c['pattern'].count('a')} attention, {c['pattern'].count('r')} recurrence | {L['params']:,} | "
                            f"{L['best_val']:.3f}{done} | {m.memory_bytes(1000) / 1e6:.2f} MB |")
        if fl["hybrid"]:
            n = fl["hybrid"]["params"]
            rows.append(f"| GPT-2 style at {n / 1e6:.1f} million, predicted by the line | 6 attention | {n:,} | {pred(n):.3f} | – |")
        fill(md, "FLAGSHIP_TABLE", "\n".join(rows) + f"\n\nAll trained on the novels for the same 3,000 steps of 16 × 64 tokens. The line through advanced 1's six sizes: "
             f"loss = {pw['E']:.2f} + {pw['A']:.0f} / N^{pw['alpha']:.2f}, where N is the number of parameters.")
    full = {k: load(f"flagship_{k}.json") for k in ("hybrid", "attention")}
    if all(L and "long_window" in L for L in full.values()):
        rows = ["| model | attention reads | positions 0–63 (trained) | 64–127 | 128–255 |", "|---|---|:-:|:-:|:-:|"]
        for k, label in (("attention", "rival: attention in every block"), ("hybrid", "flagship: hybrid")):
            for key, how in (("long", "everything"), ("long_window", "the last 64 tokens")):
                b = full[k][key]
                rows.append(f"| {label} | {how} | {b[0]:.3f} | {b[1]:.3f} | {b[2]:.3f} |")
        fill(md, "FLAG_LONG", "\n".join(rows) + "\n\nAverage held-out loss over each band of positions; lower is better.")
        fl["hybrid"]["long"], fl["hybrid"]["long_window"] = full["hybrid"]["long"], full["hybrid"]["long_window"]
        fl["attention"]["long"], fl["attention"]["long_window"] = full["attention"]["long"], full["attention"]["long_window"]
        (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    qz = fl["quant"]
    if qz:
        names = {"float32": "32-bit floats (as trained)", "8": "8-bit, one scale per column", "4_no_groups": "4-bit, one scale per column",
                 "4_groups_128": "4-bit, one scale per 128 weights", "4": "4-bit, one scale per 32 weights", "3": "3-bit, one scale per 32 weights",
                 "2": "2-bit, one scale per 32 weights"}
        base = qz["float32"]["loss"]
        rows = ["| weights | size | held-out loss | cost |", "|---|--:|--:|--:|"]
        for k, label in names.items():
            if k in qz:
                ship = " (in the lab)" if k in ("8", "4") else ""
                cost = qz[k]['loss'] - base
                rows.append(f"| {label}{ship} | {qz[k]['bytes'] / 1e6:.1f} MB | {qz[k]['loss']:.3f} | {'0' if abs(cost) < 5e-4 else f'{cost:+.3f}'} |")
        fill(md, "QUANT_TABLE", "\n".join(rows) + f"\n\nThe flagship trained for {int(qz['source'][:-4].split('_')[-1]) if qz['source'][-5].isdigit() else 3000:,} steps. "
             "Cost = loss with these weights minus loss with the 32-bit ones.")
    br = load("flagship_browser.json")
    if br and isinstance(br.get("batch"), dict):
        B = br["batch"]
        rows = ["| tokens in one pass | plain JavaScript, per token | WebAssembly SIMD, per token |", "|:-:|--:|--:|"]
        for js, sd in zip(B["js"], B["simd"]):
            rows.append(f"| {js['tokens']} | {js['ms'] / js['tokens']:.2f} ms | {sd['ms'] / sd['tokens']:.2f} ms |")
        rows += ["", "| engine | sampling | guesses per round | guesses kept | plain writing | with the draft | identical text |", "|---|---|:-:|:-:|--:|--:|:-:|"]
        for s in br["speculative"]:
            rows.append(f"| {'SIMD' if s['engine'] == 'simd' else 'JavaScript'} | {'greedy' if not s['temperature'] else f'temperature {s['temperature']}'} | {s['k']} | "
                        f"{s['accepted'] / s['proposed']:.0%} | {s['plain_ms']:.2f} ms/token | {s['fast_ms']:.2f} ms/token | "
                        f"{'yes' if s['same_text'] else ('–' if s['same_text'] is None else 'no')} |")
        fill(md, "SPEC_TABLE", "\n".join(rows) + f"\n\nMeasured with Node.js on one CPU core, 8-bit flagship, best of 40 runs. The draft model takes "
             f"{br['draft_ms']['js']:.2f} ms per token in JavaScript and {br['draft_ms']['simd']:.2f} ms with SIMD. Five prompts, 60 tokens each. "
             "With sampling the text differs from run to run by design, so only greedy text can be compared.")
        fl["browser"] = br
        (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    runs = {(k, c): load(f"flagship_{k}{'_library' if c == 'library' else ''}_9000.json") for k in ("hybrid", "attention") for c in ("books", "library")}
    if all(L and "train_loss_at_best" in L for L in runs.values()):
        rows = ["| model | trained on | training tokens | held-out loss (the novels) | loss on its own training text | gap | held-out loss (the 26 new books) |",
                "|---|---|--:|--:|--:|--:|--:|"]
        for k, label in (("attention", "rival: attention in every block"), ("hybrid", "flagship: hybrid")):
            for c, src in (("books", "the 8 novels"), ("library", "the library: 8 + 26 novels")):
                L = runs[(k, c)]
                lib = f"{L['library_val']:.3f}" if "library_val" in L else "–"
                b = "**" if c == "library" else ""
                rows.append(f"| {label} | {src} | {L['train_tokens'] / 1e6:.1f} million | {b}{L['best_val']:.3f}{b} | {L['train_loss_at_best']:.3f} | "
                            f"{L['best_val'] - L['train_loss_at_best']:+.3f} | {lib} |")
        fill(md, "LIBRARY_TABLE", "\n".join(rows) + "\n\nAll 9,000 steps of 16 × 64 tokens, the same tokenizer and the same held-out paragraphs of the eight novels. "
             "Gap = held-out minus training loss at the kept weights: how much the model memorised.")
    cont = {k: load(f"flagship_{k}_library_18000.json") for k in ("hybrid", "attention")}
    if all(L and L.get("samples") for L in cont.values()):
        rows = ["| model | after 9,000 steps | best in steps 9,000–18,000 | at step | loss on its own training text | held-out loss (the 26 new books) |",
                "|---|:-:|:-:|--:|--:|--:|"]
        for k, label in (("attention", "rival: attention in every block"), ("hybrid", "flagship: hybrid")):
            L, L9 = cont[k], runs[(k, "library")]
            rows.append(f"| {label} | {L9['best_val']:.3f} | **{L['best_val']:.3f}** | {L['best_step']:,} | {L['train_loss_at_best']:.3f} | {L.get('library_val', float('nan')):.3f} |")
        fill(md, "CONT_TABLE", "\n".join(rows) + "\n\nHeld-out loss on the novels unless marked. The second 9,000 steps start from the best weights of the first, "
             "with a new learning-rate cycle at half the peak.")
        fl["cont"] = {k: {f: L[f] for f in ("val_steps", "val_loss", "best_val", "best_step", "library_val")} for k, L in cont.items()}
    lad = load("flagship_speed_ladder.json")
    if lad:
        base = lad[0]["one"]
        rows = ["| engine | one token | per token in a batch of 5 | faster than plain JavaScript |", "|---|--:|--:|--:|"]
        for r in lad:
            rows.append(f"| {r['name']} | {r['one']:.2f} ms | {r['five_per_token']:.2f} ms | {base / r['one']:.1f} × |")
        fill(md, "LADDER_TABLE", "\n".join(rows) + "\n\nThe 8-bit flagship with a full 64-token window, measured with Node.js on one CPU core of this workspace: "
             "best of 3 × 60 runs each, all in one session.")
        fl["ladder"] = lad
    ch = {k: load(f) for k, f in (("none", "flagship_chat_no_replay.json"), ("replay_800", "flagship_chat_replay_800.json"), ("replay", "flagship_chat.json"))}
    if all(ch.values()):
        rows = ["| model | question steps | ordinary text steps (replay) | right answers (held-out passages) | held-out loss on ordinary text |", "|---|--:|--:|--:|--:|"]
        b = ch["replay"]["before"]
        rows.append(f"| base flagship | 0 | 0 | {b['accuracy']:.0%} | {b['heldout_loss']:.3f} |")
        for k, label in (("none", "fine-tuned, no replay"), ("replay_800", "fine-tuned with replay, same total steps"), ("replay", "**fine-tuned with replay, same question steps**")):
            r = ch[k]
            q = r["steps"] // 2 if r.get("replay") else r["steps"]
            rows.append(f"| {label} | {q:,} | {r['steps'] - q if r.get('replay') else 0:,} | {r['after']['accuracy']:.0%} | {r['after']['heldout_loss']:.3f} |")
        fill(md, "CHAT_TABLE", "\n".join(rows) + f"\n\n{ch['replay']['train_examples']:,} training questions from training paragraphs; "
             f"{ch['replay']['test_examples']} test questions from held-out paragraphs. Right = the exact name. "
             "Recorded in v33, from the 9,000-step flagship, with answers cut at 8 tokens (3 of the 127 names are longer).")
        fl["chat"] = ch
    READ = [("flagship_chat_full_swapped", "every weight", "another book's names", "–"),
            ("flagship_chat_lora_swapped", "LoRA, rank 8", "another book's names", "–"),
            ("flagship_chat_full_madeup_copy", "every weight", "made-up names", "lists"),
            ("flagship_chat_lora_madeup_copy", "LoRA, rank 8", "made-up names", "lists"),
            ("flagship_chat_full_mixed_copy", "every weight", "a third of each", "lists"),
            ("flagship_chat_lora_mixed_copy_r32", "LoRA, rank 32", "a third of each", "lists"),
            ("flagship_chat_lora_mixed_copy_r32_lr0.001", "LoRA, rank 32, learning rate 0.001", "a third of each", "lists"),
            ("flagship_chat_lora_mixed_copy_r32_4800", "**LoRA, rank 32 (in the lab)**", "a third of each", "lists"),
            ("flagship_chat_lora_mixed_copy_story_r32_6400", "LoRA, rank 32", "a third of each", "lists and stories"),
            ("flagship_chat_lora_mixed_copy_r32_4800_on_story_base", "LoRA, rank 32, on the story-drilled flagship", "a third of each", "lists")]
    rd = [(load(s + ".json"), *rest) for s, *rest in READ]
    rd = [r for r in rd if r[0] and "copy_probe" in r[0]["after"]]
    if rd:
        rows = ["| what learns | names in the training questions | copying drills | question steps | numbers trained | real names | another book's names | made-up names | copy probe | held-out loss |",
                "|---|---|:-:|--:|--:|--:|--:|--:|--:|--:|"]
        b = rd[0][0]["before"]
        rows.append(f"| nothing (the base flagship) | – | – | 0 | 0 | {b['accuracy_real']:.0%} | {b['accuracy_swapped']:.0%} | {b['accuracy_madeup']:.0%} | "
                    f"{b['copy_probe']:.0%} | {b['heldout_loss']:.3f} |")
        for r, how, names, drill in rd:
            a = r["after"]
            q = r["steps"] // (1 + bool(r.get("replay")) + bool(r.get("copy")) + bool(r.get("story")))
            rows.append(f"| {how} | {names} | {drill} | {q:,} | {r['trainable'] / 1e6:.2f} million | {a['accuracy_real']:.0%} | "
                        f"{a['accuracy_swapped']:.0%} | {a['accuracy_madeup']:.0%} | {a['copy_probe']:.0%} | {a['heldout_loss']:.3f} |")
        fill(md, "READ_TABLE", "\n".join(rows) + "\n\nThe same 127 held-out passages each time, with the speaker's name as written, swapped for another "
             "book's speaker, or made up (random letters). Right = the exact name. Copy probe: the share of a new name's tokens "
             "(after its first) predicted right in plain text, when the name comes up a second time. Every run except the last starts from the "
             "18,000-step flagship and mixes in ordinary text (replay): as many replay steps as question steps, and as many drill "
             "steps per drill. LoRA used a learning rate of 0.004 unless marked, every weight 0.001.")
    dr = [(k, load(f)) for k, f in (("lists, gentle", "flagship_drilled.json"), ("lists, stronger", "flagship_drilled_strong.json"),
                                    ("stories, gentle", "flagship_drilled_story.json"))]
    dr = [(k, d) for k, d in dr if d]
    if dr:
        rows = ["| drill in pretraining | steps that are drill | peak learning rate | steps | held-out loss | copy probe |", "|---|:-:|--:|--:|--:|--:|"]
        for k, d in dr:
            c0, c1 = d["curve"][0], d["curve"][-1]
            rows.append(f"| {k} | 1 in {d['every']} | {d['peak']:g} | {c1['step']:,} | {c0['heldout_loss']:.3f} → {c1['heldout_loss']:.3f} | "
                        f"{c0['copy_probe']:.0%} → {c1['copy_probe']:.0%} |")
        fill(md, "DRILL_TABLE", "\n".join(rows) + "\n\nEach starts from the 18,000-step flagship and continues on the library. "
             "The stronger run was stopped at 1,000 steps.")
    (ROOT / "docs" / "advanced_data.js").write_text("window.ADV = " + json.dumps(out) + ";\n")
    dd = load("draft_distill.json")
    if dd:
        rows = ["| draft (153 thousand parameters, 3,000 steps) | learns from | held-out loss | same top token as the flagship | sampled guess kept |", "|---|---|--:|--:|--:|"]
        for k, label, src in (("trained_on_text", "the study's draft", "the next token in the text"), ("distilled", "**distilled draft**", "the flagship's odds for every token")):
            r = dd[k]
            rows.append(f"| {label} | {src} | {r['loss']:.3f} | {r['greedy']:.0%} | {r['sampled']:.0%} |")
        fill(md, "DISTILL_TABLE", "\n".join(rows) + "\n\nOn the novels' held-out text. \"Sampled guess kept\" is the average of the sum over tokens of min(p, q): "
             "the chance that speculative sampling keeps a guess.")
    L9 = fl.get("long9")
    if L9 and all(L9.values()):
        rows = ["| model | step 3,000 | step 6,000 | best in 9,000 steps |", "|---|:-:|:-:|:-:|"]
        for k, label in (("attention", "rival: attention in every block"), ("hybrid", "flagship: hybrid")):
            L = L9[k]
            at = lambda s: f"{L['val_loss'][L['val_steps'].index(s)]:.3f}" if s in L["val_steps"] else "–"
            done = "" if L.get("step", 0) >= 9000 else f" (so far, step {L['step']:,})"
            rows.append(f"| {label} | {at(3000)} | {at(6000)} | **{L['best_val']:.3f}**{done} |")
        fill(md, "LONGER9_TABLE", "\n".join(rows) + "\n\nThe learning rate is planned over 9,000 steps here, so step 3,000 is not the same as the 3,000-step runs above.")
    print("filled advanced 9")


# ---- advanced 8: the parallel scan, timed
scan = load("scan_timing.json")
if scan:
    import math
    rows = ["| tokens | steps one after another: loop / doubling / work-efficient | arithmetic, × the loop: doubling / work-efficient | time on one CPU core: loop / doubling / work-efficient |",
            "|--:|:-:|:-:|:-:|"]
    for key, r in scan.items():
        if not key.startswith("layer"):
            continue
        T = int(key.split(", ")[-1].split()[0])
        ks = [2 ** i for i in range(math.ceil(math.log2(T)))]
        n = 2 ** len(ks)
        dbl, ble = sum(3 * (T - k) for k in ks) / (2 * T), (6 * (n - 1) + 2 * n) / (2 * T)
        ms = lambda k: f"{1000 * r[k]:.0f}" if k in r else "–"
        rows.append(f"| {T:,} | {T:,} / {len(ks)} / {2 * len(ks)} | {dbl:.1f} / {ble:.1f} | {ms('loop')} / {ms('scan')} / {ms('blelloch')} ms |")
    whole = {k: r for k, r in scan.items() if not k.startswith("layer")}
    note = "; ".join(f"{k.replace(' (training step)', '')}: " + " / ".join(f"{1000 * r[m]:.0f}" for m in ("loop", "scan", "blelloch") if m in r) + " ms"
                     for k, r in whole.items())
    fill(ADV / "08-other-model-families.md", "SCAN_TABLE", "\n".join(rows) + "\n\nOne recurrence layer of width 64, forward and backward, 16 texts at once (median of 15 runs). "
         f"A whole training step (loop / doubling / work-efficient): {note}.")
    print("filled the scan table")
