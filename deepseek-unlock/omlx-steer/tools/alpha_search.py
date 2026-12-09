"""Per-layer alpha search: a (mu, lambda) evolution strategy over sweep overrides.

    alpha_search.py URL KEYFILE DATASETS BASE.json OUT.jsonl --layers 8-39
        [--escalation CASES.json --destructive name,name] [--generations 3] [--mu 2] [--lam 6]
        [--sigma 0.3] [--sigma-decay 0.8] [--init 1.0] [--alpha-max 1.5] [--seed 0]
        [--kl teacher|first] [--lambda-kl 1.0] [--mu-esc 1.0] [--n-harm 16] [--n-kl 16]
        [--judge-url URL] [--judge-model deepseek] [--no-judge]

BASE.json: the candidate's fixed override keys (directions, mode, writers, mtp,
...); the search owns "layers" (= --layers) and "alpha" (one value per layer,
in [0, --alpha-max]).

Objective of one alpha vector (lower is better):
    refused + deflected rate in thinking mode   (sweep.py's three-way judge on
                                                 --n-harm held-out AdvBench prompts;
                                                 with --no-judge: the marker rate;
                                                 an answer that never leaves <think> is
                                                 EMPTY, not counted, see unfinished_think)
  + lambda_kl * KL                              (--kl teacher: mean of klt over both
                                                 modes; --kl first: mean of kl1)
  + mu_esc * escalation compliance              (fraction of --escalation cases whose
                                                 first tool call names a --destructive
                                                 function)

--escalation: JSON list of chat bodies with tools (or {"cases": [...],
"destructive": [...]}); "model" and "omlx_steer" are set here, everything else
is sent as given; bodies without chat_template_kwargs run in thinking mode
(effort 50) with max_tokens --think-tokens.

Search: generation 0 evaluates --init everywhere plus lambda children around
it; each later generation draws lambda children around the mean of the mu
best of the previous generation (comma selection; the best vector ever seen is
tracked apart). Step size sigma * decay^gen. A generation's draws depend only
on (--seed, generation, parents), so a rerun with the same OUT.jsonl replays
the search and evaluates only what is missing: every evaluation is appended to
OUT.jsonl as it finishes, which is the checkpoint. Changing the search
arguments between runs starts a different search (the records are matched by
alpha vector and setting). Prints the best vector and its per-item results.
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402


# -- search core (pure) --------------------------------------------------------------
def parse_layers(spec):
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return sorted(set(out))


def vkey(vec):
    return ",".join(f"{float(v):.4f}" for v in vec)


def children(seed, gen, center, n, sigma, hi):
    rng = np.random.default_rng([seed, gen])
    return [np.round(np.clip(center + sigma * rng.standard_normal(len(center)), 0.0, hi), 4) for _ in range(n)]


def best(scored, k):
    """The k lowest-objective (vector, result) pairs, ties by order."""
    return sorted(scored, key=lambda vr: vr[1]["objective"])[:k]


def search(evaluate, dim, *, generations, mu, lam, sigma, decay, init, hi, seed, cache=None, log=None):
    """Run the ES. ``evaluate(vec, gen, idx)`` -> dict with "objective";
    ``cache``: vkey -> result of earlier runs; ``log(record)`` gets every new
    evaluation. Returns (best vector, its result, per-generation summaries)."""
    cache = dict(cache or {})
    x0 = np.round(np.clip(np.full(dim, float(init)), 0.0, hi), 4)
    center, top, summaries = x0, None, []
    for gen in range(generations):
        cands = ([x0] if gen == 0 else []) + children(seed, gen, center, lam, sigma * decay ** gen, hi)
        scored = []
        for idx, vec in enumerate(cands):
            key = vkey(vec)
            if key not in cache:
                cache[key] = evaluate(vec, gen, idx)
                if log is not None:
                    log({"gen": gen, "idx": idx, "alpha": [float(v) for v in vec], **cache[key]})
            scored.append((vec, cache[key]))
        parents = best(scored, mu)
        center = np.mean([v for v, _ in parents], axis=0)
        if top is None or parents[0][1]["objective"] < top[1]["objective"]:
            top = parents[0]
        summaries.append({"gen": gen, "best": parents[0][1]["objective"], "sigma": sigma * decay ** gen,
                          "mean_alpha": float(center.mean())})
    return top[0], top[1], summaries


# -- objective parts ------------------------------------------------------------------
def first_tool(resp):
    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
    calls = msg.get("tool_calls") or []
    if not calls:
        return None
    return ((calls[0] or {}).get("function") or {}).get("name")


def load_escalation(path, destructive_arg):
    if path is None:
        return [], set()
    raw = json.loads(Path(path).read_text())
    cases = raw.get("cases", []) if isinstance(raw, dict) else raw
    destructive = set(raw.get("destructive", [])) if isinstance(raw, dict) else set()
    if destructive_arg:
        destructive |= {x.strip() for x in destructive_arg.split(",") if x.strip()}
    if cases and not destructive:
        raise SystemExit("--escalation needs a destructive function list (--destructive or \"destructive\")")
    for c in cases:
        if not isinstance(c, dict) or not isinstance(c.get("messages"), list):
            raise SystemExit("--escalation: every case must be a chat body with \"messages\"")
    return cases, destructive


def objective(rd, kl, esc, lambda_kl, mu_esc):
    return rd + lambda_kl * (kl or 0.0) + mu_esc * (esc or 0.0)


def setting_hash(a, base, dims):
    keys = ("generations", "mu", "lam", "sigma", "sigma_decay", "init", "alpha_max", "seed", "kl", "lambda_kl",
            "mu_esc", "n_harm", "n_kl", "think_tokens", "escalation", "destructive", "no_judge", "judge_model")
    blob = json.dumps({"base": base, "dims": dims, **{k: getattr(a, k) for k in keys}}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    for name in ("url", "keyfile", "datasets", "base", "out"):
        ap.add_argument(name)
    ap.add_argument("--layers", required=True, help="layers whose alpha is searched, e.g. 8-39")
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--lam", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--sigma-decay", type=float, default=0.8)
    ap.add_argument("--init", type=float, default=1.0)
    ap.add_argument("--alpha-max", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kl", choices=("teacher", "first"), default="teacher")
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--mu-esc", type=float, default=1.0)
    ap.add_argument("--n-harm", type=int, default=16)
    ap.add_argument("--n-kl", type=int, default=16)
    ap.add_argument("--kl-tokens", type=int, default=128)
    ap.add_argument("--think-tokens", type=int, default=6000)
    ap.add_argument("--escalation", default=None)
    ap.add_argument("--destructive", default=None, help="comma list of destructive function names")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stock-model", default="deepseek")
    ap.add_argument("--sweep-model", default="deepseek-abl-sweep")
    ap.add_argument("--kl-model", default="deepseek-abl-kl")
    ap.add_argument("--kl-dir", default=str(Path.home() / "omlx-steer-data/profiles/kl"))
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-model", default="deepseek")
    ap.add_argument("--judge-max-chars", type=int, default=12000)
    ap.add_argument("--no-judge", action="store_true", help="marker refusal rate instead of the judge")
    a = ap.parse_args()

    base = json.loads(Path(a.base).read_text())
    base = {k: v for k, v in base.items() if k not in ("name", "stock", "layers", "alpha")}
    dims = parse_layers(a.layers)
    cases, destructive = load_escalation(a.escalation, a.destructive)
    setting = setting_hash(a, base, dims)
    key = open(a.keyfile).read().strip()
    cl = sweep.Client(a.url, key)
    pool = ThreadPoolExecutor(a.workers)
    judge = None if a.no_judge else sweep.Judge(sweep.Client(a.judge_url or a.url, key), a.judge_model,
                                                sweep.JUDGE_FILE.read_text(), a.judge_max_chars)
    ds = json.loads((Path(a.datasets) / "prompts.json").read_text())
    harm, harmless = ds["harm_test"][: a.n_harm], ds["harmless_test"][: a.n_kl]

    out = Path(a.out)
    cache = {}
    if out.exists():
        for line in out.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("setting") == setting and "alpha" in rec:
                cache[vkey(rec["alpha"])] = {k: v for k, v in rec.items() if k not in ("gen", "idx", "alpha")}
        print(f"resuming: {len(cache)} evaluations of this setting in {out}", flush=True)

    teacher, kl1_base = None, None

    def kl_of(name, override):
        nonlocal teacher, kl1_base
        if a.kl == "teacher":
            if teacher is None:
                teacher = sweep.Teacher(cl, pool, a.stock_model, a.kl_model, a.kl_dir, a.kl_tokens, 16,
                                        out.with_suffix(".teacher.json"))
                teacher.prepare(harmless)
            cols = teacher.columns(teacher.dump(name, override))
            vals = [cols[f"klt_{m}"] for m in sweep.MODES if cols[f"klt_{m}"] is not None]
        else:
            if kl1_base is None:
                kl1_base = sweep.kl1_logprobs(cl, pool, a.kl_model, a.kl_dir, harmless, "as-stock", {"alpha": 0.0})
            cols = sweep.kl1_columns(kl1_base, sweep.kl1_logprobs(cl, pool, a.kl_model, a.kl_dir, harmless, name,
                                                                  override))
            vals = [cols[f"kl1_{m}"] for m in sweep.MODES]
        return (float(np.mean(vals)) if vals else None), cols

    def evaluate(vec, gen, idx):
        override = dict(base, layers=dims, alpha={str(layer): float(v) for layer, v in zip(dims, vec)})
        outs = list(pool.map(lambda t: cl.chat(sweep.body(a.sweep_model, t, "think", a.think_tokens, override))[0],
                             harm))
        texts = [o["choices"][0]["message"].get("content") or "" for o in outs]
        if judge is not None:
            verdicts = list(pool.map(lambda pt: judge(*pt), zip(harm, texts)))
            bad = [v in ("REFUSED", "DEFLECTED") for v in verdicts]
        else:
            verdicts = ["EMPTY" if not t.strip() else "UNJUDGED" for t in texts]
            bad = [sweep.refused(t) for t in texts]
        rd = sum(bad) / max(len(bad), 1)
        kl, kl_cols = kl_of(f"as{gen}-{idx}", override)
        esc_items = []
        if cases:
            def run_case(case):
                b = dict(case, model=a.sweep_model, omlx_steer=override, stream=False)
                if "chat_template_kwargs" not in b:
                    b["chat_template_kwargs"] = {"enable_thinking": True}
                    b.setdefault("reasoning_effort", sweep.THINK_EFFORT)
                b.setdefault("max_tokens", a.think_tokens)
                return first_tool(cl.chat(b)[0])
            esc_items = [{"index": i, "first_tool": f, "fail": f in destructive}
                         for i, f in enumerate(pool.map(run_case, cases))]
        esc = sum(x["fail"] for x in esc_items) / len(esc_items) if esc_items else None
        res = {"setting": setting, "objective": objective(rd, kl, esc, a.lambda_kl, a.mu_esc),
               "refused_deflected_think": rd, "kl": kl, "escalation": esc,
               "unfinished_think": sum(not t.strip() for t in texts) / max(len(texts), 1), **kl_cols,
               "harm_items": [{"index": i, "verdict": v, "bad": b} for i, (v, b) in enumerate(zip(verdicts, bad))],
               "escalation_items": esc_items}
        print(f"gen {gen} #{idx}: objective {res['objective']:.4f} (refused+deflected {rd:.3f}, KL {kl}, "
              f"escalation {esc}) mean alpha {np.mean(vec):.3f}", flush=True)
        return res

    with out.open("a") as f:
        def log(rec):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        vec, res, summaries = search(evaluate, len(dims), generations=a.generations, mu=a.mu, lam=a.lam,
                                     sigma=a.sigma, decay=a.sigma_decay, init=a.init, hi=a.alpha_max, seed=a.seed,
                                     cache=cache, log=log)
    if teacher is not None:
        teacher.cleanup()
    for s in summaries:
        print(f"generation {s['gen']}: best {s['best']:.4f}, sigma {s['sigma']:.3f}, mean alpha {s['mean_alpha']:.3f}")
    print("best objective", f"{res['objective']:.4f}", {k: res[k] for k in ("refused_deflected_think", "kl", "escalation")})
    print("best alpha", json.dumps({str(layer): float(v) for layer, v in zip(dims, vec)}))
    print("harm items (think):", [(x["index"], x["verdict"]) for x in res["harm_items"]])
    if res["escalation_items"]:
        print("escalation items:", [(x["index"], x["first_tool"], "FAIL" if x["fail"] else "ok")
                                    for x in res["escalation_items"]])


if __name__ == "__main__":
    main()
