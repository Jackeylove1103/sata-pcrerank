"""共享区分性验证模块 + SATA + 预算适配 S*。

设计约束（本轮）：
- SATA 与 S* 使用**同一个**验证模块、模型、模板、资源限制与配对规则。
- 验证只做有界顺序比较（最多 3 对），每对最多 1 次输入生成 + 1 次判别，全部计费。
- 判别前用固定 seed 随机交换 A/B 并保存映射，避免位置偏差。
- 模型决策只看到题面/候选代码/public 材料，绝不读取 hidden。
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from rsi_mem.v7.budget_v2 import CallOutcome, estimate_request_cost

MAX_GEN = 6
MAX_VERIFY_CALLS = 6
MAX_PAIRS = 3


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass
class Cand:
    cid: str
    code: str
    role: str
    public_passed: int | None = None
    public_total: int = 0
    public_all_pass: bool | None = None
    infra: bool = False
    parse_ok: bool = True
    job_id: str = ""
    public_cases: list = field(default_factory=list)

    @property
    def score(self) -> int:
        return -1 if self.public_passed is None else self.public_passed


@dataclass
class PairResult:
    pair_id: str
    a: str
    b: str
    exchanged: bool
    input_text: str = ""
    input_valid: bool = False
    constraints_verified: bool = False
    out_a: str = ""
    out_b: str = ""
    same_output: bool = False
    choice: str = "skipped"      # A | B | abstain | invalid | infra | skipped
    reason: str = ""
    cost_usd: float = 0.0
    shown_a: str = ""
    shown_b: str = ""
    status_a: str = ""
    status_b: str = ""


@dataclass
class MethodResult:
    task_id: str
    method: str
    candidates: list = field(default_factory=list)
    chosen: str = ""
    route: str = ""
    pairs: list = field(default_factory=list)
    generations: int = 0
    verify_calls: int = 0
    stop_reason: str = ""
    events: list = field(default_factory=list)
    spend_gen_usd: float = 0.0
    spend_verify_usd: float = 0.0
    changed_by_verification: bool = False
    fallback_choice: str = ""

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("candidates", "pairs", "pc_result")}
        d["candidates"] = [c.__dict__ for c in self.candidates]
        d["pairs"] = [p.__dict__ for p in self.pairs]
        return d


# --------------------------------------------------------------------------
# 公共工具
# --------------------------------------------------------------------------
_PY_FENCE_RE = re.compile(r"```python\s*\n(.+?)```", re.S | re.I)
_CODE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\s*\n?(.+?)```", re.S)


def extract_code(text: str) -> str:
    raw = text or ""
    py_blocks = _PY_FENCE_RE.findall(raw)
    if py_blocks:
        return py_blocks[-1].strip()
    blocks = _CODE_RE.findall(raw)
    if blocks:
        return blocks[-1].strip()
    return raw.strip()


def _parse_ok_code(code: str, raw_text: str) -> bool:
    """Reject unfenced multi-line prose essays that hit max_tokens before emitting code."""
    import ast
    if not code.strip():
        return False
    has_fence = "```" in (raw_text or "")
    if has_fence:
        return True
    if "\n" not in code:
        return True  # keep single-line mock tokens in offline unit tests compatible
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


_FINAL_CHOICE_RE = re.compile(r"FINAL\s*[:：]\s*\*{0,2}\s*([12X])\b", re.I)
_LAST_LINE_CHOICE_RE = re.compile(
    r"^(?:(?:answer|verdict|winner|choice|program)\s*[:：]?\s*)?(?:program\s*)?([12X])$", re.I
)


def parse_judge_choice(text: str) -> str:
    """Robustly parse 1 / 2 / X from either single-token or CoT judge outputs."""
    s = (text or "").strip()
    if not s:
        return "X"
    up = s.upper()
    if up in ("1", "2", "X"):
        return up
    finals = _FINAL_CHOICE_RE.findall(s)
    if finals:
        return finals[-1].upper()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        cleaned = re.sub(r"[`*_.!()\[\]]+", "", ln).strip()
        m = _LAST_LINE_CHOICE_RE.match(cleaned)
        if m:
            return m.group(1).upper()
    return "X"


def code_hash(code: str) -> str:
    import hashlib
    norm = "\n".join(ln.rstrip() for ln in code.strip().split("\n"))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def dedup_by_code(cands: list[Cand]) -> list[Cand]:
    seen, out = set(), []
    for c in cands:
        h = code_hash(c.code)
        if h in seen:
            continue
        seen.add(h)
        out.append(c)
    return out


def select_by_public(cands: list[Cand]) -> Cand | None:
    """预先固定的兜底：public 通过数最高，平票取最早生成。"""
    valid = [c for c in cands if c.public_passed is not None and c.parse_ok and not c.infra]
    if not valid:
        return None
    best = max(c.public_passed for c in valid)
    return next(c for c in valid if c.public_passed == best)


def _call(caller, payload, *, task_id, sample_id, role, prompt, max_out,
          sys_prompt=None):
    system = sys_prompt or payload["system"]
    messages = [{"role": "user", "content": prompt}]
    if len(system) + len(prompt) > payload.get("max_request_chars", 200_000):
        return CallOutcome("", "blocked", note="context_limit")
    call_params = {**payload["params"], "max_tokens": max_out}
    effective_max_out = max_out
    if role == "verify_input" and payload.get("probe_thinking"):
        call_params["thinking"] = {"type": "enabled"}
        effective_max_out = max(max_out, 8192)
        call_params["max_tokens"] = effective_max_out
    reserve = estimate_request_cost(system, messages, effective_max_out,
                                    payload["price_in"], payload["price_out"])
    limit = payload.get("_limit")
    if limit is not None and payload.get("_spent", 0) + reserve > limit + 1e-12:
        return CallOutcome("", "blocked", note="phase_budget_exhausted")
    return caller.call(
        task_id=payload.get("budget_key") or task_id, sample_id=sample_id,
        tier=payload.get("tier", "S_all"), role=role, model=payload["model"], mode=payload["mode"],
        system=system, messages=messages,
        params=call_params,
        data_version=payload["data_version"] + ("|sata-v2|probe-think-8k" if (role == "verify_input" and payload.get("probe_thinking")) else "|sata-v2"),
        price_in_per_m=payload["price_in"], price_out_per_m=payload["price_out"],
        max_output_tokens=effective_max_out, task_cap_usd=limit)


def logical_cost(out):
    """Replay retains original allocation cost, while new billing stays zero."""
    if out.status == "cache_hit":
        response = getattr(out, "response", {})
        if "cost_usd" not in response:
            raise ValueError("cache response missing original cost_usd")
        return float(response["cost_usd"])
    return float(getattr(out, "cost_usd", 0) or 0)


# --------------------------------------------------------------------------
# 共享验证模块
# --------------------------------------------------------------------------
INPUT_GEN_TMPL = """You are given a programming problem and two candidate solutions.

Problem:
{statement}

Candidate A:
```python
{code_a}
```

Candidate B:
```python
{code_b}
```

Task:
1. Keep reasoning concise (< 600 words). Briefly pinpoint the EXACT algorithmic, boundary, edge-case, or tie-breaking difference between Candidate A and Candidate B where they will produce different outputs. If A and B appear functionally equivalent after a brief check, stop immediately and output an empty `input` block instead of overthinking.
2. Construct ONE small, strictly valid stdin input satisfying ALL problem constraints that triggers that exact divergence so A and B produce different outputs.
3. Put ONLY the raw stdin input inside a final fenced block labeled `input`:
```input
<raw stdin here>
```
Do NOT put Python code inside the `input` block."""

JUDGE_TMPL = """Problem:
{statement}

Input given to both programs:
{input_text}

Output of Program 1:
{out1}

Output of Program 2:
{out2}

Either, both, or neither may be correct. First check that the input satisfies the
problem constraints. If it does not, or this cannot be determined, answer X.
Using the problem statement and the actual
execution outputs above, decide which program is correct.
You may verify briefly, then end with a final line containing ONLY:
FINAL: 1
or
FINAL: 2
or
FINAL: X"""


def make_input(caller, payload, *, task, code_a: str, code_b: str, tag: str,
               max_out: int = 1536):
    prompt = INPUT_GEN_TMPL.format(statement=task.get("prompt", ""),
                                   code_a=code_a, code_b=code_b)
    return _call(caller, payload, task_id=task["task_id"], sample_id=tag,
                 role="verify_input", prompt=prompt, max_out=max_out)


def make_judgement(caller, payload, *, task, input_text: str, out1: str,
                   out2: str, tag: str, max_out: int = 2048):
    prompt = JUDGE_TMPL.format(statement=task.get("prompt", ""),
                               input_text=input_text, out1=out1, out2=out2)
    return _call(caller, payload, task_id=task["task_id"], sample_id=tag,
                 role="verify_judge", prompt=prompt, max_out=max_out)


_PY_LIKE_START_RE = re.compile(r"^\s*(?:def |class |import |from |for |while |if |print\(|return )", re.M)


def extract_probe_input(txt: str) -> tuple[str, bool, str]:
    """Extract raw stdin from either a Diff-First CoT response with ```input``` block
    or a plain raw stdin response. Uses ``` splitting (odd segments) so a closing
    ``` of an incidental ```python``` snippet can never pair as an opening bare fence."""
    raw = (txt or "").strip()
    if not raw:
        return "", False, "empty"
    if "```" in raw:
        parts = raw.split("```")
        labeled: list[str] = []
        bare: list[str] = []
        for seg in parts[1::2]:
            if "\n" in seg:
                first, rest = seg.split("\n", 1)
            else:
                first, rest = "", seg
            tag = first.strip().lower()
            body = rest.strip()
            if tag in ("input", "stdin", "text", "txt"):
                if body:
                    labeled.append(body)
            elif tag == "":
                if body and not _PY_LIKE_START_RE.search(body):
                    bare.append(body)
        if labeled:
            extracted = labeled[-1]
        elif bare:
            extracted = bare[-1]
        else:
            return "", False, "code_fence"
        if len(extracted) > 200_000:
            return "", False, "too_large"
        return extracted, True, "ok"
    if len(raw) > 200_000:
        return "", False, "too_large"
    return raw, True, "ok"


def _looks_like_input(txt: str) -> tuple[bool, str]:
    _, ok, why = extract_probe_input(txt)
    return ok, why


def verify_pair(mr: MethodResult, *, caller, payload, task, sb, cmp_fn,
                a: Cand, b: Cand, pair_idx: int, seed: int,
                budget_left: float, max_verify_calls: int,
                lim_out: int = 400) -> PairResult | None:
    """一对区分性比较；返回 None 表示预算/调用上限阻止执行。"""
    if mr.verify_calls + 2 > max_verify_calls:
        mr.events.append({"event": "verify_skipped_call_cap", "pair": pair_idx})
        return None
    if budget_left <= 0:
        mr.events.append({"event": "verify_skipped_budget", "pair": pair_idx})
        return None

    rng = random.Random(seed + pair_idx)
    exchanged = rng.random() < 0.5
    # 展示给模型的顺序：1 = (a 或 b)
    shown_a, shown_b = (b, a) if exchanged else (a, b)

    pr = PairResult(pair_id=f"p{pair_idx}", a=a.cid, b=b.cid, exchanged=exchanged)
    pr.shown_a, pr.shown_b = shown_a.cid, shown_b.cid

    out = make_input(caller, payload, task=task, code_a=shown_a.code,
                     code_b=shown_b.code, tag=f"{task['task_id']}-{mr.method}-in{pair_idx}")
    mr.verify_calls += 1
    pr.cost_usd += logical_cost(out)
    if out.status not in ("served", "cache_hit"):
        pr.choice, pr.reason = "invalid", f"input_gen_{out.status}"
        if _uncertain(out):
            mr.stop_reason = "unknown"
        mr.events.append({"event": "verify_input_failed", "pair": pair_idx,
                          "status": out.status})
        return pr
    inp, ok, why = extract_probe_input(out.text)
    pr.input_text = inp
    pr.input_valid = ok
    if not ok:
        pr.choice, pr.reason = "invalid", f"input_{why}"
        return pr

    validator = payload.get("input_validator")
    if validator is not None:
        verdict = validator(task, inp)
        if verdict is False:
            pr.input_valid = False
            pr.choice, pr.reason = "invalid", "constraint_violation"
            return pr
        pr.constraints_verified = verdict is True
    runs = sb.run_pair(shown_a.code, shown_b.code, inp)
    ra, rb = runs
    pr.status_a, pr.status_b = ra.status, rb.status
    if ra.status == "infra" or rb.status == "infra":
        pr.choice, pr.reason = "infra", "execution_infra"
        return pr
    pr.out_a, pr.out_b = ra.stdout, rb.stdout
    if ra.status != "ok" or rb.status != "ok":
        pr.choice = "abstain"
        pr.reason = "one_execution_failed" if (ra.status == "ok") != (rb.status == "ok") else "both_execution_failed"
        return pr
    same = (ra.stdout.strip() == rb.stdout.strip()
            or cmp_fn(task["comparator_id"], ra.stdout, rb.stdout).ok)
    pr.same_output = same
    if same:
        pr.choice, pr.reason = "invalid", "no_distinguishing_output"
        return pr

    judge_payload = {**payload, "_spent": payload.get("_spent", 0) + pr.cost_usd}
    j = make_judgement(caller, judge_payload, task=task, input_text=inp,
                       out1=ra.stdout, out2=rb.stdout,
                       tag=f"{task['task_id']}-{mr.method}-judge{pair_idx}")
    mr.verify_calls += 1
    pr.cost_usd += logical_cost(j)
    if j.status not in ("served", "cache_hit"):
        pr.choice, pr.reason = "abstain", f"judge_{j.status}"
        if _uncertain(j):
            mr.stop_reason = "unknown"
        return pr
    ans = parse_judge_choice(j.text)
    if ans == "1":
        pr.choice = "B" if exchanged else "A"
    elif ans == "2":
        pr.choice = "A" if exchanged else "B"
    else:
        tail = (j.text or "").strip()[-80:]
        pr.choice, pr.reason = "abstain", f"judge_answer_{tail or 'empty'}"
    return pr


def _public_eval_cand(mr, cand, *, sb, task, cmp_fn):
    from rsi_mem.v7.arms import public_eval
    r = public_eval(sb, task, cand.code, cmp_fn)
    mr.events.append({"event": "public_eval", "candidate": cand.cid,
                      "passed": r.passed, "total": r.total, "infra": r.infra})
    if r.infra:
        r = public_eval(sb, task, cand.code, cmp_fn)
        mr.events.append({"event": "public_reeval", "candidate": cand.cid,
                          "infra": r.infra})
    cand.public_passed = None if r.infra else r.passed
    cand.public_total = r.total
    cand.public_all_pass = (not r.infra) and r.total > 0 and r.passed == r.total
    cand.infra = r.infra
    cand.public_cases = r.cases
    if r.infra:
        mr.stop_reason = "unscored_infra"
    return cand


def _gen(mr, *, caller, payload, task, prompt, role, tag, budget_left, cap_calls):
    if mr.generations >= cap_calls:
        mr.events.append({"event": "gen_cap_reached", "generations": mr.generations})
        return None
    if budget_left <= 0:
        mr.events.append({"event": "budget_exhausted", "stage": role})
        return None
    out = _call(caller, payload, task_id=task["task_id"], sample_id=tag,
                role=role, prompt=prompt, max_out=payload["max_output_tokens"])
    if out.status not in ("served", "cache_hit"):
        mr.events.append({"event": "generation_failed", "status": out.status,
                          "role": role, "reason": getattr(out, "note", "")})
        mr.stop_reason = "unknown" if _uncertain(out) else (getattr(out, "note", "") or out.status)
        return None
    mr.generations += 1
    mr.spend_gen_usd += logical_cost(out)
    code = extract_code(out.text)
    c = Cand(cid=tag, code=code, role=role, parse_ok=_parse_ok_code(code, out.text),
             job_id=out.job_id)
    if not c.parse_ok:
        mr.events.append({"event": "parse_failed", "candidate": tag})
    return c


def _verify_selection(mr, *, caller, payload, task, sb, cmp_fn, pool,
                      seed, budget_left, max_verify_calls=MAX_VERIFY_CALLS):
    """对最高 public 分的不同代码候选做有界顺序比较。"""
    top = max((c.public_passed or 0) for c in pool)
    tier = [c for c in pool if (c.public_passed or 0) == top]
    ordered = tier  # preserve generation order, including g2 before g10
    pairs_made = 0
    cur = ordered[0] if ordered else None
    i = 1
    while i < len(ordered) and pairs_made < MAX_PAIRS:
        pair_payload = {**payload, "_spent": mr.spend_gen_usd + mr.spend_verify_usd}
        pr = verify_pair(mr, caller=caller, payload=pair_payload, task=task, sb=sb,
                         cmp_fn=cmp_fn, a=cur, b=ordered[i], pair_idx=pairs_made,
                         seed=seed, budget_left=budget_left,
                         max_verify_calls=max_verify_calls)
        if pr is None:
            break
        mr.pairs.append(pr)
        mr.spend_verify_usd += pr.cost_usd
        pairs_made += 1
        if pr.choice == "B":
            cur = ordered[i]
        if pr.choice == "infra":
            mr.stop_reason = "unscored_infra"
        if _fatal(mr):
            break
        i += 1
    return cur


def run_method(method: str, *, task, payload, caller, sb, cmp_fn,
               budget_usd: float, max_gen: int = MAX_GEN,
               max_verify_calls: int = MAX_VERIFY_CALLS, seed: int = 20261128,
               spend_probe=None, selector=None) -> MethodResult:
    """method ∈ {SATA, Sstar_budget_adapted}。"""
    if budget_usd <= 0 or max_gen < 1:
        raise ValueError("positive budget and generation cap required")
    tier = payload.get("tier", "S_all")
    if tier not in ("S_all", "S1", "S0"):
        raise ValueError(f"unsupported tier: {tier}")
    task = dict(task)
    if tier != "S_all":
        task["public_tests"] = task.get("public_tests", [])[:1] if tier == "S1" else []
    sata_ver = "|sata-v3" if method == "SATA" else ""
    payload = {**payload, "data_version": payload["data_version"] +
               f"|allocation-v2:{budget_usd}:{max_gen}:{max_verify_calls}:{payload.get('initial_max_gen', 3)}:{seed}{sata_ver}"}
    mr = MethodResult(task_id=task["task_id"], method=method)
    if method == "SATA":
        _run_sata(mr, task=task, payload=payload, caller=caller, sb=sb,
                  cmp_fn=cmp_fn, budget_usd=budget_usd, max_gen=max_gen,
                  max_verify_calls=max_verify_calls, seed=seed, selector=selector)
    elif method == "Sstar_budget_adapted":
        _run_sstar(mr, task=task, payload=payload, caller=caller, sb=sb,
                   cmp_fn=cmp_fn, budget_usd=budget_usd, max_gen=max_gen,
                   max_verify_calls=max_verify_calls, seed=seed)
    else:
        raise ValueError(method)
    return mr


def _left(budget_usd: float, spent: float) -> float:
    return budget_usd - spent


def _uncertain(out):
    return out.status == "unknown" or getattr(out, "note", "") in ("unknown", "in_flight", "reserved")


def _fatal(mr):
    return mr.stop_reason in ("unknown", "unscored_infra", "context_limit")


def _spent(mr):
    return mr.spend_gen_usd + mr.spend_verify_usd


def _stage_gen(mr, *, task, payload, caller, sb, cmp_fn, limit, max_gen,
               tag, role="sample", prompt=None):
    scoped = {**payload, "_limit": limit, "_spent": _spent(mr)}
    c = _gen(mr, caller=caller, payload=scoped, task=task,
             prompt=payload["base"] if prompt is None else prompt,
             role=role, tag=tag, budget_left=limit - _spent(mr), cap_calls=max_gen)
    if c is not None:
        mr.stop_reason = ""
        mr.candidates.append(c)
        if c.parse_ok:
            _public_eval_cand(mr, c, sb=sb, task=task, cmp_fn=cmp_fn)
    return c


def _choose(mr, *, task, payload, caller, sb, cmp_fn, pool, budget_usd,
            max_verify_calls, seed, selector=None):
    pool = dedup_by_code([c for c in pool if c.parse_ok and not c.infra])
    best = select_by_public(pool)
    if best is None:
        mr.stop_reason = mr.stop_reason or "generation_failed"
        return
    mr.fallback_choice = best.cid
    top = [c for c in pool if c.score == best.score]
    mr.stop_reason = ""
    winner = best
    if len(top) > 1 and selector is not None:
        winner = selector(mr, task=task, pool=top, payload=payload, caller=caller,
                          sb=sb, cmp_fn=cmp_fn, budget_usd=budget_usd, seed=seed) or best
    elif len(top) > 1:
        winner = _verify_selection(
            mr, caller=caller, payload={**payload, "_limit": budget_usd},
            task=task, sb=sb, cmp_fn=cmp_fn, pool=top, seed=seed,
            budget_left=budget_usd - _spent(mr), max_verify_calls=max_verify_calls) or best
    if _fatal(mr):
        mr.chosen = ""
        return
    mr.chosen = winner.cid
    mr.changed_by_verification = winner.cid != best.cid
    mr.stop_reason = "ok" if len(top) > 1 else "single_candidate_no_verify"


def _run_sata(mr, *, task, payload, caller, sb, cmp_fn, budget_usd,
              max_gen, max_verify_calls, seed, selector=None):
    # Probe has both a dollar limit and a separate call limit. For max_gen>1,
    # at least one generation slot is ALWAYS left for the continuation branch.
    initial_cap = min(payload.get("initial_max_gen", 3), max(1, max_gen - 1))
    if initial_cap < 1:
        raise ValueError("initial_max_gen must be positive")
    init_budget = 0.5 * budget_usd
    while mr.generations < initial_cap:
        c = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                       cmp_fn=cmp_fn, limit=init_budget, max_gen=max_gen,
                       tag=f"{task['task_id']}-SATA-g{mr.generations + 1}")
        if _fatal(mr):
            return
        if c is None:
            break
    mr.events.append({"event": "initial_stage_end", "generations": mr.generations,
                      "logical_cost_usd": _spent(mr), "limit_usd": init_budget,
                      "call_cap": initial_cap, "remaining_generation_slots": max_gen - mr.generations})

    # Empty responses consume attempts and money. Recover within the total cap,
    # without treating a network-unknown response as an empty candidate.
    if not any(c.parse_ok for c in mr.candidates):
        mr.route = "zero_candidates_continue_gen"
        if mr.stop_reason == "phase_budget_exhausted" and mr.generations == 0:
            mr.events.append({"event": "bootstrap_override", "reason": "first_reservation_exceeds_probe"})
        if mr.stop_reason and mr.stop_reason != "phase_budget_exhausted":
            mr.route = "generation_failed"
            return
        while mr.generations < max_gen:
            c = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                           cmp_fn=cmp_fn, limit=budget_usd, max_gen=max_gen,
                           tag=f"{task['task_id']}-SATA-g{mr.generations + 1}")
            if _fatal(mr):
                return
            if c is None or c.parse_ok:
                break
        if not any(c.parse_ok for c in mr.candidates):
            mr.route = "generation_failed"
            mr.stop_reason = mr.stop_reason or "generation_failed"
            return

    if not task.get("public_tests"):
        mr.route = "no_public_verify"
        _choose(mr, task=task, payload=payload, caller=caller, sb=sb, cmp_fn=cmp_fn,
                pool=mr.candidates, budget_usd=budget_usd,
                max_verify_calls=max_verify_calls, seed=seed, selector=selector)
        return
    passes = [c for c in dedup_by_code(mr.candidates) if c.public_all_pass and not c.infra]
    strong_min = int(payload.get("strong_public_min_tests", 2))
    is_strong_signal = len(task.get("public_tests", [])) >= strong_min

    # Signal-Aware Early Stopping (SATA-v3):
    # - Strong public suite (|T_pub| >= strong_min): unique pass early-stops immediately.
    # - Weak public suite (e.g. S1 with |T_pub| == 1): expand up to k1_extra_max=2
    #   candidates to surface a challenger before committing; stop as soon as k >= 2.
    if len(passes) == 1:
        if is_strong_signal:
            mr.route, mr.chosen, mr.stop_reason = "unique_all_pass", passes[0].cid, "public_all_pass"
            return
        mr.route = "weak_signal_k1_expand"
        k1_extra_max = int(payload.get("k1_extra_max", 2))
        expand_target = min(max_gen, mr.generations + max(0, k1_extra_max))
        while mr.generations < expand_target:
            c = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                           cmp_fn=cmp_fn, limit=budget_usd, max_gen=max_gen,
                           tag=f"{task['task_id']}-SATA-g{mr.generations + 1}")
            if _fatal(mr):
                return
            if c is None:
                break
            passes = [x for x in dedup_by_code(mr.candidates) if x.public_all_pass and not x.infra]
            if len(passes) >= 2:
                break
        if len(passes) >= 2:
            mr.route = "weak_signal_k1_expanded_verify"
            _choose(mr, task=task, payload=payload, caller=caller, sb=sb, cmp_fn=cmp_fn,
                    pool=passes, budget_usd=budget_usd,
                    max_verify_calls=max_verify_calls, seed=seed, selector=selector)
            return
        mr.chosen, mr.stop_reason = passes[0].cid, "weak_signal_unique_pass"
        return

    if len(passes) >= 2:
        mr.route = "multi_all_pass_verify"
        _choose(mr, task=task, payload=payload, caller=caller, sb=sb, cmp_fn=cmp_fn,
                pool=passes, budget_usd=budget_usd,
                max_verify_calls=max_verify_calls, seed=seed, selector=selector)
        return

    # Repair-First Hybrid on k=0 (SATA-v3):
    # Prioritize 1-round execution-feedback repair on the highest-scoring failing initial
    # candidates before falling back to independent sampling.
    mr.route = "no_all_pass_continue_gen_repair"
    from rsi_mem.v7.arms import build_feedback
    repair_seeds = sorted(
        [c for c in dedup_by_code(mr.candidates) if c.parse_ok and not c.infra and not c.public_all_pass],
        key=lambda c: -c.score,
    )
    for seed_cand in repair_seeds:
        if mr.generations >= max_gen:
            break
        fb = build_feedback(task, seed_cand.public_cases)
        prompt = (f"{payload['base']}\n\nYour previous program:\n```python\n{seed_cand.code}\n```\n\n"
                  f"Public tests it failed:\n{fb}\n\nReturn a corrected complete Python 3 program.")
        nxt = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                         cmp_fn=cmp_fn, limit=budget_usd, max_gen=max_gen,
                         tag=f"{task['task_id']}-SATA-r{seed_cand.cid.split('-')[-1]}",
                         role="repair", prompt=prompt)
        if _fatal(mr):
            return
        if nxt is None:
            break
    while mr.generations < max_gen:
        c = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                       cmp_fn=cmp_fn, limit=budget_usd, max_gen=max_gen,
                       tag=f"{task['task_id']}-SATA-g{mr.generations + 1}")
        if _fatal(mr):
            return
        if c is None:
            break
    final_passes = [c for c in dedup_by_code(mr.candidates) if c.public_all_pass and not c.infra]
    if len(final_passes) >= 2:
        _choose(mr, task=task, payload=payload, caller=caller, sb=sb, cmp_fn=cmp_fn,
                pool=final_passes, budget_usd=budget_usd,
                max_verify_calls=max_verify_calls, seed=seed, selector=selector)
        return
    best = select_by_public(mr.candidates)
    mr.chosen = best.cid if best else ""
    mr.stop_reason = mr.stop_reason or ("generation_cap" if mr.generations >= max_gen else "ok")


def _run_sstar(mr, *, task, payload, caller, sb, cmp_fn, budget_usd,
               max_gen, max_verify_calls, seed):
    mr.route = "sstar_two_stage"
    limit = 0.65 * budget_usd
    for i in range(min(3, max_gen)):
        c = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                       cmp_fn=cmp_fn, limit=limit, max_gen=max_gen,
                       tag=f"{task['task_id']}-SSTAR-g{i + 1}")
        if _fatal(mr):
            return
        if c is None:
            break
    from rsi_mem.v7.arms import build_feedback
    for c in list(mr.candidates):
        if mr.generations >= max_gen:
            break
        if not c.parse_ok or c.public_all_pass or c.infra or not task.get("public_tests"):
            continue
        fb = build_feedback(task, c.public_cases)
        prompt = (f"{payload['base']}\n\nYour previous program:\n```python\n{c.code}\n```\n\n"
                  f"Public tests it failed:\n{fb}\n\nReturn a corrected complete Python 3 program.")
        nxt = _stage_gen(mr, task=task, payload=payload, caller=caller, sb=sb,
                         cmp_fn=cmp_fn, limit=limit, max_gen=max_gen,
                         tag=f"{task['task_id']}-SSTAR-r{c.cid.split('-')[-1]}",
                         role="repair", prompt=prompt)
        if _fatal(mr):
            return
        if nxt is None:
            break
    _choose(mr, task=task, payload=payload, caller=caller, sb=sb, cmp_fn=cmp_fn,
            pool=mr.candidates, budget_usd=budget_usd,
            max_verify_calls=max_verify_calls, seed=seed)
