"""S2a：三基线（限定 S_all，仅 public 反馈）。修复 B2 反馈链。

修复点（对应 S2 审查工作二）：
1. 一次 public 评测返回完整逐例记录（索引/status/verdict/实际输出/有界错误），
   存在候选上；修复直接复用，**不再重复 public_eval + _run_set**。
2. infra 只允许同一代码本地重评一次；仍 infra → 该方法任务 `unscored_infra` 并停止，
   不再发模型请求，也不把历史候选包装成正常完成。重评是否真执行记录在候选上。
3. 修复提示词传入**完整**当前代码（无 `[:4000]`）；请求超出上下文上限时记
   `context_limit` 并停止，不静默截断。
4. 反馈可截断，但 input/expected/actual/detail 每项都有明确截断标记，且只含 public 材料。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

MAX_GEN = 3
DEFAULT_MAX_REQUEST_CHARS = 200_000


@dataclass
class PublicResult:
    passed: int
    total: int
    all_pass: bool
    infra: bool
    cases: list


def _trunc(s: str, n: int) -> str:
    s = s or ""
    if len(s) <= n:
        return s
    return s[:n] + f"…[truncated {len(s) - n} B]"


@dataclass
class Candidate:
    cid: str
    code: str
    generation: int
    role: str                 # initial | sample | repair
    public_passed: int | None = None
    public_total: int = 0
    public_all_pass: bool | None = None
    infra: bool = False
    infra_reeval_done: bool = False
    parse_ok: bool = True
    job_id: str = ""
    public_cases: list = field(default_factory=list)


@dataclass
class Trajectory:
    task_id: str
    arm: str
    candidates: list = field(default_factory=list)
    chosen: str = ""
    stop_reason: str = ""
    generations: int = 0
    public_evals: int = 0
    infra_reevals: int = 0
    events: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "arm": self.arm,
                "candidates": [c.__dict__ for c in self.candidates],
                "chosen": self.chosen, "stop_reason": self.stop_reason,
                "generations": self.generations, "public_evals": self.public_evals,
                "infra_reevals": self.infra_reevals, "events": self.events}


def public_eval(sb, task, code, cmp_fn, *,
                lim_in: int = 200, lim_exp: int = 200,
                lim_act: int = 300, lim_err: int = 200) -> PublicResult:
    """一次评测产出可复用记录；不裁剪测试数量。"""
    pub = task.get("public_tests") or []
    if not pub:
        return PublicResult(0, 0, False, False, [])
    runs = sb.run(code, [t["input"] for t in pub])
    cases, passed, infra = [], 0, len(runs) != len(pub)
    for i, (t, r) in enumerate(zip(pub, runs)):
        if r.status == "infra":
            infra = True
            cases.append({"idx": i, "status": "infra", "verdict": None,
                          "actual": "", "detail": "driver_infra"})
            continue
        if r.status != "ok":
            cases.append({"idx": i, "status": r.status, "verdict": False,
                          "actual": _trunc(r.stdout, lim_act),
                          "detail": r.status})
            continue
        c = cmp_fn(task["comparator_id"], r.stdout, t["output"])
        ok = bool(getattr(c, "ok", c))
        passed += 1 if ok else 0
        cases.append({"idx": i, "status": "ok", "verdict": ok,
                      "actual": _trunc(r.stdout, lim_act),
                      "detail": getattr(c, "reason", "")})
    return PublicResult(passed, len(pub), passed == len(pub) and not infra, infra, cases)


def build_feedback(task: dict, cases: list, *, limit: int = 1200,
                   lim_in: int = 200, lim_exp: int = 200,
                   lim_act: int = 300, lim_err: int = 200) -> str:
    """有界 public 失败反馈；每项截断都有标记，只含 public 材料。"""
    pub = task.get("public_tests") or []
    lines = []
    total = 0
    for c in cases:
        if c.get("verdict") is not False or c.get("status") == "infra":
            continue
        i = c["idx"]
        t = pub[i] if i < len(pub) else {"input": "", "output": ""}
        block = (f"[test {i}] {c.get('status')}\n"
                 f"  input(limit {lim_in}B): {_trunc(t['input'], lim_in)}\n"
                 f"  expected(limit {lim_exp}B): {_trunc(t['output'], lim_exp)}\n"
                 f"  actual(limit {lim_act}B): {_trunc(c.get('actual', ''), lim_act)}\n"
                 f"  detail(limit {lim_err}B): {_trunc(c.get('detail', ''), lim_err)}")
        if total + len(block) > limit:
            lines.append(f"…[feedback truncated after {len(lines)} failed tests]")
            break
        lines.append(block)
        total += len(block)
    return "\n".join(lines)


def select_best(cands: list[Candidate]) -> Candidate | None:
    valid = [c for c in cands if c.public_passed is not None and c.parse_ok and not c.infra]
    if not valid:
        return None
    best = max(c.public_passed for c in valid)
    return next(c for c in valid if c.public_passed == best)


def _regen(caller, task, payload, role, cid, extra_user, budget_left):
    if budget_left <= 0:
        return None
    prompt = payload["base"] + (extra_user or "")
    cap = payload.get("max_request_chars", DEFAULT_MAX_REQUEST_CHARS)
    if len(prompt) > cap:
        return {"__context_limit__": True, "chars": len(prompt), "cap": cap}
    return caller.call(
        task_id=payload.get("budget_key") or task["task_id"],
        sample_id=cid, tier=payload.get("tier", "S_all"), role=role,
        model=payload["model"], mode=payload["mode"], system=payload["system"],
        messages=[{"role": "user", "content": prompt}],
        params=payload["params"], data_version=payload["data_version"],
        price_in_per_m=payload["price_in"], price_out_per_m=payload["price_out"],
        max_output_tokens=payload["max_output_tokens"])


def run_arm(arm: str, *, task, payload, caller, sb, cmp_fn, hidden_fn,
            extract_code: Callable[[str], str], budget_left: int,
            max_generations: int = MAX_GEN) -> Trajectory:
    tier = payload.get("tier", "S_all")
    if tier not in ("S_all", "S1", "S0"):
        raise ValueError(f"unsupported tier: {tier}")
    task = dict(task)
    if tier != "S_all":
        task["public_tests"] = task.get("public_tests", [])[:1] if tier == "S1" else []
    tr = Trajectory(task_id=task["task_id"], arm=arm)
    pub = task.get("public_tests") or []

    def gen(role: str, gen_no: int, extra: str = "") -> Candidate | None:
        if tr.generations >= budget_left:
            tr.events.append({"step": gen_no, "event": "budget_exhausted"})
            return None
        cid = f"{arm}-g{gen_no}"
        out = _regen(caller, task, payload, role, cid, extra,
                     max_generations - tr.generations)
        if isinstance(out, dict) and out.get("__context_limit__"):
            tr.events.append({"step": gen_no, "event": "context_limit",
                              "chars": out["chars"], "cap": out["cap"]})
            return None
        if out is None or out.status not in ("served", "cache_hit"):
            tr.events.append({"step": gen_no, "event": "generation_failed",
                              "status": getattr(out, "status", "none"),
                              "note": getattr(out, "note", "")})
            return None
        tr.generations += 1
        code = extract_code(out.text)
        cand = Candidate(cid=cid, code=code, generation=gen_no, role=role,
                         parse_ok=bool(code.strip()), job_id=out.job_id)
        if not cand.parse_ok:
            tr.events.append({"step": gen_no, "event": "parse_failed"})
        return cand

    def evaluate(c: Candidate) -> None:
        """一次评测；若 infra，允许同代码本地重评一次。"""
        if not c.parse_ok:
            c.public_passed = None
            return
        r = public_eval(sb, task, c.code, cmp_fn)
        tr.public_evals += 1
        if r.infra:
            c.infra_reeval_done = True
            tr.infra_reevals += 1
            tr.events.append({"step": c.generation, "event": "infra_local_reeval",
                              "executed": True, "candidate": c.cid})
            r = public_eval(sb, task, c.code, cmp_fn)
            tr.public_evals += 1
            if r.infra:
                c.infra = True
                c.public_passed = None
                tr.events.append({"step": c.generation, "event": "infra_after_reeval",
                                  "candidate": c.cid})
                return
        c.public_passed, c.public_total = r.passed, r.total
        c.public_all_pass = r.all_pass
        c.infra = False
        c.public_cases = r.cases

    if arm == "B0":
        c = gen("initial", 1)
        if c is None:
            tr.stop_reason = tr.events[-1]["event"] if tr.events else "generation_failed"
            return tr
        evaluate(c)
        tr.candidates.append(c)
        if c.infra:
            tr.stop_reason = "unscored_infra"
            return tr
        tr.chosen = c.cid if c.parse_ok else ""
        tr.stop_reason = "ok" if tr.chosen else "generation_failed"
        return tr

    if arm == "B1":
        for i in range(1, max_generations + 1):
            c = gen("sample", i)
            if c is None:
                tr.stop_reason = tr.events[-1]["event"] if tr.events else "budget_exhausted"
                break
            evaluate(c)
            tr.candidates.append(c)
            if c.infra:
                tr.stop_reason = "unscored_infra"
                return tr
        best = select_best(tr.candidates)
        tr.chosen = best.cid if best else ""
        tr.stop_reason = tr.stop_reason or ("ok" if best else "no_valid_candidate")
        return tr

    if arm == "B2":
        c = gen("initial", 1)
        if c is None:
            tr.stop_reason = tr.events[-1]["event"] if tr.events else "generation_failed"
            return tr
        evaluate(c)
        tr.candidates.append(c)
        if c.infra:
            tr.stop_reason = "unscored_infra"
            return tr
        if c.public_all_pass:
            tr.chosen = c.cid
            tr.stop_reason = "public_all_pass"
            return tr
        repairs = 0
        while repairs < max_generations - 1 and tr.generations < max_generations:
            cur = select_best(tr.candidates)
            if cur is None:
                break
            fb = build_feedback(task, cur.public_cases)
            extra = (f"\n\nYour previous program:\n```python\n{cur.code}\n```\n\n"
                     f"Public tests it failed:\n{fb}\n\n"
                     "Return a corrected complete Python 3 program.")
            nxt = gen("repair", tr.generations + 1, extra)
            if nxt is None:
                tr.stop_reason = (tr.events[-1]["event"] if tr.events
                                  else "budget_exhausted")
                break
            repairs += 1
            evaluate(nxt)
            tr.candidates.append(nxt)
            if nxt.infra:
                tr.chosen = ""
                tr.stop_reason = "unscored_infra"
                return tr
            if nxt.public_all_pass:
                best = select_best(tr.candidates)
                tr.chosen = best.cid if best else ""
                tr.stop_reason = "public_all_pass"
                return tr
        best = select_best(tr.candidates)
        tr.chosen = best.cid if best else ""
        tr.stop_reason = tr.stop_reason or ("ok" if best else "no_valid_candidate")
        return tr

    raise ValueError(f"unknown arm {arm}")


def save_trajectory(path: Path, tr: Trajectory, cand_dir: Path) -> None:
    for c in tr.candidates:
        if c.parse_ok and c.code:
            (cand_dir / f"{tr.task_id}__{tr.arm}__{c.cid}.py").write_text(
                c.code, encoding="utf-8")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(tr.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
