"""`PC-Rerank` 选择器（成对反例探针 → 全局交叉执行矩阵 → 判别–共识–崩溃联合重排）。

算法步骤：
- Stage 1：最多 L_max=3 对候选，用现有区分性输入模板生成探针（max_tokens=1024）。
- Stage 2：每个合法探针在沙箱中对**全部 K 份候选**执行（零 API 费），记录 O 矩阵与状态。
        若所有候选有效输出一致 → w_ℓ=0 且跳过判别器。
- Stage 3：对 ≥2 个不同有效输出簇的探针调用位置去偏判别器（max_tokens=2048，ABSTAIN→w=0），
        得到胜出簇 ô_ℓ；按公式打分，最高分胜出，平票取最早生成；全无效则回退 public 最高分最早。
"""

from __future__ import annotations

import difflib
import json
import random
from dataclasses import dataclass, field

from rsi_mem.v7.methods import (Cand, MethodResult, _call, _public_eval_cand,
                                _spent, code_hash, dedup_by_code,
                                extract_probe_input, logical_cost, make_input,
                                parse_judge_choice, select_by_public)

L_MAX = 3
LAM_CON = 0.25
LAM_ERR = 0.50
VALID_ERR = "ABSTAIN"


@dataclass
class Probe:
    idx: int
    a: str
    b: str
    input_text: str = ""
    valid: bool = False
    reason: str = ""
    weight: int = 0
    n_clusters: int = 0
    judge_raw: str = ""
    winner_cluster: str = ""
    exchanged: bool = False
    cost_usd: float = 0.0


@dataclass
class RerankResult:
    task_id: str
    method: str
    candidates: list = field(default_factory=list)
    chosen: str = ""
    fallback: str = ""
    scores: dict = field(default_factory=dict)
    probes: list = field(default_factory=list)
    matrix: dict = field(default_factory=dict)
    stop_reason: str = ""
    verify_calls: int = 0
    spend_usd: float = 0.0
    changed: bool = False

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "candidates"}
        d["candidates"] = [c.__dict__ for c in self.candidates]
        d["probes"] = [p.__dict__ for p in self.probes]
        return d

    def matrix_index(self, *, job_id: str) -> list[dict]:
        rows = []
        for p in self.probes:
            rows.append({
                "job_id": job_id, "task_id": self.task_id, "method": self.method,
                "probe_idx": p.idx, "pair": [p.a, p.b], "valid": p.valid,
                "invalid_reason": p.reason, "weight": p.weight,
                "n_clusters": p.n_clusters, "exchanged": p.exchanged,
                "winner_cluster": p.winner_cluster, "judge_raw": p.judge_raw,
                "input": p.input_text[:2000],
                "outputs": {cid: self.matrix.get(f"{p.idx}:{cid}") for cid in
                            [c.cid for c in self.candidates]},
            })
        return rows


def _status_of(case) -> str:
    return {"ok": "OK", "timeout": "TLE", "runtime_error": "CRASH",
            "ole": "OLE", "stderr_exceeded": "OLE"}.get(case.status, "INFRA")


def _key(case) -> str:
    if case.status != "ok":
        return f"<{_status_of(case)}>"
    return case.stdout.strip()


def _cluster_map(matrix: dict, idx: int, cands: list[Cand]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for c in cands:
        cell = matrix.get(f"{idx}:{c.cid}") or {}
        if cell.get("status") != "OK":
            continue
        groups.setdefault(cell.get("output", ""), []).append(c.cid)
    return groups


def _select_diverse_pairs(order: list[Cand], max_pairs: int) -> list[tuple[Cand, Cand]]:
    """Select up to max_pairs contrasting candidate pairs with largest code divergence,
    prioritizing uncovered candidates so probes span distinct implementations."""
    n = len(order)
    limit = min(max_pairs, n - 1)
    if limit <= 0:
        return []
    scored: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = 1.0 - difflib.SequenceMatcher(None, order[i].code, order[j].code).quick_ratio()
            scored.append((dist, i, j))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen: list[tuple[int, int]] = []
    covered: set[int] = set()
    # Pass 1: maximize coverage of distinct candidates while preferring highest divergence
    for _, i, j in scored:
        if len(chosen) >= limit:
            break
        if (i not in covered) or (j not in covered):
            chosen.append((i, j))
            covered.add(i)
            covered.add(j)
    # Pass 2: fill remaining slots with highest-divergence unused pairs
    for _, i, j in scored:
        if len(chosen) >= limit:
            break
        if (i, j) not in chosen:
            chosen.append((i, j))
    return [(order[i], order[j]) for i, j in chosen]


def run_pc_rerank(*, task: dict, candidates: list[Cand], payload: dict, caller, sb,
                  budget_usd: float, lam_con: float = LAM_CON,
                  lam_err: float = LAM_ERR, max_pairs: int = L_MAX,
                  seed: int = 20261128, method: str = "PC_Rerank",
                  verify_cap: int = 6) -> RerankResult:
    cands = dedup_by_code([c for c in candidates if c.parse_ok and not c.infra])
    rr = RerankResult(task_id=task["task_id"], method=method, candidates=cands)
    best = select_by_public(cands)
    rr.fallback = best.cid if best else ""
    if len(cands) < 2:
        rr.chosen = rr.fallback
        rr.stop_reason = "insufficient_candidates"
        return rr

    order = sorted(cands, key=lambda c: c.cid)
    pairs = _select_diverse_pairs(order, max_pairs)

    # ---- Stage 1 + 2 ----
    probes: list[Probe] = []
    for i, (a, b) in enumerate(pairs):
        if rr.verify_calls + 2 > verify_cap or budget_usd <= 0:
            break
        out = make_input(caller, payload={**payload, "_limit": budget_usd,
                                          "_spent": rr.spend_usd},
                         task=task, code_a=a.code, code_b=b.code,
                         tag=f"{task['task_id']}-{method}-pc{i}")
        rr.verify_calls += 1
        pr = Probe(idx=i, a=a.cid, b=b.cid)
        rr.spend_usd += logical_cost(out)
        if out.status not in ("served", "cache_hit"):
            pr.reason = f"gen_{out.status}"
            probes.append(pr)
            continue
        txt, ok, why = extract_probe_input(out.text)
        if not ok:
            pr.reason = f"invalid_{why}"
            probes.append(pr)
            continue
        pr.input_text, pr.valid = txt, True

        # Stage 2：全候选交叉执行（零 API）
        for c in cands:
            runs = sb.run(c.code, [txt])
            case = runs[0] if runs else None
            if case is None:
                rr.matrix[f"{i}:{c.cid}"] = {"status": "INFRA", "output": ""}
            else:
                rr.matrix[f"{i}:{c.cid}"] = {"status": _status_of(case),
                                             "output": _key(case)}
        clusters = _cluster_map(rr.matrix, i, cands)
        pr.n_clusters = len(clusters)
        if len(clusters) < 2:
            pr.weight = 0
            pr.reason = "all_outputs_equal" if clusters else "no_valid_output"
            probes.append(pr)
            continue

        # Stage 3：位置去偏判别
        reps = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:2]
        rng = random.Random(seed + i)
        exchanged = rng.random() < 0.5
        shown = list(reversed(reps)) if exchanged else reps
        pr.exchanged = exchanged
        if rr.verify_calls + 1 > verify_cap:
            pr.weight = 0
            pr.reason = "verify_cap"
            probes.append(pr)
            continue
        j = make_judgement_ordered(caller, payload={**payload, "_limit": budget_usd,
                                                    "_spent": rr.spend_usd},
                                   task=task, input_text=txt,
                                   out1=shown[0][0], out2=shown[1][0],
                                   tag=f"{task['task_id']}-{method}-pcj{i}")
        rr.verify_calls += 1
        rr.spend_usd += logical_cost(j)
        pr.judge_raw = (j.text or "").strip()[-300:]
        if j.status not in ("served", "cache_hit"):
            pr.reason = f"judge_{j.status}"
            probes.append(pr)
            continue
        ans = parse_judge_choice(j.text)
        if ans == "1":
            win = shown[0][0]
        elif ans == "2":
            win = shown[1][0]
        else:
            pr.weight = 0
            pr.reason = "abstain"
            probes.append(pr)
            continue
        pr.weight, pr.winner_cluster = 1, win
        probes.append(pr)
    rr.probes = probes

    # ---- 打分 ----
    K = len(cands)
    counts = {p.idx: {k: len(v) for k, v in
                      _cluster_map(rr.matrix, p.idx, cands).items()} for p in probes}
    scores: dict[str, float] = {}
    for c in cands:
        s = 0.0
        for p in probes:
            cell = rr.matrix.get(f"{p.idx}:{c.cid}") or {}
            if p.weight:
                if cell.get("output") == p.winner_cluster:
                    s += 1.0
            if cell.get("status") == "OK":
                s += lam_con * counts[p.idx].get(cell.get("output", ""), 0) / K
            else:
                s -= lam_err
        scores[c.cid] = round(s, 4)
    rr.scores = scores

    if not any(p.weight for p in probes):
        rr.chosen = rr.fallback
        rr.stop_reason = "no_valid_probe_fallback"
        return rr
    top = max(scores.values())
    winners = [c for c in order if scores.get(c.cid) == top]
    rr.chosen = winners[0].cid if winners else rr.fallback
    rr.changed = rr.chosen != rr.fallback
    rr.stop_reason = "ok"
    return rr


def make_judgement_ordered(caller, *, payload, task, input_text, out1, out2, tag):
    """判别器：与 methods.JUDGE_TMPL 同一模板，但显式给出两个输出。"""
    from rsi_mem.v7.methods import JUDGE_TMPL, _call
    prompt = JUDGE_TMPL.format(statement=task.get("prompt", "")[:6000],
                               input_text=input_text[:4000],
                               out1=out1[:2000], out2=out2[:2000])
    return _call(caller, payload, task_id=task["task_id"], sample_id=tag,
                 role="pc_judge", prompt=prompt, max_out=2048)


# --------------------------------------------------------------------------
# 两臂接入
# --------------------------------------------------------------------------
def pc_selector(mr: MethodResult, *, task, pool, payload, caller, sb, cmp_fn,
                budget_usd, seed=20261128):
    """作为 SATA 的 selector：外层路由完全复用 SATA-v2，仅替换 k>=2 的选择。"""
    rr = run_pc_rerank(task=task, candidates=pool, payload=payload, caller=caller,
                       sb=sb, budget_usd=max(0.0, budget_usd - _spent(mr)),
                       seed=seed, method="SATA_PC_Rerank")
    mr.spend_verify_usd += rr.spend_usd
    mr.verify_calls += rr.verify_calls
    mr.events.append({"event": "pc_rerank", "n_probes": len(rr.probes),
                      "weights": [p.weight for p in rr.probes],
                      "scores": rr.scores, "chosen": rr.chosen,
                      "fallback": rr.fallback, "stop": rr.stop_reason})
    mr.pc_result = rr
    if not rr.chosen:
        return None
    return next((c for c in pool if c.cid == rr.chosen), None)


def run_pc_uniform(*, task: dict, pool: list[Cand], payload: dict, caller, sb,
                   budget_usd: float, tier: str, seed: int = 20261128):
    """PC_Rerank_Uniform：复用 B1 候选池，仅付重排验证费。"""
    cands = dedup_by_code([c for c in pool if c.parse_ok and not c.infra])
    rr = RerankResult(task_id=task["task_id"], method="PC_Rerank_Uniform",
                      candidates=cands)
    best = select_by_public(cands)
    rr.fallback = best.cid if best else ""
    if len(cands) < 2 or best is None:
        rr.chosen = rr.fallback
        rr.stop_reason = "insufficient_candidates"
        return rr
    tied = [c for c in cands if c.score == best.score]
    trigger = (tier == "S0") or (len(tied) > 1)
    if not trigger:
        rr.chosen = rr.fallback
        rr.stop_reason = "no_tie_no_rerank"
        return rr
    target = cands if tier == "S0" else tied
    res = run_pc_rerank(task=task, candidates=target, payload=payload,
                        caller=caller, sb=sb, budget_usd=budget_usd, seed=seed,
                        method="PC_Rerank_Uniform")
    res.method = "PC_Rerank_Uniform"
    return res
