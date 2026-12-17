"""算子执行记录：task 声明的每一步都要绑定到注册表里的实现，结果里写 operator_execution。

规则（契约测试见 tests/test_operator_registry_contract.py）：
- 执行器按自己的数据流顺序绑定算子，绑定顺序须与声明顺序一致；
- 声明了却没有绑定的步骤、绑定了却没有声明的算子，都使记录不一致（consistent=false）；
  绑定未声明的算子当场报错，因为那意味着执行器在跑 task 之外的东西；
- 可选步骤（step.optional=true）和调用方给出原因的豁免步骤不计入未绑定；
- 正式入口（runner/primary_launch.py）只接受 consistent=true 的记录。

声明不由 task 给出时（旧调用、子进程），用 declared=None 建开放记录：只登记绑定，由上层合并后核对。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

SCHEMA = "operator_execution/v1"


class OperatorDeclarationError(RuntimeError):
    """执行器要绑定的算子不在声明里，或声明了执行器不认识的算子。"""


def _origin_of(fn: Any) -> str:
    base = getattr(fn, "volc_bound_impl", None) or fn
    while hasattr(base, "func") and not hasattr(base, "__qualname__"):  # functools.partial
        base = base.func
    module = getattr(base, "__module__", None) or type(base).__module__
    name = getattr(base, "__qualname__", None) or type(base).__qualname__
    return f"{module}:{name}"


class OperatorLedger:
    def __init__(self, pipeline: Iterable[Mapping[str, Any]] | None, *, runner: str,
                 declared_by: str = "task", task_id: str | None = None):
        from registry import step_dj_ops

        self.runner = runner
        self.task_id = task_id
        self.declared_by = declared_by if pipeline is not None else "open"
        self.steps: list[dict[str, Any]] | None = None if pipeline is None else [dict(s) for s in pipeline]
        self.names = None if self.steps is None else [step_dj_ops(s) for s in self.steps]
        self.bindings: list[dict[str, Any]] = []
        self._bound: dict[int, dict[str, Any]] = {}
        self._cache: dict[tuple[str, str, str | None], tuple[Any, dict[str, Any]]] = {}
        self.waived: dict[int, str] = {}

    # ---- 绑定 ----
    def _next_index(self, dj_ops: str, route: str | None) -> int:
        assert self.names is not None
        for i, name in enumerate(self.names):
            if name != dj_ops or i in self._bound:
                continue
            step_route = self.steps[i].get("route")
            if route is not None and step_route not in (None, route):
                continue
            return i
        raise OperatorDeclarationError(
            f"{self.runner}: 执行了未声明的算子 {dj_ops!r}" + (f"（路线 {route}）" if route else "")
            + f"；声明为 {self.names}")

    def _record(self, dj_ops: str, contract: str, origin: Mapping[str, Any], route: str | None,
                index: int | None = None) -> dict[str, Any]:
        if self.names is not None:
            if index is None:
                index = self._next_index(dj_ops, route)
            elif self.names[index] != dj_ops:
                raise OperatorDeclarationError(
                    f"{self.runner}: 第 {index} 步声明为 {self.names[index]!r}，执行器绑定的是 {dj_ops!r}")
            elif index in self._bound:
                raise OperatorDeclarationError(f"{self.runner}: 第 {index} 步 {dj_ops!r} 重复绑定")
        entry = {"order": len(self.bindings), "index": index, "dj_ops": dj_ops, "contract": contract,
                 "impl": origin.get("impl"), "kind": origin.get("kind", "callable"),
                 "variant": origin.get("variant", "default")}
        if route is not None:
            entry["route"] = route
        self.bindings.append(entry)
        if index is not None:
            self._bound[index] = entry
        return entry

    def resolve(self, dj_ops: str, contract: str, *, route: str | None = None) -> Any:
        """从注册表取 (dj_ops, contract) 的实现并绑定到下一个同名声明步骤；同一路线重复取不重复绑定。"""
        from registry import resolve_impl

        key = (dj_ops, contract, route)
        if key in self._cache:
            return self._cache[key][0]
        step = None
        index = None
        if self.names is not None:
            index = self._next_index(dj_ops, route)
            step = self.steps[index]
        impl, origin = resolve_impl(dj_ops, contract, step)
        self._record(dj_ops, contract, origin, route, index)
        self._cache[key] = (impl, origin)
        return impl

    def bind_row(self, index: int, dj_ops: str, fn: Callable[..., Any], *, route: str | None = None) -> None:
        """逐行算子（resolve_mapper_fn / resolve_filter_fn 已解析）按声明序号绑定。"""
        self._record(dj_ops, "row", {"impl": _origin_of(fn), "kind": "callable"}, route, index)

    def bind_declared(self, dj_ops: str, contract: str, impl: str, *, kind: str = "callable",
                      variant: str = "default", route: str | None = None) -> None:
        """子进程已执行并上报的绑定（AD 入湖 / 取帧子脚本）并入本记录。"""
        self._record(dj_ops, contract, {"impl": impl, "kind": kind, "variant": variant}, route)

    def absorb(self, report: Mapping[str, Any] | None, *, route: str | None = None) -> None:
        for b in (report or {}).get("bindings") or []:
            self.bind_declared(b["dj_ops"], b["contract"], b["impl"], kind=b.get("kind", "callable"),
                               variant=b.get("variant", "default"), route=route)

    def waive(self, predicate: Callable[[Mapping[str, Any]], bool], reason: str) -> None:
        """把满足条件、尚未绑定的声明步骤记为豁免（例如 GRAY12LE 线的 B1 待维护者提供），原因写进记录。"""
        if self.steps is None:
            return
        for i, step in enumerate(self.steps):
            if i not in self._bound and predicate(step):
                self.waived[i] = reason

    # ---- 报告 ----
    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema": SCHEMA, "runner": self.runner, "declared_by": self.declared_by,
                               "task_id": self.task_id, "bindings": list(self.bindings)}
        if self.names is None:
            out["consistent"] = None
            return out
        unbound = [{"index": i, "dj_ops": n} for i, n in enumerate(self.names)
                   if i not in self._bound and i not in self.waived and not self.steps[i].get("optional")]
        indices = [b["index"] for b in self.bindings]
        order_violations = [{"bound": b["dj_ops"], "index": b["index"], "after_index": prev}
                            for prev, b in zip(indices, self.bindings[1:]) if b["index"] < prev]
        # 隐式步骤：执行器按命令行补上、task 没有声明的步骤（旧任务兼容），照常执行但记录不一致
        implicit = [{"index": i, "dj_ops": n} for i, n in enumerate(self.names) if self.steps[i].get("implicit")]
        out.update(declared=list(self.names), unbound=unbound, order_violations=order_violations, implicit=implicit,
                   waived=[{"index": i, "dj_ops": self.names[i], "reason": r} for i, r in sorted(self.waived.items())],
                   consistent=not unbound and not order_violations and not implicit)
        return out


def write_operator_receipt(report: Mapping[str, Any], name: str) -> Path | None:
    """正式入口下（VOLC_PRIMARY_EXECUTION）把记录写到 <run>/operator_receipts/，供入口核对。"""
    raw = os.environ.get("VOLC_PRIMARY_EXECUTION")
    if not raw:
        return None
    directory = Path(json.loads(raw)["receipt_dir"]).parent / "operator_receipts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{os.getpid()}.json"
    path.write_text(json.dumps(dict(report), ensure_ascii=False, indent=2))
    return path


def builder_report(pipeline: list[Mapping[str, Any]], operator_execution: list[Mapping[str, Any]],
                   *, sink_written: bool, task_id: str | None) -> dict[str, Any]:
    """文本 / 图像（pipeline_builder 逐步执行）的记录：每个声明步骤一条，sink 按是否真写入计。"""
    from registry import step_dj_ops

    names = [step_dj_ops(s) for s in pipeline]
    executed = [r["dj_ops"] for r in operator_execution]
    bindings = [{"order": i, "index": i, "dj_ops": r["dj_ops"], "contract": "row",
                 "impl": r.get("implementation"), "kind": "callable", "variant": "default"}
                for i, r in enumerate(operator_execution)]
    if sink_written and names and names[-1] == "write_lance" and executed == names[:-1]:
        bindings.append({"order": len(bindings), "index": len(names) - 1, "dj_ops": "write_lance",
                         "contract": "sink", "impl": "daft.DataFrame.write_lance", "kind": "callable",
                         "variant": "default"})
    bound = [b["dj_ops"] for b in bindings]
    unbound = [{"index": i, "dj_ops": n} for i, n in enumerate(names) if i >= len(bound) or bound[i] != n]
    return {"schema": SCHEMA, "runner": "pipeline_builder", "declared_by": "task", "task_id": task_id,
            "bindings": bindings, "declared": names, "unbound": unbound, "order_violations": [],
            "waived": [], "consistent": bound == names}
