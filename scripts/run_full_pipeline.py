"""End-to-end CLI & Web UI entrypoint for SpecAudit-Agent (NL -> Intent -> Search -> Audit -> HTML)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.types import Command

from core.db import RunDatabase
from core.env import create_env_backend
from core.graph import build_specaudit_graph, create_sqlite_checkpointer
from core.llm import load_dotenv_file
from workbench.exporter import import_audit_trail_and_publish
from workbench.server import WorkbenchServer, WorkflowSessionManager


def _pick_auto_clarification(questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select sensible default clarification options for unattended --auto runs."""
    answers: Dict[str, Any] = {}
    for q in questions:
        field = str(q.get("field") or "")
        options = list(q.get("options") or [])
        if options:
            answers[field] = str(options[0])
        elif field == "core_decision":
            answers[field] = "评估同口径官方首发价差、核心配置普及度与重负载体验口碑"
        elif field == "our_product":
            answers[field] = "Xiaomi 15"
        elif field == "candidate_skus":
            answers[field] = "Xiaomi 15, OPPO Find X8, vivo X200"
    return answers


def run_auto_closed_loop(
    raw_request: str,
    *,
    runs_root: str = "data/runs",
    env_backend: str = "sandbox",
    scenario: Optional[str] = None,
    export_mode: str = "internal_review",
    strict_clarify: bool = False,
    max_clarify_rounds: int = 3,
    run_id: Optional[str] = None,
    llm_client: Any = None,
) -> Dict[str, Any]:
    """Execute a full prompt -> LLM -> search -> analysis -> report closed loop non-interactively."""
    rid = run_id or f"auto_{uuid.uuid4().hex[:8]}"
    env = create_env_backend(rid, runs_root=runs_root, env_backend=env_backend)
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver, llm_client=llm_client)
        cfg = {"configurable": {"thread_id": rid}}
        init_state: Dict[str, Any] = {
            "run_id": rid,
            "runs_root": runs_root,
            "env_backend": env_backend,
            "raw_request": raw_request,
        }
        if scenario:
            init_state["brief"] = {"scenario": scenario}

        print("[1/5] 意图识别与提示词改写...")
        state: Dict[str, Any] = dict(graph.invoke(init_state, config=cfg))
        clarify_used = 0
        while "__interrupt__" in state:
            intr = state["__interrupt__"][0].value
            itype = intr.get("type")
            if itype == "intent_clarification":
                clarify_used += 1
                if strict_clarify or clarify_used > max_clarify_rounds:
                    print(f"[澄清终止] {intr.get('message', '')}")
                    return {"run_id": rid, "status": "clarification_required", "interrupt": intr}
                answers = _pick_auto_clarification(list(intr.get("questions") or []))
                print(f"[1/5] 自动补全澄清字段: {json.dumps(answers, ensure_ascii=False)}")
                state = dict(graph.invoke(Command(resume=answers), config=cfg))
            elif itype == "plan_approval":
                plan = intr.get("plan") or {}
                skus = [f"{s.get('sku_name')}({s.get('role')})" for s in plan.get("candidate_skus", [])]
                print(f"[2/5] 权威信源检索与研究计划就绪: {', '.join(skus)}")
                print("[3/5] 启动沙箱采集、参数抽取与量化核算...")
                state = dict(graph.invoke(Command(resume={"approved": True}), config=cfg))
            elif itype == "human_review":
                print(f"[4/5] L1/L2 审核完成，待复核结论: {intr.get('claim_ids', [])}")
                decisions = {
                    str(cid): {"status": "approved", "comment": "auto closed-loop verified"}
                    for cid in intr.get("claim_ids", [])
                }
                state = dict(
                    graph.invoke(
                        Command(
                            resume={
                                "report_content_sha256": intr["report_content_sha256"],
                                "reviewer_name": "auto_closed_loop",
                                "export_mode": export_mode,
                                "decisions": decisions,
                            }
                        ),
                        config=cfg,
                    )
                )
            else:
                break

        print("[5/5] 报告导出完成。")
        sections = state.get("report_sections") or {}
        if sections.get("executive_summary"):
            print(f"摘要: {sections['executive_summary']}")
        if state.get("published_report_path"):
            print(f"JSON 报告: {state['published_report_path']}")
        if state.get("published_workbench_path"):
            print(f"离线工作台 HTML: {state['published_workbench_path']}")
        return state
    finally:
        conn.close()


def run_compare_scenarios(*, runs_root: str = "data/runs", env_backend: str = "local") -> int:
    """Run the same 3 flagship phones across all 3 v2.1 business scenarios and print comparison."""
    req = "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑"
    print("=== P2b 同组 3 款旗舰跨三类业务场景对照运行 ===")
    for sc in ("feature_launch", "new_product_pitch", "post_launch_review"):
        rid = f"cmp_{sc}_{uuid.uuid4().hex[:4]}"
        out = run_auto_closed_loop(
            req,
            runs_root=runs_root,
            env_backend=env_backend,
            scenario=sc,
            run_id=rid,
        )
        draft_path = out.get("draft_report_path")
        draft = json.loads(Path(str(draft_path)).read_text(encoding="utf-8")) if draft_path else {}
        roles = [f"{s['sku_name']}:{s.get('role', '-')}" for s in (draft.get("plan") or {}).get("candidate_skus", [])]
        ws_ids = [w["worksheet_id"] for w in draft.get("worksheets", [])]
        rec_tags = [f"{r['rec_id']}[{r['action_tag']}]" for r in draft.get("recommendations", [])]
        print(f"- 场景={sc} | 角色={roles} | 底稿={ws_ids} | 建议={rec_tags}")
    return 0


def run_demo(runs_root: str = "data/runs", env_backend: str = "sandbox") -> int:
    """Execute deterministic end-to-end showcase runs (ambiguous clarify + clear 3-flagship flow)."""
    print("=== [Demo 1] 模糊输入触发意图澄清弹窗恢复链路 ===")
    demo1_id = f"full_clarify_{uuid.uuid4().hex[:6]}"
    env1 = create_env_backend(demo1_id, runs_root=runs_root, env_backend=env_backend)
    saver1, conn1 = create_sqlite_checkpointer(env1)
    try:
        graph1 = build_specaudit_graph(checkpointer=saver1)
        cfg1 = {"configurable": {"thread_id": demo1_id}}
        s1 = graph1.invoke(
            {
                "run_id": demo1_id,
                "runs_root": runs_root,
                "env_backend": env_backend,
                "raw_request": "Xiaomi 15 最近表现不佳",
            },
            config=cfg1,
        )
        intr1 = s1["__interrupt__"][0].value
        print(f"中断类型: {intr1['type']} | 原因: {intr1['message']}")
        print(f"弹窗问题数: {len(intr1.get('questions', []))}")
        s2 = graph1.invoke(
            Command(
                resume={
                    "scenario": "post_launch_review",
                    "core_decision": "排查 Xiaomi 15 上市首月重负载发热掉帧与 120Hz LTPO 价格竞争力",
                    "candidate_skus": "Xiaomi 15, OPPO Find X8, vivo X200",
                }
            ),
            config=cfg1,
        )
        intr2 = s2["__interrupt__"][0].value
        print(f"改写后提示词:\n{intr2.get('rewritten_prompt', '')}")
        s3 = graph1.invoke(Command(resume={"approved": True}), config=cfg1)
        intr3 = s3["__interrupt__"][0].value
        s4 = graph1.invoke(
            Command(
                resume={
                    "report_content_sha256": intr3["report_content_sha256"],
                    "reviewer_name": "demo_reviewer",
                    "export_mode": "internal_review",
                    "decisions": {cid: {"status": "approved", "comment": "demo ok"} for cid in intr3["claim_ids"]},
                }
            ),
            config=cfg1,
        )
        print(f"Demo 1 完成! Workbench HTML: {s4.get('published_workbench_path')}")
    finally:
        conn1.close()

    print("\n=== [Demo 2] 清晰多机型请求 -> 权威信源搜索 -> 离线审计工作台 ===")
    demo2_id = f"full_clear_{uuid.uuid4().hex[:6]}"
    env2 = create_env_backend(demo2_id, runs_root=runs_root, env_backend=env_backend)
    saver2, conn2 = create_sqlite_checkpointer(env2)
    try:
        graph2 = build_specaudit_graph(checkpointer=saver2)
        cfg2 = {"configurable": {"thread_id": demo2_id}}
        p1 = graph2.invoke(
            {
                "run_id": demo2_id,
                "runs_root": runs_root,
                "env_backend": env_backend,
                "raw_request": "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
            },
            config=cfg2,
        )
        intr_plan = p1["__interrupt__"][0].value
        print(f"直达计划确认: SKUs={[s['sku_name'] for s in intr_plan['plan']['candidate_skus']]}")
        p2 = graph2.invoke(Command(resume={"approved": True}), config=cfg2)
        intr_rev = p2["__interrupt__"][0].value
        p3 = graph2.invoke(
            Command(
                resume={
                    "report_content_sha256": intr_rev["report_content_sha256"],
                    "reviewer_name": "demo_reviewer",
                    "export_mode": "external_demo",
                    "decisions": {cid: {"status": "approved", "comment": "external ok"} for cid in intr_rev["claim_ids"]},
                }
            ),
            config=cfg2,
        )
        print(f"Demo 2 完成! JSON: {p3.get('published_report_path')}")
        print(f"Demo 2 完成! Workbench HTML: {p3.get('published_workbench_path')}")
    finally:
        conn2.close()
    return 0


def run_interactive_cli(
    raw_request: str,
    *,
    runs_root: str = "data/runs",
    env_backend: str = "sandbox",
    max_clarify_rounds: int = 3,
) -> int:
    """Run an interactive terminal session for any user natural-language query."""
    run_id = f"cli_{uuid.uuid4().hex[:8]}"
    env = create_env_backend(run_id, runs_root=runs_root, env_backend=env_backend)
    saver, conn = create_sqlite_checkpointer(env)
    try:
        graph = build_specaudit_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": run_id}}
        state = graph.invoke(
            {
                "run_id": run_id,
                "runs_root": runs_root,
                "env_backend": env_backend,
                "raw_request": raw_request,
            },
            config=cfg,
        )
        clarify_turns = 0
        while "__interrupt__" in state:
            intr = state["__interrupt__"][0].value
            itype = intr.get("type")
            if itype == "intent_clarification":
                clarify_turns += 1
                if clarify_turns > max_clarify_rounds:
                    print("意图澄清超过最大轮次，流程结束。", file=sys.stderr)
                    return 2
                print(f"\n[意图澄清 #{clarify_turns}] {intr.get('message', '')}")
                answers: Dict[str, Any] = {}
                for q in intr.get("questions", []):
                    print(f"\n问题 ({q['field']}): {q['question']}")
                    for idx, opt in enumerate(q.get("options", []), start=1):
                        print(f"  {idx}. {opt}")
                    raw_in = input("请输入选项序号或自定义内容（直接回车选第1项）: ").strip()
                    if not raw_in and q.get("options"):
                        answers[q["field"]] = q["options"][0]
                    elif raw_in.isdigit() and q.get("options") and 1 <= int(raw_in) <= len(q["options"]):
                        answers[q["field"]] = q["options"][int(raw_in) - 1]
                    else:
                        answers[q["field"]] = raw_in
                state = graph.invoke(Command(resume=answers), config=cfg)
            elif itype == "plan_approval":
                print(f"\n[计划确认] 改写后提示词:\n{intr.get('rewritten_prompt', '')}")
                print(f"候选 SKU: {[s['sku_name'] for s in intr['plan']['candidate_skus']]}")
                yn = input("是否批准执行采集与核查? [Y/n]: ").strip().lower()
                if yn in ("n", "no"):
                    state = graph.invoke(Command(resume={"approved": False}), config=cfg)
                else:
                    state = graph.invoke(Command(resume={"approved": True}), config=cfg)
            elif itype == "human_review":
                print(f"\n[人工终审] 结论列表: {intr.get('claim_ids', [])}")
                mode = input("导出模式 (1=internal_review, 2=external_demo) [1]: ").strip()
                export_mode = "external_demo" if mode == "2" else "internal_review"
                decisions = {cid: {"status": "approved", "comment": "CLI approved"} for cid in intr.get("claim_ids", [])}
                state = graph.invoke(
                    Command(
                        resume={
                            "report_content_sha256": intr["report_content_sha256"],
                            "reviewer_name": "cli_reviewer",
                            "export_mode": export_mode,
                            "decisions": decisions,
                        }
                    ),
                    config=cfg,
                )
            else:
                print(f"未知中断类型: {json.dumps(intr, ensure_ascii=False)}")
                break

        print(f"\n执行结束，报告状态: {state.get('report_status')}")
        if state.get("published_report_path"):
            print(f"已发布报告 JSON: {state['published_report_path']}")
        if state.get("published_workbench_path"):
            print(f"已发布审计工作台 HTML: {state['published_workbench_path']}")
        return 0
    finally:
        conn.close()


_DRAFT_VERSION_RE = re.compile(r"^draft_report_v(\d+)\.json$")


def _parse_draft_version(path: Path) -> Optional[int]:
    match = _DRAFT_VERSION_RE.match(path.name)
    return int(match.group(1)) if match else None


def run_import_audit_trail(run_dir: Path, audit_trail_file: Path) -> int:
    """Import an offline audit_trail.json into an existing isolated run directory and publish."""
    run_path = Path(run_dir).resolve()
    env = create_env_backend(run_path.name, runs_root=run_path.parent, env_backend="local")
    db = RunDatabase(env)
    numbered_drafts = [
        (ver, p)
        for p in run_path.glob("exports/draft_report_v*.json")
        if (ver := _parse_draft_version(p)) is not None
    ]
    if not numbered_drafts:
        print(f"错误：{run_path} 下未找到 draft_report_v*.json", file=sys.stderr)
        return 2
    _, latest_draft = max(numbered_drafts, key=lambda item: item[0])
    canonical_text = latest_draft.read_text(encoding="utf-8")
    expected_sha = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
    draft_payload = json.loads(canonical_text)
    audit_payload = json.loads(Path(audit_trail_file).read_text(encoding="utf-8"))
    res = import_audit_trail_and_publish(
        env,
        db,
        audit_trail_payload=audit_payload,
        draft_payload=draft_payload,
        expected_report_sha256=expected_sha,
    )
    if not res["published"]:
        print(f"发布被拒绝: {res['publish_rejected_reason']}", file=sys.stderr)
        return 1
    print(f"离线审阅回导发布成功 JSON: {res['published_report_path']}")
    print(f"离线审阅回导工作台 HTML: {res['published_workbench_path']}")
    return 0


def export_public_demo_bundle(output_html_path: Path) -> int:
    """Generate a standalone public-only offline external_demo HTML report bundle."""
    target = Path(output_html_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="specaudit_demo_bundle_") as tmp:
        out = run_auto_closed_loop(
            "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑",
            runs_root=tmp,
            env_backend="local",
            scenario="feature_launch",
            export_mode="external_demo",
            run_id="demo_public_001",
        )
        src_html = Path(str(out["published_workbench_path"]))
        target.write_text(src_html.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"已导出公开离线演示包: {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpecAudit-Agent Full Pipeline Runner")
    parser.add_argument("--demo", action="store_true", help="Run automated clarity + ambiguity demo runs")
    parser.add_argument("--auto", action="store_true", help="Run non-interactive end-to-end closed loop")
    parser.add_argument("--compare-scenarios", action="store_true", help="Compare 3 scenarios on same 3 phones")
    parser.add_argument("--web", action="store_true", help="Start localhost web popup UI server")
    parser.add_argument("--port", type=int, default=8765, help="Port for --web server")
    parser.add_argument("--request", type=str, default="", help="Natural language research request for CLI")
    parser.add_argument("--scenario", type=str, default=None, choices=["feature_launch", "new_product_pitch", "post_launch_review"], help="Optional scenario override")
    parser.add_argument("--export-mode", type=str, default="internal_review", choices=["internal_review", "external_demo"], help="Report export mode")
    parser.add_argument("--strict-clarify", action="store_true", help="Stop instead of auto-filling in --auto mode")
    parser.add_argument("--max-clarify-rounds", type=int, default=3, help="Max clarification rounds")
    parser.add_argument("--import-audit-trail", type=str, default="", help="Offline audit_trail.json file to import & publish")
    parser.add_argument("--run-dir", type=str, default="", help="Target isolated run directory for --import-audit-trail")
    parser.add_argument("--export-demo-bundle", type=str, default="", help="Export standalone public HTML demo bundle to path")
    parser.add_argument("--runs-root", type=str, default="data/runs", help="Workspace runs root directory")
    parser.add_argument("--env-backend", type=str, default="sandbox", help="local | sandbox | docker")
    args = parser.parse_args(argv)

    if args.import_audit_trail:
        if not args.run_dir:
            print("使用 --import-audit-trail 时必须提供 --run-dir", file=sys.stderr)
            return 2
        return run_import_audit_trail(Path(args.run_dir), Path(args.import_audit_trail))

    if args.export_demo_bundle:
        return export_public_demo_bundle(Path(args.export_demo_bundle))

    if args.demo:
        return run_demo(runs_root=args.runs_root, env_backend=args.env_backend)

    if args.compare_scenarios:
        return run_compare_scenarios(runs_root=args.runs_root, env_backend=args.env_backend)

    if args.web:
        import os

        load_dotenv_file(override=True)
        os.environ.setdefault("SPECAUDIT_LLM_TIMEOUT", "180")
        mgr = WorkflowSessionManager(runs_root=args.runs_root, env_backend=args.env_backend)
        srv = WorkbenchServer(mgr, port=args.port)
        host, port = srv.start(background=True)
        print(f"SpecAudit-Agent 弹窗工作台已启动: http://{host}:{port} （按 Ctrl+C 停止）", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n正在关闭服务...")
            srv.stop()
            return 0

    req = args.request.strip()
    if args.auto:
        if not req:
            req = "对比 Xiaomi 15、OPPO Find X8 和 vivo X200 的 120Hz LTPO、官方首发价差和重负载发热掉帧口碑"
        out = run_auto_closed_loop(
            req,
            runs_root=args.runs_root,
            env_backend=args.env_backend,
            scenario=args.scenario,
            export_mode=args.export_mode,
            strict_clarify=args.strict_clarify,
            max_clarify_rounds=args.max_clarify_rounds,
        )
        return 0 if out.get("published_report_path") else 2

    if not req:
        req = input("请输入竞品调研需求: ").strip()
    if not req:
        print("未提供需求文本，请使用 --request、--auto、--web 或 --demo。", file=sys.stderr)
        return 2
    return run_interactive_cli(
        req,
        runs_root=args.runs_root,
        env_backend=args.env_backend,
        max_clarify_rounds=args.max_clarify_rounds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
