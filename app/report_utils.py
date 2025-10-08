from html import escape
from typing import Any, Dict


def _pre(text: Any, limit: int = 8000) -> str:
    s = text if isinstance(text, str) else str(text)
    if len(s) > limit:
        s = s[:limit] + "\n...[trimmed]..."
    return f'<pre style="white-space:pre-wrap;background:#f8f9fa;border:1px solid #e1e3e8;border-radius:4px;padding:10px;max-height:400px;overflow:auto;">{escape(s)}</pre>'


def generate_report_html(result: Dict[str, Any]) -> str:
    """
    生成可下载的 HTML 检测报告（纯前端可保存为 .html 归档）。
    入口是 /analyze 的返回结构：
      {
        "static_analysis": {"linters": ..., "semgrep": ...},
        "dynamic_analysis": {...},
        "ai_prediction": {...}
      }
    """
    static_analysis = result.get("static_analysis", {})
    linters = static_analysis.get("linters")
    semgrep = static_analysis.get("semgrep")
    dynamic = result.get("dynamic_analysis")
    ai = result.get("ai_prediction")

    # Linters
    linters_html = "<div class='text-muted'>无</div>"
    if linters:
        parts = []
        py = linters.get("pylint")
        if py is not None:
            if py.get("available") is False:
                parts.append(f"<li>Pylint: <span style='color:#b58900'>{escape(py.get('reason','不可用'))}</span></li>")
            else:
                parts.append(f"<li>Pylint (code={escape(str(py.get('returncode')))}): {_pre(py.get('stdout',''))}</li>")
        bd = linters.get("bandit")
        if bd is not None:
            if bd.get("available") is False:
                parts.append(f"<li>Bandit: <span style='color:#b58900'>{escape(bd.get('reason','不可用'))}</span></li>")
            else:
                body = bd.get("results", bd)
                parts.append(f"<li>Bandit (code={escape(str(bd.get('returncode')))}): {_pre(body)}</li>")
        linters_html = f"<ul>{''.join(parts)}</ul>"

    # Semgrep
    if semgrep and semgrep.get("available") is False:
        semgrep_html = f"<div style='color:#b58900'>Semgrep 不可用：{escape(semgrep.get('reason',''))}</div>"
    else:
        results = []
        if semgrep:
            arr = semgrep.get("findings", {}).get("results", [])
            for f in arr:
                cid = f.get("check_id", "unknown")
                sev = (f.get("extra", {}) or {}).get("severity", "INFO")
                msg = (f.get("extra", {}) or {}).get("message", "")
                path = f.get("path", "")
                line = (f.get("start", {}) or {}).get("line", "-")
                results.append(f"<li><strong>[{escape(sev)}]</strong> {escape(cid)} - {escape(msg)}<br><code>{escape(path)}:{escape(str(line))}</code></li>")
        if results:
            semgrep_html = f"<div>命中条目：{len(results)}</div><ol>{''.join(results)}</ol>"
        else:
            semgrep_html = "<div style='color:#2aa198'>未命中本地规则。</div>"

    # Dynamic
    if not dynamic:
        dynamic_html = "<div class='text-muted'>未执行</div>"
    elif dynamic.get("available") is False:
        extra = dynamic.get("tools")
        dynamic_html = f"<div style='color:#b58900'>动态检测不可用：{escape(dynamic.get('reason',''))} {escape(str(extra)) if extra else ''}</div>"
    else:
        compile_html = ""
        if dynamic.get("compile"):
            c = dynamic["compile"]
            compile_html = (
                "<div class='mb-2'>"
                "<div style='font-weight:600'>Compile</div>"
                f"<div>returncode: {escape(str(c.get('returncode')))}</div>"
                f"{_pre(c.get('stderr') or c.get('stdout') or '')}"
                "</div>"
            )
        run_html = "<div class='text-muted'>未运行（可能编译失败）</div>"
        if dynamic.get("run"):
            r = dynamic["run"]
            run_html = (
                "<div class='mb-2'>"
                "<div style='font-weight:600'>Run</div>"
                f"<div>returncode: {escape(str(r.get('returncode')))}</div>"
                f"<div>time: {escape(str(r.get('execution_time')))}s, "
                f"cpu(avg/max): {escape(str(r.get('avg_cpu_usage')))}/{escape(str(r.get('max_cpu_usage')))}, "
                f"mem(avg/max MB): {escape(str(r.get('avg_mem_usage_mb')))}/{escape(str(r.get('max_mem_usage_mb')))}</div>"
                "<div class='mt-1'>STDOUT</div>"
                f"{_pre(r.get('stdout',''))}"
                "<div>STDERR</div>"
                f"{_pre(r.get('stderr',''))}"
                "</div>"
            )
        dynamic_html = compile_html + run_html

    # AI prediction
    if not ai:
        ai_html = "<div class='text-muted'>未提供</div>"
    elif ai.get("available") is False:
        ai_html = f"<div style='color:#b58900'>{escape(ai.get('reason','模型未就绪'))}</div>"
    else:
        ai_html = _pre(ai)

    style = """
    <style>
      body{font-family: -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,'PingFang SC','Hiragino Sans GB','Microsoft Yahei',sans-serif; padding: 24px;}
      h1{font-size: 22px;margin-bottom: 12px;}
      h2{font-size: 18px;margin: 18px 0 8px;}
      .card{border:1px solid #e1e3e8;border-radius:6px;margin:12px 0;}
      .card-header{background:#f6f8fa;border-bottom:1px solid #e1e3e8;padding:8px 12px;font-weight:600;}
      .card-body{padding:12px;}
      .small{font-size:12px;color:#6a737d;}
    </style>
    """

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>代码缺陷检测报告</title>
{style}
</head>
<body>
  <h1>代码缺陷检测报告</h1>

  <div class="card">
    <div class="card-header">Static Analysis</div>
    <div class="card-body">
      <h2>Linters (Python)</h2>
      {linters_html}
      <h2>Semgrep (多语言规则)</h2>
      {semgrep_html}
    </div>
  </div>

  <div class="card">
    <div class="card-header">Dynamic Analysis</div>
    <div class="card-body">
      {dynamic_html}
    </div>
  </div>

  <div class="card">
    <div class="card-header">AI Prediction</div>
    <div class="card-body">
      {ai_html}
    </div>
  </div>

  <div class="small">本报告由系统自动生成，供安全评估与研究使用。</div>
</body>
</html>"""
    return html
