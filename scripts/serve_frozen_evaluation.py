"""Serve a read-only evaluation progress page without exposing weights or data."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>YCB 冻结教师评估</title><style>
body{font:16px system-ui;background:#f4f6f8;color:#152332;
margin:32px auto;max-width:1100px;padding:0 20px}
h1{font-size:26px}p{line-height:1.7}progress{width:100%;height:22px}
.cards{display:flex;gap:18px;flex-wrap:wrap}.card{background:white;border-radius:10px;padding:20px;flex:1;min-width:160px}
.card strong{font-size:29px;display:block;margin-top:8px}
table{width:100%;background:white;border-collapse:collapse}
th,td{padding:9px 12px;border-bottom:1px solid #e5e9ed;text-align:left}small{color:#536273}
a{color:#1759aa}#error{color:#ab3021}.scroll{max-height:600px;overflow:auto}
</style><h1>YCB 冻结教师评估</h1>
<p>第2000更新教师 · 原接近控制 · 每场最多30秒 · 目标10厘米内连续保持2秒<br>
79种物体 × 3个尺度 × 5次随机摆放。CPU参考环境；GPU上的多姿态训练继续运行。</p>
<p id="state">正在读取进度…</p><progress id="progress" value="0" max="1185"></progress>
<div class="cards"><div class="card">已完成场景<strong id="done">—</strong></div>
<div class="card">有效场景成功率（未完成时为暂计）<strong id="rate">—</strong></div>
<div class="card">初始化／仿真错误<strong id="errors">—</strong></div></div>
<p id="detail"></p><p id="error"></p>
<p><a href="/per_object_scale.csv">下载逐物体／尺度结果 CSV</a> ·
<a href="/protocol.json">评估设置</a></p>
<p>下表分尺度报告30秒场景成功率。5次复测中“曾成功过”的物体覆盖数另计，不能当作单次成功率。</p>
<div class="scroll"><table><thead><tr><th>物体</th><th>尺度</th><th>完成／计划</th>
<th>成功／有效</th><th>成功率</th><th>错误</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p><small>这是本项目教师评估；论文的精确对象清单和采样设置未公开，不能直接等同于原论文结果。</small></p>
<script>
const pct=x=>x===null?'—':(100*x).toFixed(1)+'%';
async function refresh(){try{
let r=await fetch('/status.json',{cache:'no-store'});
if(!r.ok)throw Error(r.status);let s=await r.json();
let state={prepared:'待启动',running:'评估运行中',complete:'评估已完成',
failed:'评估异常停止',incomplete:'评估未完成'}[s.state]||s.state;
document.getElementById('state').textContent=state+' · 更新于 '+s.updated_local;
document.getElementById('progress').value=s.completed;document.getElementById('progress').max=s.planned;
document.getElementById('done').textContent=s.completed+' / '+s.planned;
document.getElementById('rate').textContent=pct(s.window_success_rate);
document.getElementById('errors').textContent=s.errors;
document.getElementById('detail').textContent='有效场景成功 '+s.successes+' / '+s.valid+
'；多次复测中曾成功的物体 '+s.ever_grasped_objects+' / '+s.total_objects+'。';
document.getElementById('error').textContent=s.fatal_error||'';
let body=document.getElementById('rows');body.replaceChildren();
for(let v of s.per_variant){let row=document.createElement('tr');
for(let x of [v.object_id,v.scale,v.completed+' / '+v.planned,
v.successes+' / '+v.valid,pct(v.success_rate),v.errors]){
let td=document.createElement('td');td.textContent=x;row.append(td)}body.append(row)}
}catch(e){document.getElementById('error').textContent='暂时无法读取进度：'+e.message}}
refresh();setInterval(refresh,10000);
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, root, **kwargs):
        self.root = root
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        allowed = {
            "/status.json": ("status.json", "application/json"),
            "/protocol.json": ("protocol.json", "application/json"),
            "/per_object_scale.csv": ("per_object_scale.csv", "text/csv"),
        }
        if path == "/":
            body, mime = PAGE.encode(), "text/html"
        elif path in allowed:
            name, mime = allowed[path]
            try:
                body = (self.root / name).read_bytes()
            except FileNotFoundError:
                self.send_error(404)
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    root = args.output.resolve()
    if not (root / "protocol.json").is_file():
        parser.error("Evaluation protocol required")
    server = ThreadingHTTPServer(("0.0.0.0", args.port), partial(Handler, root=root))
    print(f"Evaluation page listening on port {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
