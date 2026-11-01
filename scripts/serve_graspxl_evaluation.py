"""Read-only progress page for unseen GraspXL object evaluation."""

from scripts import serve_frozen_evaluation as dashboard

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GraspXL 冻结教师泛化测试</title><style>
body{font:16px system-ui;color:#152332;background:#f4f6f8;max-width:1100px;
margin:32px auto;padding:0 20px}p{line-height:1.8}h1{font-size:26px}
.cards{display:flex;gap:16px;flex-wrap:wrap}.card{padding:20px;background:white;
border-radius:10px;flex:1;min-width:160px}.card strong{display:block;font-size:28px;margin-top:8px}
progress{width:100%;height:22px}table{width:100%;border-collapse:collapse;background:white}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #e5e9ed}
.scroll{max-height:600px;overflow:auto}a{color:#1759aa}#error{color:#ab3021}
</style><h1>GraspXL 冻结教师泛化测试</h1>
<p>沿用已完成训练的单姿态教师。固定3028个模型，每个模型一场；保留数据集原有尺寸。<br>
先验证落桌稳定，再随机位置与偏航。每场最多30秒，物体在目标10厘米内连续保持2秒才成功。</p>
<p id="state">正在读取进度…</p><progress id="progress" max="3028" value="0"></progress>
<div class="cards"><div class="card">已完成对象<strong id="done">—</strong></div>
<div class="card">有效场景成功率（完成前为暂计）<strong id="rate">—</strong></div>
<div class="card">初始化／模型／仿真错误<strong id="errors">—</strong></div></div>
<p id="phase"></p><p id="detail"></p><p id="error"></p>
<p><a href="/per_object_scale.csv">逐物体结果 CSV</a> ·
<a href="/protocol.json">评估设置</a> · <a href="http://127.0.0.1:8768/">YCB结果</a></p>
<p>错误对象保留在固定名单中，单独报告，不替换成其他物体。初始化通过不计抓取成功。</p>
<div class="scroll"><table><thead><tr><th>对象</th><th>完成</th><th>成功／有效</th>
<th>错误</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>本地名单为固定seed0抽样；论文的精确测试名单未公开。这是CPU参考环境教师测试。</p>
<script>
const pct=x=>x===null?'—':(100*x).toFixed(1)+'%';
async function refresh(){try{
let r=await fetch('/status.json',{cache:'no-store'});if(!r.ok)throw Error(r.status);
let s=await r.json();let phase=s.phase_counts||{};
let state={prepared:'待启动',running:'测试进行中',complete:'测试执行完成',failed:'测试异常停止'};
document.getElementById('state').textContent=(state[s.state]||s.state)+' · '+s.updated_local;
document.getElementById('progress').value=s.completed;
document.getElementById('progress').max=s.planned;
document.getElementById('done').textContent=s.completed+' / '+s.planned;
document.getElementById('rate').textContent=pct(s.window_success_rate);
document.getElementById('errors').textContent=s.errors;
document.getElementById('phase').textContent='当前准备模型 '+(phase.collision||0)+
'；验证落桌稳定 '+(phase.support||0)+'；严格复位 '+(phase.reset||0)+
'；执行抓取测试 '+(phase.evaluation||0)+'。';
document.getElementById('detail').textContent='已确认抓取成功 '+s.successes+' 个，'+
'有效测试 '+s.valid+' 个；有效场景成功率与完整名单覆盖分开统计。';
document.getElementById('error').textContent=s.fatal_error||'';
let body=document.getElementById('rows');body.replaceChildren();
for(let v of s.per_variant){let row=document.createElement('tr');
for(let x of [v.object_id,v.completed+' / '+v.planned,v.successes+' / '+v.valid,v.errors]){
let td=document.createElement('td');td.textContent=x;row.append(td)}body.append(row)}
}catch(e){document.getElementById('error').textContent='暂时无法读取进度：'+e.message}}
refresh();setInterval(refresh,10000);
</script></html>"""


if __name__ == "__main__":
    dashboard.PAGE = PAGE
    dashboard.main()
