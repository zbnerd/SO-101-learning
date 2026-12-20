"""Render a portable, offline 9u calculator directly from verified aggregate metrics."""
from pathlib import Path
import csv
import json
import math

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-gates-v1"
PAGE=ROOT/"figures/phase09/gates/storage.html"


def coefficients():
    with (DATA/"storage_scale.csv").open() as src:
        rows=list(csv.DictReader(src))
    rates={}
    for r in rows:
        if r["job"]=="chain" and r["n"]=="1000" and r["seconds"]=="30":
            rates[r["method"]]=[float(r[key])/30000 for key in ("GB","max_rate_GB")]
    assert len(rates)==4
    for r in rows:
        if r["job"]!="chain":
            continue
        avg,hi=rates[r["method"]]
        t,n=int(r["seconds"]),int(r["n"])
        assert math.isclose(n*t*avg,float(r["GB"]))
        assert math.ceil(n/math.floor(12/(hi*t)))==int(r["blocks"])
    return rates


HTML="""<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SO-101 · 시연 저장량 계산</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f7;color:#152f3b;font:16px/1.6 system-ui,sans-serif;margin:0}
main{width:min(950px,94%);margin:35px auto}header{display:flex;align-items:center;justify-content:space-between}
small{font-size:13px;letter-spacing:.08em;font-weight:700;color:#166756}h1{font-size:clamp(25px,4vw,36px);margin:5px 0}
section,form{background:white;padding:clamp(16px,3vw,30px);margin:18px 0;border-radius:14px;border:1px solid #e0e6e8}
form,article{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}label{font-size:14px;font-weight:600}
input,select{display:block;width:100%;border:1px solid #b9c7ce;padding:12px;border-radius:7px;margin:6px 0;font:inherit;color:inherit;background:#fafcfc}
article{border-bottom:1px solid #dae2e6;padding-bottom:18px;margin-bottom:20px}strong{display:block;font-size:clamp(20px,3vw,30px);color:#0d7161}
section,output{font-variant-numeric:tabular-nums}section>div{display:grid;grid-template-columns:185px 1fr 114px;gap:10px;align-items:center;margin:14px 0;font-size:14px}
meter{display:block;width:100%;height:25px}b{text-align:right}em{display:block;background:#e6edef;height:14px;border-radius:4px}
i{display:block;border-radius:4px;height:100%;background:#507690}div:nth-of-type(3) i{background:#09806a}div:last-of-type i{background:repeating-linear-gradient(120deg,#9ca7ae,#9ca7ae 5px,#c5ccd1 5px,#c5ccd1 8px)}
footer,p{font-size:14px;color:#49616e}output{display:block;font-weight:600;margin-top:20px}
@media(max-width:610px){form,article{grid-template-columns:1fr}section>div{grid-template-columns:1fr 110px}em{grid-column:1/-1;grid-row:2}}
</style>
<main>
<header><small>SO-101  /  PHASE 9u</small><small>오프라인 계산기</small></header>
<h1>전문가 시연 저장량</h1>
단일 큐브 완료 기록 8건의 230.8초를 기준으로 계산합니다.
<form id="controls">
<label>에피소드 수<input id="episodes" type="number" min="1" step="1" max="1000000" value="1000" required></label>
<label>에피소드 길이<select id="seconds"><option value="30">30초</option><option value="60">60초</option><option value="90">90초</option></select></label>
<label>비교할 여유 공간 (GB)<input type="number" min="0" id="free" step="any" placeholder="직접 입력"></label>
</form>
<section aria-live="polite">
<article>
<span>C 예상 용량<strong id="gb"></strong></span>
<span>12 GB 분할 수<strong id="count"></strong></span>
<span>블록당 최대 시연<strong id="cap"></strong></span>
</article>
<div>A · 원본 배열과 로그<em><i></i></em><b></b></div>
<div>B · NPZ와 원장<em><i></i></em><b></b></div>
<div>C · 참조와 Zstd<em><i></i></em><b></b></div>
<div>D · RGB 재생성 가정<em><i></i></em><b></b></div>
<output id="balance"></output>
</section>
<footer>
<p>본문과 색인을 포함한 C를 기준으로, 시연당 소요량은 완료 표본의 총 바이트를 총 물리 시간으로 나누어 추정합니다. 분할 수는 표본 중 가장 높은 초당 사용량으로 계산합니다. 실제 기록은 블록 메타데이터와 남은 공간을 다시 확인합니다.</p>
<p>60초와 90초는 길이만 바꾼 추정입니다. 재배치·재파지 작업량, 추가 영상, 원본 보존 비용과 별도 학습용 색인은 포함하지 않았습니다. D에서는 상단 RGB 30개 중 6개가 원본과 달라 원본 대체를 기각했습니다.</p>
<p>1 GB = 10⁹바이트 · 출처 results/phase09-gates-v1/storage_scale.csv · 계정이나 네트워크에 연결하지 않습니다.</p>
</footer>
</main>
<script>
const rates=__RATES__;
const get=id=>document.getElementById(id);
const fmt=x=>x.toLocaleString('ko-KR',{minimumFractionDigits:2,maximumFractionDigits:2})+' GB';
function forecast(n,t){
 const values=['raw_A','source_B','pack_C','reconstruct_D'].map(key=>rates[key][0]*t*n);
 const cap=Math.floor(12/(rates.pack_C[1]*t));
 return {values,cap,count:Math.ceil(n/cap)};
}
function update(){
 const ok=get('controls').checkValidity();
 const {values,cap,count}=forecast(Number(get('episodes').value),Number(get('seconds').value));
 document.querySelectorAll('section>div').forEach((row,j)=>{
   row.querySelector('i').style.width=ok?100*values[j]/values[0]+'%':'0%';
   row.querySelector('b').textContent=ok?fmt(values[j]):'—';
 });
 get('gb').textContent=ok?fmt(values[2]):'—';
 get('cap').textContent=ok?cap+'개':'—';
 get('count').textContent=ok?count+'개':'—';
 const free=get('free').value,delta=Number(free)-values[2];
 get('balance').textContent=!ok?'에피소드 수와 여유 공간을 확인하세요.':
   free===''?'여유 공간을 입력하면 C의 예상 사용량과 비교할 수 있습니다.':
   'C 기준 '+fmt(Math.abs(delta))+(delta<0?' 부족':' 여유');
}
get('controls').addEventListener('input',update);
get('controls').addEventListener('submit',e=>e.preventDefault());
update();
</script>
</html>
"""


if __name__=="__main__":
    PAGE.write_text(HTML.replace("__RATES__",json.dumps(coefficients(),allow_nan=False)),encoding="utf-8")
