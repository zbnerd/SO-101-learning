"""Render the held-out RGB predictions locally. The resulting HTML contains private data."""
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from phase110_clips import OUT, ROOT


def image(pair):
    buffer = BytesIO()
    Image.fromarray(np.concatenate(pair.transpose(0, 2, 3, 1), axis=1)).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def collect(root):
    cfg = json.loads((OUT/'rgb_design.json').read_text())
    with np.load(root/'clips.npz') as src, np.load(root/'example_rgb.npz') as cam, \
            np.load(root/'example_state.npz') as state:
        mask = np.isin(src['episode'], cfg['cohorts']['held'])
        ep = src['episode'][mask]
        for key in np.unique(ep):
            assert (np.diff(src['time'][mask][ep == key]) == 15).all()
        for sample in (cam, state):
            assert np.array_equal(sample['episode'], ep)
            assert np.array_equal(sample['target'], src['y'][mask])
            assert np.array_equal(sample['q'], src['q'][mask])
        assert (src['split'][mask] == 'validation').all()
        series = np.stack([cam['target'], state['output'], cam['output']], axis=1)
        assert np.isfinite(series).all() and series.shape == (len(ep), 3, 30, 6)
        scenes = {}
        for key, pixels, curves in zip(ep, src['rgb'][mask], series):
            scene = scenes.setdefault(str(key), [])
            scene.append([image(pixels), np.rint(curves * 1000).astype(int).tolist()])
        return scenes


def main(root, dest):
    if dest.resolve().is_relative_to(ROOT) or dest.suffix != '.html':
        raise ValueError('Specify an HTML output outside the repository')
    scenes = collect(root)
    dest.write_text(PAGE.replace('__DATA__', json.dumps(scenes, separators=(',', ':'))), encoding='utf8')
    print(len(scenes), 'episodes', sum(map(len, scenes.values())), 'windows')


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 · 카메라에서 관절 명령까지</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#122f46;background:#f1f5f8;font:16px/1.55 system-ui,sans-serif;word-break:keep-all}
main{max-width:1060px;padding:30px 4%;margin:auto}h1{font-size:clamp(21px,4vw,32px);margin:7px 0 0}
small{font-weight:700;letter-spacing:.08em;color:#087060}p{color:#475e70;margin:9px 0 20px}
section,article{padding:16px;background:white;border-radius:10px;border:1px solid #d5e0e8}
section{display:grid;grid-template-columns:276px auto;align-items:center;gap:26px}
img{display:block;width:100%;image-rendering:pixelated;border-radius:4px}
.caps{display:flex;justify-content:space-around;color:#344f61;font-weight:bold;margin:5px 0}
select,button{border:1px solid #a8bcc9;background:white;color:#183752;border-radius:6px;padding:5px 11px;font:inherit;cursor:pointer}
button:disabled{opacity:.4}#slider{width:100%;accent-color:#087060}
#bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px}
#scores{font-variant-numeric:tabular-nums;margin-top:14px;font-weight:600}
#legend{display:flex;flex-wrap:wrap;gap:20px;margin:20px 0 12px}
#grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
article{padding:9px 14px}svg{display:block;width:100%;font:13px system-ui;fill:#576f80}
@media(max-width:700px){section,#grid{grid-template-columns:1fr}img,.caps{max-width:300px;margin:auto}section{gap:16px}}
</style><main>
<small>SO-101 &nbsp; / &nbsp; 실물 시연 18개 · 비공개</small>
<h1>지금 본 장면에서 다음 1초를 예측하면</h1>
<p>시연을 선택하고 시점을 옮겨 보세요. 모델이 본 두 영상과 최근 0.5초의 관절 이력으로 다음 30개 명령을 한 번에 생성했습니다.</p>
<section><div><img id="pair" alt="왼쪽은 상단 영상, 오른쪽은 손목 영상">
<div class="caps"><span>상단</span><span>손목</span></div></div>
<div><div id="bar"><label>시연 <select id="ep"></select></label><button id="prev">이전</button><button id="next">다음</button></div>
<label id="time" for="slider"></label><input id="slider" type="range" min="0" step="1">
<div id="scores"></div></div></section>
<div id="legend"><b style="color:#182e48">━ 시연 명령</b>
<label style="color:#b55123"><input checked id="show" type="checkbox"> ┄ 관절만 사용</label>
<b style="color:#00806d">━ 관절 + 영상</b></div><div id="grid"></div>
<p>가로축은 예측 시점부터의 시간, 세로축은 데이터셋 고유 명령 단위입니다. 축마다 세로 범위가 다릅니다.
영상은 실제 입력 크기인 32×24픽셀을 확대했습니다. 시연 하나당 가운데 구간부터 표시하며 770구간 모두 확인할 수 있습니다.
수치는 소수 셋째 자리로 반올림했습니다. 안착 성공이나 충돌 안전성을 평가한 화면은 아닙니다. 실기 제어에는 사용하지 마세요.</p>
</main><script>
const data=__DATA__;
const get=id=>document.getElementById(id), ep=get('ep'), slider=get('slider');
const axes=['어깨 좌우 회전','어깨 들어올리기','팔꿈치 굽힘','손목 굽힘','손목 회전','집게'];
const colors=['#182e48','#b55123','#00806d'];
function graph(paths,j){
 const seq=paths.map(curve=>curve.map(p=>p[j]/1000));
 const top=Math.max(...seq.flat()), bottom=Math.min(...seq.flat());
 const gap=Math.max(0.5,(top-bottom)*0.09), hi=top+gap, lo=bottom-gap;
 let svg='<article><strong>'+axes[j]+'</strong><svg viewBox="0 0 410 159" role="img" aria-label="'+axes[j]+' 명령 변화">';
 for (const f of [0,.5,1]){
  let y=13+117*f;
  svg+='<path stroke="#d5e0e8" d="M57 '+y+' H389"/><text x="51" y="'+(y+4)+'" text-anchor="end">'+(hi-(hi-lo)*f).toFixed(1)+'</text>';
  svg+='<text x="'+(57+332*f)+'" y="151" text-anchor="middle">'+f+'초</text>';
 }
 for (const k of [0,1,2]){
  if(k===1&&!get('show').checked)continue;
  const d=seq[k].map((v,i)=>(57+332*(i+1)/30)+','+(13+117*(hi-v)/(hi-lo))).join(' ');
  svg+='<polyline fill="none" stroke="'+colors[k]+'" stroke-width="2.5" '+(k===1?'stroke-dasharray="5 4"':'')+' points="'+d+'"/>';
 }
 return svg+'</svg></article>';
}
function render(){
 const list=data[ep.value], i=Number(slider.value), [pair,p]=list[i];
 get('pair').src='data:image/png;base64,'+pair;
 get('prev').disabled=i===0;get('next').disabled=i===list.length-1;
 get('time').textContent='구간 '+(i+1)+' / '+list.length+' · 첫 유효 구간부터 '+(i/2).toFixed(1)+'초';
 const err=k=>p[k].flat().reduce((s,v,t)=>s+Math.abs(v-p[0][Math.floor(t/6)][t%6]),0)/180000;
 get('scores').textContent='이 구간의 절대오차 평균  ·  관절 '+err(1).toFixed(3)+'  /  영상 포함 '+err(2).toFixed(3);
 get('grid').innerHTML=axes.map((_,j)=>graph(p,j)).join('');
}
for (const key of Object.keys(data))ep.add(new Option(key,key));
ep.onchange=()=>{slider.max=data[ep.value].length-1;slider.value=Math.floor(data[ep.value].length/2);render()};
get('prev').onclick=()=>{slider.stepDown();render()};get('next').onclick=()=>{slider.stepUp();render()};
slider.oninput=get('show').onchange=render;ep.onchange();
</script></html>"""

if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
