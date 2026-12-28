"""Figures are calculated from the public CSV ledgers. No model or sensor access."""
import json
import numpy as np
from matplotlib.patches import Rectangle
from phase109_firstplot import page, label, chart, ink, dim, navy, teal, red, plt
from phase110_data import OUT, read

selected = json.loads((OUT/'freeze.json').read_bytes())['chosen']


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=144,facecolor='white')
    plt.close(fig)


def comparison():
    fig,b = page('접촉을 놓친 횟수와 접촉 없이 거부한 횟수',
                 '새 배치 1,600개   ·   어깨 회전 12,800개와 안착 위치 3,200건을 따로 판정   ·   팔 동작은 실행하지 않음')
    tab = {(r['task'],r['model']):r for r in read(OUT/'test_scores.csv')}
    for i,(title,task,choices) in enumerate([
        ('어깨와 통 벽   /   접촉 262개, 비접촉 12,538개','pan',
         [('122 mm 기준','nominal122',''),('외곽선 추정','rim',''),('CNN  0.5','cnn',''),('CNN  검증 기준','cnn','val_')]),
        ('안착 위치, 카메라 두 대   /   장애물 1,600건, 빈 바닥 1,600건','dual',
         [('4.5 mm 단독','hole45',''),('4.5 mm + 돌출','floor_rule',''),('높이 PointNet  0.5','fourier',''),
          ('높이 PointNet  검증 기준','fourier','val_')])]):
        y = .755-.34*i
        label(b,.047,y,title,12.5,ink,True,'left')
        if not i:
            label(b,.488,y,'놓친 접촉',12,red,True)
            label(b,.795,y,'비접촉 거부',12,teal,True)
        entries = [(s,*[int(tab[task,k][prefix+key]) for key in ('misses','false_stops')])
                   for s,k,prefix in choices]
        for j,(s,miss,stop) in enumerate(entries):
            row = y-.062*(j+1)
            label(b,.054,row,s,11.7,navy,'검증' in s,'left')
            for x,c,v,maximum in [(.348,red,miss,max(a[1] for a in entries)),
                                  (.657,teal,stop,max(a[2] for a in entries))]:
                b.add_patch(Rectangle((x,row-.015),.21,.03,color='#ecf2f6'))
                if v:
                    b.add_patch(Rectangle((x,row-.015),.21*v/maximum,.03,color=c))
                label(b,x+.265,row,f'{v:,}',12,c,True,'right')
    label(b,.047,.068,'막대는 각 과제의 열별 최댓값 기준입니다. 검증 기준은 검증군에서 접촉을 모두 검출한 가장 높은 점수 경계입니다.',11,dim,False,'left')
    finish(fig,'errors')


def curves():
    fig,b = page('선택된 신경망의 학습 손실과 검증 손실',
                 '곡선이 낮을수록 오차가 작습니다. 세로축은 로그 눈금이며 어깨와 안착의 손실 정의가 다릅니다.')
    rows = read(OUT/'curves.csv')
    for j,(task,caption) in enumerate([('pan','어깨 회전  ·  CNN'),('top','상단  ·  높이 PointNet'),('dual','두 시점  ·  높이 PointNet')]):
        x = .064+j*.32
        label(b,x+.126,.76,caption,13,navy,True)
        ax = chart(fig,[x,.305,.25,.397])
        for seed,ls in [('110','-'),('2110','--')]:
            v = [r for r in rows if r['task']==task and r['arch']==selected[task] and r['seed']==seed]
            for key,color in [('train',navy),('val',teal)]:
                a = [float(r[key]) for r in v]
                ax.plot(np.arange(1,len(a)+1),a,lw=2,ls=ls,color=color)
                if key=='val':
                    k = np.argmin(a)
                    ax.scatter([k+1],[a[k]],color=red,edgecolor='white',s=58,zorder=4)
        ax.set(yscale='log',ylim=(.003,1.),xticks=[1,6,12,18,24] if task=='pan' else [1,3,6,9,12])
        ax.minorticks_off()
        ax.set_yticks([.005,.01,.05,.1,.5,1],['.005','.01','.05','.1','.5','1'])
        label(b,x+.127,.235,'학습 반복 횟수  (epoch)',10.5,dim)
    for x,c,s in [(.12,navy,'학습 손실'),(.265,teal,'검증 손실'),(.48,red,'점은 선택한 체크포인트'),(.79,dim,'실선은 시드 110, 점선은 2110')]:
        label(b,x,.126,s,12,c,True)
    finish(fig,'curves')


def visibility():
    fig,b = page('같은 1,600개 배치에서 장애물을 놓친 이유',
                 '통을 비운 장면과 장애물을 넣은 장면을 한 쌍으로 비교했습니다. 두 조건의 카메라 잡음과 다른 물체는 같습니다.')
    tab = {r['task']:r for r in read(OUT/'visibility.csv') if r['split']=='test'}
    for x,caption in [(.175,'높이 PointNet  ·  0.5'),(.415,'영상이 동일'),(.59,'샘플링 후 동일'),(.77,'입력 차이 남음'),(.916,'누락 합계')]:
        label(b,x,.723,caption,12,dim,True)
    for j,(task,title) in enumerate([('top','상단 한 대'),('dual','상단과 경사 두 대')]):
        y = .599-.142*j
        b.add_patch(Rectangle((.047,y-.061),.91,.122,color=['#f0f4f8','#e4f3f1'][j]))
        label(b,.078,y,title,15,navy,True,'left')
        for x,k in zip((.415,.59,.77,.916),('blind','sampling','distinct','misses')):
            label(b,x,y,tab[task][k],21,red if k=='misses' else ink,True)
    records = [r for r in read(OUT/'missed_floor.csv') if r['split']=='test' and r['task']=='dual']
    r, = [r for r in records if r['reason']=='distinct']
    label(b,.055,.296,f"영상이 같은 {tab['dual']['blind']}쌍은 관측만으로 장애물 유무를 구별할 수 없습니다.",14,teal,True,'left')
    label(b,.055,.205,f"차이가 남은 한 건   ·   시드 {r['seed']}   /   장애물 한 변 {float(r['insert_mm']):.2f} mm   /   변화 {r['pixels']}픽셀   /   점 {r['changed_rows']}개 차이   /   위험 점수 {float(r['prob']):.4f}",12,ink,False,'left')
    label(b,.055,.109,'영상이 같아도 두 경우에 모두 정지할 수 있습니다. 이때 빈 바닥에서도 정지하는 비용이 생깁니다.',11.5,dim,False,'left')
    finish(fig,'visibility')


if __name__=='__main__':
    comparison()
    visibility()
    curves()
