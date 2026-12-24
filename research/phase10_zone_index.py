"""Generate the public scalar-artifact index. Never enumerate local Kaggle caches."""
from pathlib import Path
from phase10_zone_cpu import ROOT, OUT, load

GITHUB='https://github.com/zbnerd/SO-101-learning/blob/main/'
DEST=ROOT/'reports/phase10_spatial_index.md'
DESCRIPTIONS=dict(bank='신규 관측 수집',book='학습 노트북 빌드',collect='원격 검증 및 회수',
    control='관측 이동의 이중 확인',cpu='배정 및 실행본 작성',dual='수동 DDP 훈련',dual_report='DDP 지표 검산',
    encoder='동결 Diffusion 영상 대조',fit='CPU 학습',freeze='독립 평가 동결',graph='장면 그래프',
    loop='폐루프 물리 실행',map='공간 추정',models='예측 및 사전 검사 집계',net='신경망 구조',
    outcomes='동일 배치 검정',policy='관측과 운반 재계획',recheck='DDP 경로 사전 검사',replay='물리 기록 재생',
    report='초기 진단 집계',roll='동일 초기 상태 분기',route='관측 경유점 학습',search='우선순위와 대안 탐색',
    sweep='동일 예산 비교',verify='DDP 체크포인트 검산',verify_book='검산 노트북',viewer='후보 비교 Viewer',
    views='정지 카메라 대조',index='산출물 색인',trials='전체 종료 기록',angles='자세 후보',poses='T5 계획 위치',
    looks='이동 시도',receipts='물리 표본과 보관 해시',events='FSM 전이',requests='인식과 계획 요청',
    choices='선택 및 거부',runtime='실행 환경',scenes='장면',stations='정지 관측',maps='공간 추정',
    snapshots='체크포인트 해시',scores='대안 오차',curves='학습 및 검증 곡선',initial='출발 검사',
    quality='분류 지표',forecast='승인 및 확인 예측',display='표시용 요약',grid='점유 셀 분류',
    run='원격 파일 목록과 검증 해시',parents='초기 상태',proposals='제안별 승인 근거',budgets='탐색 예산',
    routes='경유점 검사',tree='탐색 트리',safety='위험 대조',ranking='고정 비용과 학습 순서',
    trajectory='궤적 검사 비교',budget='후보 수와 통과율',loss='손실 검산',changes='시드별 전환',
    paired='대응 검정',failures='실패 분포',metrics='단계별 집계',evaluation='독립 평가 고정 조건',
    occupancy='공간 지표',gate='출발과 경로 검사',cases='거부 지점',sweep_results='사전 검사 결과',
    training='학습 기록',candidates='생성 후보 오차',preview='명령 없는 사전 검사',views_log='시점 이력')


def describe(p):
    stem=p.stem.removeprefix('phase10_zone_')
    if p.name=='views.csv':
        return DESCRIPTIONS['views_log']
    if p.parent==OUT:
        return '수동 GPU 저장본' if stem.startswith('zo-dual') else '설정 및 배정'
    if stem.endswith('_loop'):
        return '폐루프 도달 건수'
    return DESCRIPTIONS.get(stem,DESCRIPTIONS.get(stem.split('_')[-1],stem))


def render():
    text=['# Phase 10.7·10.8 재현 자료','',
          '[연구 보고서](phase10_spatial.md) · [의사 결정](../DECISIONS.md) · [기능별 판정](../CAPABILITY_MATRIX.md)','',
          '## 비공개 Kaggle 버전','',
          '각 버전의 원격 출력은 `/kaggle/working/` 기준이다. 비공개 센서 원본과 모델은 해당 버전에 보관한다. run.json의 outputs에서 개별 원격 경로를 확인할 수 있다.','']
    for f in sorted(OUT.glob('zo-*/run.json')):
        a=load(f)
        text.append(f"- [{f.parent.name} v{a['version']}](https://www.kaggle.com/code/{a['id']}/versions/{a['version']}) · [원격 파일 {len(a['outputs'])}개](../{f.relative_to(ROOT)})")
    text+=['- [T4 준비 v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-dual/versions/1) · [사용자 실행 v2](https://www.kaggle.com/code/geekdele/so101-rpl-zo-dual/versions/2) · [GPU 파일](../results/phase10-spatial-v1/zo-dual-v2.json)']
    docs=['AGENTS.md','DESIGN.md','EXPERIMENTS.md','RESEARCH_SUMMARY.md','GAP_ANALYSIS.md','DECISIONS.md',
          'CAPABILITY_MATRIX.md','PIPELINE.md','reports/phase10_rpl.md','reports/phase10_spatial.md',
          'reports/phase10_spatial_index.md','tests/test_phase10_zone.py']
    sections=[('연구 기록과 테스트',[ROOT/p for p in docs]),('실험 소스',(ROOT/'research').glob('phase10_zone_*.py')),
              ('그래프',(ROOT/'figures/phase10/spatial').glob('*.png')),('실험 배정',OUT.glob('*.json'))]
    sections+=[(p.name,[f for f in p.iterdir() if f.suffix in {'.csv','.json'}]) for p in sorted(OUT.iterdir()) if p.is_dir()]
    for title,files in sections:
        text.extend(['',f'## {title}','','| 용도 | 로컬 절대 경로 | GitHub |','|---|---|---|'])
        for f in sorted(files):
            assert f.is_file() or f==DEST
            text.append(f'| {describe(f)} | `{f}` | [{f.name}]({GITHUB}{f.relative_to(ROOT)}) |')
    DEST.write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    render()
