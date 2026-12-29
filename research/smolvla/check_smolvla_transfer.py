"""SO-101 Multicolor 2k vs 8k. Run in VS Code.
Default: inspect local files on CPU. --fresh: also rerun both policies in MuJoCo on CUDA.
No downloads, training, test split evaluation or modifications to the original artifacts.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path.home() / "SO-101-learning"
SCRIPTS = ROOT / "research" / "smolvla"
sys.path.insert(0, str(SCRIPTS))
OUT = ROOT / "outputs"
MC = OUT / "smolvla_multicolor_8k"
BASE = SCRIPTS / "pretrained_model"
FINAL = MC / "fit_20261229_020656_866049" / "step_008000" / "pretrained_model"
VAL = MC / "val_20261229_025915_205193" / "eval.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def normalizers(model):
    from safetensors import safe_open
    stats = {}
    for path in sorted(model.glob("policy_preprocessor*.safetensors")):
        with safe_open(str(path), framework="np") as f:
            for key in f.keys():
                if key in {"action.mean", "action.std", "observation.state.mean", "observation.state.std"}:
                    stats[key] = np.asarray(f.get_tensor(key), dtype=float).reshape(6).copy()
    require(len(stats)==4, f"저장된 정규화 통계 누락 {model}")
    return stats


def inspect_stats(meta, old, new, dest):
    import pyarrow.parquet as pq
    hf = Path(os.environ.get("HF_HOME", Path.home()/".cache"/"huggingface"))
    cache = Path(os.environ.get("HF_LEROBOT_HOME", hf/"lerobot"))/"hub"
    local = cache/"datasets--caspar--so101_multicolor_sim"/"snapshots"/meta["revision"]
    src = local/"data"/"chunk-000"/"file-000.parquet"
    columns = ["episode_index","observation.state","action"]
    train = list(meta["train_episodes"])
    held = {e for field in ["val_episodes","test_episodes"] for group in meta[field].values() for e in group}
    require(len(set(train))==135 and not set(train)&held, "학습 분할 오류")
    ds = pq.read_table(src, columns=columns, filters=[("episode_index","in",train)], use_threads=False)
    ids, counts = np.unique(ds["episode_index"].to_numpy(), return_counts=True)
    require(set(ids)==set(train) and np.all(counts==172), "학습 프레임 수 불일치")
    names = read(local/"meta"/"info.json")["features"]["action"]["names"]
    require(len(names)==6, "관절 수 불일치")
    rows = []
    for key in columns[1:]:
        x = np.asarray(ds[key].to_pylist(), dtype=float)
        mu, sd = x.mean(axis=0), x.std(axis=0)
        a, b = new[key+".mean"], new[key+".std"]
        require(np.isfinite([mu,sd,a,b]).all() and np.all(sd>0) and np.all(b>0), "정규화 통계 이상")
        ratio = b/sd
        offset = (a-mu)/sd
        reused = all(np.array_equal(new[key+s],old[key+s]) for s in (".mean",".std"))
        print(f"{key} 2k와 8k 통계 동일 {reused}")
        print("  저장 표준편차 / 학습 데이터 표준편차", np.round(ratio,4))
        print("  평균 차이 / 학습 데이터 표준편차   ", np.round(offset,4))
        for i,name in enumerate(names):
            rows.append(dict(feature=key,joint=name,mean_train=mu[i],std_train=sd[i],
                             mean_2k=old[key+".mean"][i],std_2k=old[key+".std"][i],
                             mean_8k=a[i],std_8k=b[i],std_ratio=ratio[i],mean_offset_sd=offset[i]))
    write_csv(dest/"normalization.csv",rows)
    print("비율 1, 평균 차이 0에 가까우면 훈련 분포와 비슷합니다. 차이만으로 오류를 확정할 수 없습니다.")


def load_trace(folder, source):
    with np.load(folder/"trace.npz",allow_pickle=False) as z:
        dt, rows = float(z["dt"]),json.loads(z["rows"].item())
        ctrl,q = z["ctrl"],z["q"]
    require(dt==0.002 and ctrl.shape==(15,240,6) and q.ndim==3 and q.shape[:2]==(15,6001)
            and q.shape[2]>=6 and np.isfinite(ctrl).all() and np.isfinite(q).all(), "기록 형식 오류")
    require(len(rows)==len(source)==15, "시나리오 개수 오류")
    for r,s in zip(rows, source, strict=True):
        require(all(str(r[k])==str(s[k]) for k in ("layout","task","requested","stride","noise_seed")),
                "기준 시나리오 또는 추론 시드 불일치")
    return ctrl,q,rows


def rms(a):
    return float(np.rad2deg(np.sqrt(np.mean(np.square(a.astype(float))))))


def compare(a,b,path,description):
    ctrl1,q1,r1 = a
    ctrl2,q2,r2 = b
    require(q1.shape==q2.shape and np.array_equal(q1[:,0],q2[:,0]), "초기 상태가 달라 비교를 중단합니다.")
    dc = ctrl2.astype(float)-ctrl1
    dq = q2[:,:,:6]-q1[:,:,:6]
    rows = []
    for i in range(15):
        rows.append(dict(scenario=i+1,layout=r1[i]["layout"],color=r1[i]["requested"],
              identical_command=int(not dc[i].any()),identical_joints=int(not dq[i].any()),
              arm_ctrl_diff_deg=rms(dc[i,:,:5]),jaw_ctrl_diff_deg=rms(dc[i,:,5]),
              first50_arm_ctrl_diff_deg=rms(dc[i,:50,:5]),arm_q_diff_deg=rms(dq[i,:,:5]),
              jaw_q_diff_deg=rms(dq[i,:,5]),max_abs_q_diff_deg=np.rad2deg(abs(dq[i])).max(),
              success_a=r1[i]["success"],success_b=r2[i]["success"]))
    write_csv(path,rows)
    print(description)
    print("  6축 명령 완전 동일",sum(r["identical_command"] for r in rows),"/15")
    print("  6축 궤적 완전 동일",sum(r["identical_joints"] for r in rows),"/15")
    print(f"  실측 차이 RMS   팔 {rms(dq[:,:,:5]):.6g}°   집게 {rms(dq[:,:,5]):.6g}°")
    print(f"  첫 50명령 팔 차이 RMS {rms(dc[:,:50,:5]):.6g}°")


def report(tag,t):
    rows = t[2]
    print(tag, "안착",sum(int(r["target_placed"]) for r in rows),
          "충돌 시도",sum(int(r["collision"]) for r in rows),
          "무충돌 안착",sum(int(r["success"]) for r in rows),"/15")


def locate(v, model, xml):
    key = v.cache_folder(v.DEFAULT_RUN,model,xml,Path(".")).name
    files = []
    for root in [v.CACHE_BASE,OUT/"smolvla_8k_replay"]:
        if root.is_dir():
            files.extend(root.glob(f"**/{key}/trace.npz"))
    return max(files,key=lambda f:f.stat().st_mtime_ns).parent if files else None


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fresh",action="store_true",help="CUDA로 두 모델의 15개 시나리오를 새로 계산")
    args=cli.parse_args()
    models={"2k":BASE,"8k":FINAL}
    meta=read(FINAL/"multicolor_run.json")
    require(meta["multicolor_step"]==8000 and meta["dataset"]=="caspar/so101_multicolor_sim","모델 설정 확인 필요")
    dest=OUT/"smolvla_transfer_check"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    print("진단 결과",dest)
    print("모델 파일 확인 중",flush=True)
    hashes={k:digest(p/"model.safetensors") for k,p in models.items()}
    print("2k 원본 해시 일치",hashes["2k"]==meta["base_sha256"])
    if VAL.is_file():
        print("8k 검증 당시 해시 일치",hashes["8k"]==read(VAL)["weights_sha256"])
    print("두 가중치 파일의 바이트 동일",hashes["2k"]==hashes["8k"])
    print("파일이 달라도 학습된 행동의 차이는 별도로 확인해야 합니다.")
    (dest/"weights.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    try:
        inspect_stats(meta,normalizers(BASE),normalizers(FINAL),dest)
    except (FileNotFoundError,ImportError,KeyError,ValueError) as exc:
        print("통계 비교 생략",exc)

    import view_smolvla_15 as v
    plan=v.load_plan(v.DEFAULT_RUN)
    xml=v.robot_path(plan[0]["arguments"].get("robot_xml"))
    saved={}
    for k,model in models.items():
        folder=locate(v,model,xml)
        print(k,"경로와 메타데이터가 일치하는 기록",folder or "없음")
        if folder:
            saved[k]=load_trace(folder,plan[2])
            report(k,saved[k])
    if len(saved)==2:
        compare(saved["2k"],saved["8k"],dest/"saved.csv","기존 2k와 8k 재생 기록 비교")
    elif not args.fresh:
        print("저장된 한 쌍이 없습니다. --fresh 옵션으로 새 비교를 할 수 있습니다.")
    if args.fresh:
        import torch
        m=v.build_world(xml)
        fresh={}
        for k,model in models.items():
            folder=dest/k
            folder.mkdir()
            policy=v.Policy(model)
            try:
                v.regenerate(m,policy,plan,folder)
            finally:
                del policy
                gc.collect()
                torch.cuda.empty_cache()
            fresh[k]=load_trace(folder,plan[2])
            report("새 "+k,fresh[k])
        compare(fresh["2k"],fresh["8k"],dest/"fresh.csv","같은 배치와 시드로 새로 계산한 2k와 8k 비교")
        if "8k" in saved:
            for k,t in fresh.items():
                compare(saved["8k"],t,dest/f"saved8k_vs_{k}.csv",f"이전에 본 8k와 새 {k} 비교")
    print("완료",dest)


if __name__=="__main__":
    main()
