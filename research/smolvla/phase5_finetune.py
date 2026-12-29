"""Optional paired SmolVLA finetune. Default is a CPU input check only.
Run phase5_paired.py first. To start manually use phase5_finetune.py --train.
Works alongside phase5_paired.py and the existing view_smolvla_15.py.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from tqdm.auto import tqdm
from phase5_paired import v, OUTPUT, REPO, FRAMES, LABELS, COMMON


def get_data(explicit):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if explicit:
        out = explicit.resolve()
    else:
        complete = sorted(OUTPUT.glob("paired_*/ready.json"))
        full = [x for x in complete if v.read_json(x)["layouts"] >= 100]
        v.need(complete, "phase5_paired.py를 먼저 완료하세요.")
        out = (full or complete)[-1].parent
    cfg = v.read_json(out / "ready.json")
    root = out / cfg["dataset"]
    v.need(root.is_dir() and cfg["tasks"] == v.PROMPTS and cfg["repo_id"] == REPO
           and cfg["fps"] == 20 and cfg["frames_per_episode"] == FRAMES, "Phase 5 시범 구성을 확인하세요.")
    print("학습용 시범", root, cfg["episodes"], "개", flush=True)
    ds = LeRobotDataset(REPO, root=root, video_backend="pyav",
                        delta_timestamps={v.ACTION: [i/v.FPS for i in range(50)]})
    v.need(len(ds) == cfg["layouts"] * 3 * FRAMES, "저장본 길이가 다릅니다.")
    return ds, cfg, root


def batch(policy, ds, scene, tick):
    t = policy.torch
    examples = [ds[(3*scene+i)*FRAMES+tick] for i in range(3)]
    texts = [x["task"] for x in examples]
    v.need(texts == [lab.text for lab in LABELS], "배치별 지시문 순서 오류")
    for i, x in enumerate(examples):
        v.need(int(x["episode_index"]) == 3*scene+i and int(x["frame_index"]) == tick
               and not x["action_is_pad"].any().item(), "에피소드 경계 오류")
    def stack(key):
        return t.stack([x[key] for x in examples])
    state, top, wrist, cmd = map(stack, (v.STATE, v.TOP, v.WRIST, v.ACTION))
    v.need(cmd.shape == (3,50,6) and t.isfinite(cmd).all().item(), "명령 형식 오류")
    if tick < COMMON:
        v.need(t.equal(state, state[:1].expand_as(state)), "초기 자세 불일치")
        # Physics, camera pose and pre-encoding pixels are shared in this prefix.
        # Avoid any video compression drift between separately encoded episodes.
        top = top[:1].expand_as(top).contiguous()
        wrist = wrist[:1].expand_as(wrist).contiguous()
        v.need(len(t.unique(cmd.flatten(1), dim=0)) == 3, "세 지시에 대한 정답이 중복됩니다.")
    b = policy.encode(state, top, wrist, texts)
    mu = t.as_tensor(policy.stats["action.mean"])
    std = t.as_tensor(policy.stats["action.std"])
    b[v.ACTION] = ((cmd - mu) / (std + 1e-8)).to(policy.device)
    return b


def lr_at(k, steps, peak):
    warm = min(100, max(1, steps // 10))
    if k <= warm:
        return peak * k / warm
    phase = (k - warm) / (steps - warm)
    return peak * (.55 + .45 * math.cos(math.pi * phase))


def save_model(p, source, out, root, cfg, k, args):
    folder = out / f"step_{k:06d}"
    folder.mkdir()
    temp = folder / "writing"
    p.net.save_pretrained(temp)
    for pat in ("policy_preprocessor*", "policy_postprocessor*"):
        for path in source.glob(pat):
            shutil.copy2(path, temp / path.name)
    shutil.copytree(source / "tokenizer", temp / "tokenizer")
    config = v.read_json(temp / "config.json")
    config.update(vlm_model_name=v.read_json(source / "config.json")["vlm_model_name"],
                  pretrained_path=str(source), push_to_hub=False, optimizer_lr=args.lr,
                  scheduler_warmup_steps=min(100, max(1,args.steps//10)),
                  scheduler_decay_steps=args.steps, scheduler_decay_lr=args.lr*.1)
    v.save_json(temp / "config.json", config)
    meta = v.read_json(source / "train_config.json")
    meta["dataset"].update(repo_id=REPO, root=str(root), episodes=None, streaming=False,
                           revision=None, video_backend="pyav")
    meta.update(policy=config, steps=k, batch_size=3, seed=args.seed, output_dir=str(out),
                resume=False, checkpoint_path=None, job_name="phase5_paired", num_workers=0)
    meta["optimizer"].update(lr=args.lr, grad_clip_norm=1., betas=[.9,.95], weight_decay=1e-10)
    meta["scheduler"].update(num_warmup_steps=config["scheduler_warmup_steps"],
                             num_decay_steps=args.steps, peak_lr=args.lr, decay_lr=args.lr*.1)
    if "parallelism" in meta:
        meta["parallelism"]["dp_replicate"] = 1
    if "accelerator" in meta:
        meta["accelerator"]["mixed_precision"] = "no" if args.fp32 else "fp16"
    v.save_json(temp / "train_config.json", meta)
    v.save_json(temp / "paired_run.json", dict(dataset=cfg, step=k, args=vars(args),
                source=source, shared_flow_noise=True, common_probability=.35,
                save_type="policy only, no optimizer state"))
    v.need((temp / "model.safetensors").is_file(), "가중치 파일 확인 실패")
    dest = folder / "pretrained_model"
    temp.rename(dest)
    tqdm.write(f"모델 저장 {dest}")
    return dest


def train(p, ds, root, cfg, a):
    t = p.torch
    rng = np.random.default_rng(a.seed)
    t.manual_seed(a.seed)
    p.net.train()
    params = [w for w in p.net.parameters() if w.requires_grad]
    opt = t.optim.AdamW(params, lr=a.lr, betas=(.9,.95), weight_decay=1e-10)
    amp = not a.fp32
    scaler = t.amp.GradScaler("cuda", enabled=amp, init_scale=4096.)
    out = a.output.resolve() / datetime.now().strftime("fit_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("추가 학습 폴더", out, flush=True)
    k = skipped = 0
    with (out / "loss.csv").open("w", newline="", encoding="utf-8-sig") as f, tqdm(
            total=a.steps, desc="SmolVLA Phase 5", unit="step") as bar:
        log = csv.writer(f)
        log.writerow(["step", "layout", "frame", "loss", "grad_norm", "lr", "amp_skips"])
        while k < a.steps:
            scene = int(rng.integers(cfg["layouts"]))
            # Oversample the common prefix. Every sample is three colors, one scene and one tick.
            tick = int(rng.integers(COMMON)) if rng.random() < .35 else int(rng.integers(COMMON, FRAMES-49))
            b = batch(p, ds, scene, tick)
            opt.zero_grad(set_to_none=True)
            lr = lr_at(k+1, a.steps, a.lr)
            opt.param_groups[0]["lr"] = lr
            noise = p.net.model.sample_noise((1,50,p.cfg.max_action_dim), p.device).repeat(3,1,1)
            time = p.net.model.sample_time(1, p.device).repeat(3)
            with t.autocast("cuda", dtype=t.float16, enabled=amp):
                loss, _ = p.net(b, noise=noise, time=time)
            v.need(t.isfinite(loss).item(), "loss가 유한하지 않습니다. --fp32로 확인하세요.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = t.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not amp)
            prev = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < prev:
                skipped += 1
                v.need(scaler.get_scale() > 1e-5, "AMP 오류가 반복됩니다. --fp32를 사용하세요.")
                continue
            k += 1
            log.writerow([k, scene+1, tick, loss.item(), norm.item(), lr, skipped])
            bar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.1e}", skip=skipped, refresh=False)
            bar.update()
            if k % 20 == 0:
                f.flush()
            if k % a.save_every == 0 or k == a.steps:
                f.flush()
                dest = save_model(p, a.model, out, root, cfg, k, a)
    print("완료", dest)
    print("별도 평가 배치 시드", cfg["heldout_seed"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", action="store_true", help="명시한 경우에만 GPU 추가 학습")
    cli.add_argument("--data", type=Path, help="ready.json이 들어 있는 paired_... 폴더")
    cli.add_argument("--model", type=Path, default=v.DEFAULT_MODEL)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--seed", type=int, default=45001)
    cli.add_argument("--steps", type=int, default=2000)
    cli.add_argument("--lr", type=float, default=1e-5)
    cli.add_argument("--save-every", type=int, default=1000)
    cli.add_argument("--fp32", action="store_true")
    args = cli.parse_args()
    v.need(args.steps > 0 and args.save_every > 0 and 0 < args.lr < 1, "학습 인자 오류")
    args.model = args.model.resolve()
    ds, cfg, root = get_data(args.data)
    if args.train and cfg["layouts"] < 100 and not args.data:
        raise ValueError("작은 테스트셋입니다. 의도한 경우 --data로 실행 폴더를 지정하세요.")
    p = v.Policy(args.model, check=not args.train)
    v.need(p.chunk == 50 and p.cfg.train_expert_only and p.cfg.freeze_vision_encoder,
           "기존 50프레임 SmolVLA 설정을 확인하세요.")
    for j, k in [(0,0), (0,9), (0,62), (cfg["layouts"]-1,190)]:
        b = batch(p, ds, j, k)
        v.need(p.torch.isfinite(b[v.ACTION]).all().item(), "정규화 오류")
        if not args.train:
            actual = p.post(b[v.ACTION]).cpu().numpy()
            with np.load(root.parent / "traces" / f"{j+1:04d}.npz") as f:
                np.testing.assert_allclose(actual, f["action"][:,k:k+50], atol=1e-5)
    print("입력 검사 통과. 두 카메라, 지시문 3개, 행동 (3, 50, 6)", flush=True)
    if args.train:
        train(p, ds, root, cfg, args)
    else:
        print("CPU 검사 종료. 학습을 시작하려면 --train을 붙이세요.")


if __name__ == "__main__":
    main()
