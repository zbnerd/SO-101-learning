from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

data = np.load(
    ROOT / "results/smolvla/zero_shot_actions.npz"
)

actions = data["actions"]

print("Shape:", actions.shape)

A, B, C, D, E, F, G = actions.transpose(1, 0, 2, 3)


def flatten(x):
    return x.reshape(len(x), -1)


def cosine(x, y):
    x = flatten(x)
    y = flatten(y)

    return np.sum(x * y, axis=1) / (
        np.linalg.norm(x, axis=1)
        * np.linalg.norm(y, axis=1)
        + 1e-12
    )


# 단일 빨간 큐브의 좌우 위치 변화 기준
reference = A - B

# 빨간 큐브가 왼쪽에서 오른쪽으로 변경
red_direction = D - F

# 파란 큐브가 왼쪽에서 오른쪽으로 변경
blue_direction = G - E

# 명령에 따른 좌우 목표 행동 차이
target_direction = ((D + G) - (E + F)) / 2

metrics = {
    "Language Consistency": cosine(D - E, F - G),
    "Red Direction": cosine(reference, red_direction),
    "Blue Direction": cosine(reference, blue_direction),
    "Target Direction": cosine(reference, target_direction),
    "Red Blue Alignment": cosine(red_direction, blue_direction),
}

print("=" * 65)

for name, values in metrics.items():
    print(
        f"{name:25s} "
        f"Mean={values.mean():+.6f} "
        f"Std={values.std():.6f}"
    )

print("=" * 65)

# 관절별 행동 변화량
joint_names = [
    "Shoulder Pan",
    "Shoulder Lift",
    "Elbow Flex",
    "Wrist Flex",
    "Wrist Roll",
    "Gripper"
]

print(
    f"{'Joint':18s}"
    f"{'Position':>12s}"
    f"{'Removal':>12s}"
    f"{'Language':>12s}"
)

for i, name in enumerate(joint_names):
    position = np.mean(np.abs(A[:, :, i] - B[:, :, i]))
    removal = np.mean(np.abs(A[:, :, i] - C[:, :, i]))
    language = np.mean(np.abs(D[:, :, i] - E[:, :, i]))

    print(
        f"{name:18s}"
        f"{position:12.6f}"
        f"{removal:12.6f}"
        f"{language:12.6f}"
    )

print("=" * 65)

# 물체 제거 전후 그리퍼 예측
print("Gripper Mean")

for name, case in zip("ABCDEFG", [A, B, C, D, E, F, G]):
    grip = case[:, :, 5]

    print(
        f"Case {name} | "
        f"Mean={grip.mean():+.6f} "
        f"Min={grip.min():+.6f} "
        f"Max={grip.max():+.6f}"
    )