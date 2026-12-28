import sys
import io
import time
import torch
import torch.nn as nn

# 1. 환경 확인
print("=" * 50)
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    sys.exit("CUDA unavailable")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("VRAM:", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")
print("BF16:", torch.cuda.is_bf16_supported())
print("cuDNN:", torch.backends.cudnn.version())
print("=" * 50)

# 2. GPU 행렬 연산
a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

torch.cuda.synchronize()
start = time.perf_counter()

for _ in range(100):
    c = a @ b

torch.cuda.synchronize()

print("Matrix multiplication:", time.perf_counter() - start, "sec")
print("Device:", c.device)

# 3. 학습 데이터 생성
# 정답 함수 y = 2x + 1
x = torch.linspace(-1, 1, 10000, device=device).reshape(-1, 1)
y = 2 * x + 1

# 4. 모델 생성
model = nn.Linear(1, 1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
criterion = nn.MSELoss()

# 5. 학습
print("=" * 50)
print("Training Start")

for epoch in range(301):
    optimizer.zero_grad()

    pred = model(x)
    loss = criterion(pred, y)

    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.10f}")

# 6. 학습 결과 확인
print("=" * 50)
print("Weight:", model.weight.item())
print("Bias:", model.bias.item())

# 7. 가중치 저장 및 복원
buffer = io.BytesIO()
torch.save(model.state_dict(), buffer)
buffer.seek(0)

new_model = nn.Linear(1, 1).to(device)
new_model.load_state_dict(torch.load(buffer, weights_only=True))

with torch.no_grad():
    test = torch.tensor([[10.0]], device=device)
    result = new_model(test)

print("Input: 10")
print("Expected: 21")
print("Prediction:", result.item())

torch.cuda.synchronize()

print("Peak VRAM:", torch.cuda.max_memory_allocated() / 1024**2, "MB")
print("TEST COMPLETED")