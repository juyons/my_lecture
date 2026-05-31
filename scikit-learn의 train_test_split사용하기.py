import torch
from sklearn.model_selection import train_test_split

# 1. 가상의 데이터 생성 (100개의 샘플, 각 샘플은 10개의 특성)
X = torch.randn(100, 10)
y = torch.randint(0, 2, (100,))  # 0 또는 1을 갖는 정답 레이블

# 2. 데이터 나누기 (훈련 세트 80%, 테스트 세트 20%)
# random_state는 결과를 항상 일정하게 유지하기 위한 시드(seed) 값입니다.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"훈련 데이터 크기: {X_train.shape}, 테스트 데이터 크기: {X_test.shape}")
# 출력: 훈련 데이터 크기: torch.Size([80, 10]), 테스트 데이터 크기: torch.Size([20, 10])