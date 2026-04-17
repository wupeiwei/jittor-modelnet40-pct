import jittor as jt
jt.flags.use_cuda = 1
import numpy as np
import json

NUM_POINTS = 512
FULL_POINTS = 2048
RNG = np.random.default_rng(42)


def sample_points(batch_points, num_points=NUM_POINTS):
    sampled = np.empty((batch_points.shape[0], num_points, 3), dtype=np.float32)
    for i in range(batch_points.shape[0]):
        idx = np.random.choice(batch_points[i].shape[0], num_points, replace=False)
        sampled[i] = batch_points[i][idx]
    return sampled


def sample_points_fixed(batch_points, num_points=NUM_POINTS):
    sampled = np.empty((batch_points.shape[0], num_points, 3), dtype=np.float32)
    for i in range(batch_points.shape[0]):
        idx = RNG.choice(batch_points[i].shape[0], num_points, replace=False)
        sampled[i] = batch_points[i][idx]
    return sampled


def augment_point_cloud(batch_points):
    # batch_points: [B, N, 3]
    batch_points = batch_points.copy()
    for i in range(batch_points.shape[0]):
        theta = np.random.uniform(0, 2 * np.pi)
        cosval = np.cos(theta)
        sinval = np.sin(theta)
        rot = np.array([
            [cosval, -sinval, 0],
            [sinval,  cosval, 0],
            [0,       0,      1],
        ], dtype=np.float32)
        scale = np.random.uniform(0.95, 1.05)
        jitter = np.clip(0.005 * np.random.randn(*batch_points[i].shape), -0.01, 0.01).astype(np.float32)
        batch_points[i] = (batch_points[i] @ rot.T) * scale
        batch_points[i] = batch_points[i] + jitter
    return batch_points

# 加载数据（把官方 data/ 文件夹放到当前目录下）
train_points = np.load("data/data/train_points.npy")[:, :FULL_POINTS, :]
train_labels = np.load("data/data/train_labels.npy")
test_points = np.load("data/data/test_points.npy")[:, :FULL_POINTS, :]

# 划分 train / val
num_samples = len(train_points)
indices = np.arange(num_samples)
np.random.seed(42)
np.random.shuffle(indices)
val_size = int(0.1 * num_samples)
val_idx = indices[:val_size]
train_idx = indices[val_size:]

train_points_split = train_points[train_idx]
train_labels_split = train_labels[train_idx]
val_points = train_points[val_idx]
val_labels = train_labels[val_idx]

x_train = jt.array(train_points).float()
y_train = jt.array(train_labels).int32()
x_test = jt.array(test_points).float()

class ResidualBlock(jt.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = jt.nn.Linear(dim, dim)
        self.fc2 = jt.nn.Linear(dim, dim)

    def execute(self, x):
        out = jt.nn.relu(self.fc1(x))
        out = self.fc2(out)
        return jt.nn.relu(x + out)

class MultiHeadSelfAttention(jt.nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = jt.nn.Linear(dim, dim)
        self.k = jt.nn.Linear(dim, dim)
        self.v = jt.nn.Linear(dim, dim)
        self.proj = jt.nn.Linear(dim, dim)
        self.scale = self.head_dim ** 0.5

    def execute(self, x):
        # x: [B, N, C]
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        k = self.k(x).reshape(b, n, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        v = self.v(x).reshape(b, n, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))
        attn = jt.matmul(q, k.transpose((0, 1, 3, 2))) / self.scale
        attn = jt.nn.softmax(attn, dim=-1)
        out = jt.matmul(attn, v).transpose((0, 2, 1, 3)).reshape(b, n, c)
        out = self.proj(out)
        return x + out

class LocalAgg(jt.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = jt.nn.Linear(dim * 2, dim)

    def execute(self, x):
        # 轻量局部聚合：用全局均值近似局部上下文
        mean_feat = x.mean(dim=1, keepdims=True)
        mean_feat = mean_feat.broadcast(x.shape)
        out = jt.concat([x, mean_feat - x], dim=-1)
        out = jt.nn.relu(self.fc(out))
        return x + out

class AttentionBlock(jt.nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm = jt.nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads=num_heads)

    def execute(self, x):
        return self.attn(self.norm(x))

def knn(x, k=20):
    # x: [B, N, C]
    # 返回: [B, N, k] 索引
    B, N, C = x.shape
    xx = jt.sum(x * x, dim=-1, keepdims=True)  # [B, N, 1]
    dist = xx + xx.transpose((0, 2, 1)) - 2 * jt.matmul(x, x.transpose((0, 2, 1)))  # [B, N, N]
    # 转换为numpy找索引
    dist_np = dist.numpy()
    idx = np.argsort(dist_np, axis=-1)[:, :, 1:k+1]  # 去掉自己，取k个邻居
    return jt.array(idx)


class EdgeConv(jt.nn.Module):
    def __init__(self, in_dim, out_dim, k=20):
        super().__init__()
        self.k = k
        self.out_dim = out_dim
        self.fc = jt.nn.Linear(in_dim * 2, out_dim)
        self.bn = jt.nn.BatchNorm1d(out_dim)

    def execute(self, x):
        # x: [B, N, C]
        B, N, C = x.shape
        idx = knn(x, k=self.k)  # [B, N, k]
        # 收集邻居特征
        idx_base = jt.array(np.arange(0, B*N, N)).reshape(-1, 1, 1)  # [B, 1, 1]
        idx_flat = idx + idx_base  # [B, N, k]
        idx_flat = idx_flat.reshape(-1)
        x_flat = x.reshape(-1, C)
        neighbors = x_flat[idx_flat].reshape(B, N, self.k, C)
        # 构建edge特征: [x_i, x_j - x_i]
        x_expanded = x.unsqueeze(2).broadcast((B, N, self.k, C))
        edge_feat = jt.concat([x_expanded, neighbors - x_expanded], dim=-1)  # [B, N, k, 2C]
        # MLP
        out = self.fc(edge_feat)  # [B, N, k, out_dim]
        out = self.bn(out.reshape(-1, self.out_dim)).reshape(B, N, self.k, self.out_dim)
        out = jt.nn.relu(out)
        # max pooling over neighbors
        out = jt.max(out, dim=2)  # [B, N, out_dim]
        return out


class SimplePCTV15(jt.nn.Module):
    def __init__(self, num_classes=40):
        super().__init__()
        self.fc1 = jt.nn.Linear(3, 64)
        self.bn1 = jt.nn.BatchNorm1d(64)
        self.edge1 = EdgeConv(64, 128)
        self.edge2 = EdgeConv(128, 256)

        self.attn1 = MultiHeadSelfAttention(256, num_heads=4)
        self.attn2 = MultiHeadSelfAttention(256, num_heads=4)

        self.cls1 = jt.nn.Linear(256, 256)
        self.cls2 = jt.nn.Linear(256, 128)
        self.cls_out = jt.nn.Linear(128, num_classes)
        self.dropout = jt.nn.Dropout(0.3)

    def execute(self, x):
        b, n, c = x.shape

        # 第一层MLP + EdgeConv
        x = self.fc1(x)
        x = self.bn1(x.reshape(-1, 64)).reshape(b, n, 64)
        x = jt.nn.relu(x)

        x = self.edge1(x)
        x = self.edge2(x)

        x = self.attn1(x)
        x = self.attn2(x)
        x = jt.max(x, dim=1)

        x = jt.nn.relu(self.cls1(x))
        x = self.dropout(x)
        x = jt.nn.relu(self.cls2(x))
        x = self.dropout(x)
        x = self.cls_out(x)
        return x

model = SimplePCTV15()
optimizer = jt.optim.Adam(model.parameters(), lr=0.001)
batch_size = 16
num_epochs = 100
best_val_acc = 0.0
best_state = None

print("开始训练 SimplePCTV15 模型... (赛道二热身赛 V15, V7结构+EdgeConv局部几何模式)")



def evaluate(points, labels, batch_size=16):
    model.eval()
    total_correct = 0
    total_seen = 0
    for i in range(0, len(points), batch_size):
        batch_points = sample_points(points[i:i+batch_size], NUM_POINTS)
        batch_x = jt.array(batch_points).float()
        batch_y = jt.array(labels[i:i+batch_size]).int32()
        with jt.no_grad():
            out = model(batch_x)
            pred = jt.argmax(out, dim=1)[0]
        total_correct += int((pred == batch_y).sum().item())
        total_seen += len(batch_y)
    return total_correct / total_seen


num_train = len(train_points_split)
for epoch in range(num_epochs):
    model.train()

    if epoch == 50:
        optimizer.lr = 0.0005
    elif epoch == 80:
        optimizer.lr = 0.0001

    perm = np.random.permutation(num_train)
    total_correct = 0
    total_seen = 0

    for i in range(0, num_train, batch_size):
        idx = perm[i:i+batch_size]
        batch_points = sample_points(train_points_split[idx], NUM_POINTS)
        batch_points = augment_point_cloud(batch_points)
        batch_x = jt.array(batch_points).float()
        batch_y = jt.array(train_labels_split[idx]).int32()

        out = model(batch_x)
        loss = jt.nn.cross_entropy_loss(out, batch_y)
        optimizer.step(loss)

        pred = jt.argmax(out, dim=1)[0]
        total_correct += int((pred == batch_y).sum().item())
        total_seen += len(idx)

    if epoch % 10 == 0:
        train_acc = total_correct / total_seen
        val_acc = evaluate(val_points, val_labels, batch_size=batch_size)
        print(f"Epoch {epoch:02d} Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | LR: {optimizer.lr}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.numpy() for k, v in model.state_dict().items()}
            print(f"✅ 保存最佳模型，当前 Val Acc: {best_val_acc:.4f}")

# 恢复 best model
if best_state is not None:
    model.load_parameters(best_state)
    print(f"使用最佳模型生成结果，Best Val Acc: {best_val_acc:.4f}")

def augment_point_cloud_tta(batch_points):
    # TTA版本：只加旋转、缩放，不加jitter
    # batch_points: [B, N, 3]
    batch_points = batch_points.copy()
    for i in range(batch_points.shape[0]):
        theta = np.random.uniform(0, 2 * np.pi)
        cosval = np.cos(theta)
        sinval = np.sin(theta)
        rot = np.array([
            [cosval, -sinval, 0],
            [sinval,  cosval, 0],
            [0,       0,      1],
        ], dtype=np.float32)
        scale = np.random.uniform(0.95, 1.05)
        batch_points[i] = (batch_points[i] @ rot.T) * scale
    return batch_points

# 生成 result.json (TTA: 5次增强投票)
model.eval()
num_augments = 5
preds = []
for i in range(0, len(test_points), batch_size):
    batch_points_all = test_points[i:i+batch_size]
    votes_batch = np.empty((len(batch_points_all), num_augments), dtype=np.int32)
    for aug in range(num_augments):
        batch_points = sample_points(batch_points_all, NUM_POINTS)
        if aug > 0:
            batch_points = augment_point_cloud_tta(batch_points)
        batch_x = jt.array(batch_points).float()
        with jt.no_grad():
            out = model(batch_x)
            pred = jt.argmax(out, dim=1)[0].numpy()
        votes_batch[:, aug] = pred
    # 取每个样本的众数
    for j in range(len(votes_batch)):
        preds.append(int(np.bincount(votes_batch[j]).argmax()))

result = {str(i): int(preds[i]) for i in range(len(preds))}

with open("result.json", "w") as f:
    json.dump(result, f)

print("✅ result.json 生成完成！")
print("提交命令：zip -r result.zip result.json")
