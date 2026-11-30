import torch
import copy
# =========创建环境==========
SIZE = 5
START = (0, 0)
END = (SIZE-1, SIZE-1)
BARRIER = [(2, 0), (1, 2), (0, 4), (4, 2)]
ACTIONS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]  # 原地不动、上、下、左、右
# =========定义参数==========
gamma = 0.9  # 折扣因子
the_number = 0.00001  # diff比较数
INIT_NUMBER = 20  # V表初始值

# ====初始化V值和策略policy====
V = torch.ones(SIZE, SIZE) * INIT_NUMBER
V[SIZE-1, SIZE-1] = 0
policy = torch.zeros(SIZE, SIZE)

# =====定义行动规则==========
def step(st, act):
    ro, co = st
    dr, dc = ACTIONS[act]
    nr, nc = ro + dr, co + dc
    # 按action行动，撞墙留在原地
    if nr < 0 or nr >= SIZE or nc < 0 or nc >= SIZE:
        next_st = (ro, co)
    else:
        next_st = (ro + dr, co + dc)
    # 定义reward: 不进禁区就是 -1，进了 -2 ，进入target区域 +10
    if next_st in BARRIER:
        rew = -2
    elif next_st == END:
        rew = 10
    else:
        rew = -1
    return next_st, rew  # 返回下一状态和reward

# ===多个相同最大值随机挑选一个下标==
def max_action_index(q_list):
    q = torch.tensor(q_list, dtype=torch.float32)
    max_idx = torch.nonzero(q == q.max()).squeeze(1)   # 所有最大下标
    pick = max_idx[torch.randint(len(max_idx), (1,))].item()
    return pick


# =======循环更新V值以及策略=====
count = 0  # 记录迭代次数
while True:
    count += 1
    V_pre = copy.deepcopy(V)  # 记录当前的V值
    # """遍历每个状态"""
    for position in range(V.numel()):
        row = int(position // SIZE)
        rol = int(position % SIZE)
        state = (row, rol)
        if state == END:
            continue  # 终点不更新
        Q_list = []  # 创建空列表收集每个状态的q值
        for act in range(SIZE):  # 遍历每个动作
            next_state, reward = step(state, act)
            Q = reward + gamma * V[int(next_state[0]), int(next_state[1])]
            Q_list.append(Q)
        action = max_action_index(Q_list)
        policy[row, rol] = action  # 更新策略
        V[row, rol] = Q_list[action]  # 更新V值
    # """算更新前后V值的差"""
    diff = (torch.abs(V - V_pre)).max()
    if diff.item() < the_number:
        break
    print(f'状态值表{count}:')
    print(V)  # 仅打印V表
    print('\n')
print(policy)



