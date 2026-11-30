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
V_init = 0  # 初始化V值
policy = torch.randint(0, SIZE, (SIZE, SIZE))  # 初始化策略
original_policy = copy.deepcopy(policy)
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

def max_action_index(q_list):
    q = torch.tensor(q_list, dtype=torch.float32)
    max_idx = torch.nonzero(q == q.max()).squeeze(1)   # 所有最大下标
    pick = max_idx[torch.randint(len(max_idx), (1,))].item()
    return pick

class Policy_iteration:
    def __init__(self, env, v_init, stop_num, policy):
        self.V = torch.ones(env, env) * v_init  # 初始化V值
        self.stop_num = stop_num
        self.policy = policy

    def policy_evaluation(self):
        while True:
            v_pre = copy.deepcopy(self.V)  # 记录当前的V值
            # """遍历每个状态"""
            for position in range(self.V.numel()):
                row = int(position // SIZE)
                col = int(position % SIZE)
                state = (row, col)
                if state == END:
                    action = 0
                    reward = 0
                    continue
                action = int(self.policy[state])
                next_state, reward = step(state, action)
                self.V[row, col] = reward + gamma * self.V[int(next_state[0]), int(next_state[1])]  # 更新V值
            # """算更新前后V值的差"""
            diff = (torch.abs(self.V - v_pre)).max()
            if diff.item() < the_number:
                break
        return self.V

    def policy_improvement(self):
        for position in range(self.V.numel()):
            row = int(position // SIZE)
            col = int(position % SIZE)
            state = (row, col)
            Q_list = []  # 创建空列表收集每个状态的q值
            if state == END:
                action = 0
            else:
                for act in range(len(ACTIONS)):  # 遍历每个动作
                    next_state, reward = step(state, act)
                    Q = reward + gamma * self.V[int(next_state[0]), int(next_state[1])]
                    Q_list.append(Q)
                action = max_action_index(Q_list)
            self.policy[row, col] = action  # 更新策略
        return self.policy

# ===实例化策略迭代对象===
p = Policy_iteration(SIZE, V_init, the_number, policy)

# ====测试=====
V_last = torch.zeros(SIZE, SIZE)
count = 0
while True:
    V = p.policy_evaluation()  # 策略评估
    p.policy_improvement()  # 策略改进
    diff = (torch.abs(V - V_last)).max()
    count += 1
    if diff.item() < the_number:
        break
    V_last = V.clone()

print('初始策略为:')
print(original_policy)
print('最终策略为:')
print(policy)
print('最终V表:')
print(V_last)
print(f'迭代次数为:{count}')


