import torch
import math
# ==初始化参数==
# try_number = 100  # 尝试次数
# arm_number = 5    # 拉杆数
# C = 1            # 探索系数
# all_reward = 0.0
# action_choose_time = [0] * arm_number
# E_for_arm = torch.randn(arm_number)*3 + 10   # 均值服从正态分布
# best_action = torch.argmax(E_for_arm).item()

# ===UCB方法===
# Q_for_arm = torch.zeros(arm_number)
# ucb_values = torch.zeros(arm_number)
# for n in range(1, try_number+1):
#     for a in range(arm_number):
#         if action_choose_time[a] == 0:
#             ucb_values[a] = float('inf')  # 未选过的臂优先选
#         else:
#             bonus = C * math.sqrt(math.log(n) / action_choose_time[a])
#             ucb_values[a] = Q_for_arm[a] + bonus
#
#     action = int(torch.argmax(ucb_values))
#     action_choose_time[action] += 1
#     reward = torch.normal(E_for_arm[action], 0.5)
#     Q_for_arm[action] = (Q_for_arm[action] + (reward - Q_for_arm[action])/(action_choose_time[action]))
#     all_reward += reward
#
# print(E_for_arm)
# print(Q_for_arm)
# print(action_choose_time)
# print(f"最佳动作选择率:{action_choose_time[best_action]/try_number*100:.2f}%")

# ===梯度赌博机方法===
# alpha = 0.1
# Ht_a = torch.zeros(arm_number)  # 偏好函数初始化为全0
# p_a = torch.zeros(arm_number)   # 初始化选择概率
# average_reward = 0
# for n in range(1, try_number+1):
#     p_a = torch.softmax(Ht_a, dim=0)
#     action = torch.multinomial(p_a, num_samples=1).item()
#     action_choose_time[action] += 1
#     reward = torch.normal(E_for_arm[action], 0.5).item()
#     for a in range(arm_number):
#         if a == action:
#             Ht_a[a] = Ht_a[a] + alpha * (reward - average_reward) * (1 - p_a[a])
#         else:
#             Ht_a[a] = Ht_a[a] - alpha * (reward - average_reward) * p_a[a]
#     all_reward += reward
#     average_reward = all_reward/n
#
# print(E_for_arm)
# print(action_choose_time)
# print(f"最佳动作选择率:{action_choose_time[best_action]/try_number*100:.2f}%")


class UCB_bandit:
    def __init__(self, arm_number, C):
        self.arm_num = arm_number
        self.C = C
        self.Q = torch.zeros(arm_number)
        self.count = [0] * arm_number

    def action_select(self, n):
        ucb_values = torch.zeros(self.arm_num)
        for a in range(self.arm_num):
            if self.count[a] == 0:
                ucb_values[a] = float('inf')
            else:
                bonus = self.C * math.sqrt(math.log(n) / self.count[a])
                ucb_values[a] = self.Q[a] + bonus
        return int(torch.argmax(ucb_values))

    def update(self, action, reward):
        self.count[action] += 1
        self.Q[action] += (reward - self.Q[action]) / self.count[action]

class GradientBandit:
    def __init__(self, arm_num, alpha):
        self.arm_num = arm_num
        self.alpha = alpha
        self.H = torch.zeros(arm_num)
        self.count = [0] * arm_num
        self.all_reward = 0.0

    def action_select(self):
        p = torch.softmax(self.H, dim=0)
        action = torch.multinomial(p, num_samples=1).item()
        return action, p

    def update(self, action, reward, average_reward, p):
        self.count[action] += 1
        for a in range(self.arm_num):
            if a == action:
                self.H[a] += self.alpha * (reward - average_reward) * (1 - p[a])
            else:
                self.H[a] -= self.alpha * (reward - average_reward) * p[a]
        self.all_reward += reward

# ==初始化参数==
try_number = 100
arm_number = 5
C = 1
alpha = 0.1

E_for_arm = torch.randn(arm_number)*3 + 10
best_action = torch.argmax(E_for_arm).item()
print("各臂真实期望奖励：", E_for_arm)
print("最优臂编号：", best_action)

# 创建实例
ucb_solution = UCB_bandit(arm_number, C)
grad_solution = GradientBandit(arm_number, alpha)

# UCB
for n in range(1, try_number+1):
    act = ucb_solution.action_select(n)
    r = torch.normal(E_for_arm[act], 0.5).item()
    ucb_solution.update(act, r)
print("\nUCB最优臂选择率：", f"{ucb_solution.count[best_action]/try_number *100:.2f}%")

# 梯度赌博机
ave_reward = 0.0
for n in range(1, try_number+1):
    act, p = grad_solution.action_select()
    r = torch.normal(E_for_arm[act], 0.5).item()
    grad_solution.update(act, r, ave_reward, p)
    ave_reward = grad_solution.all_reward / n

print("梯度赌博机最优臂选择率：", f"{grad_solution.count[best_action] / try_number *100:.2f}%")