---
name: cloth-fold-sections
description: 为服装 Visual Low 的逐边段内折决策读取实测截面，选择保留、重建或有依据地跳过，并根据验收反馈定位需调整的边。
---

# 折返截面判读

对本轮 `opening_candidates` 的每个 ID 输出一条 `decisions`。用 `center`、周长、版片位置和结构判读确定 `role`。重拓扑后重新对应位置，旧 ID 只用于追溯。按节点定义填写 `id, role, action, reason, width, gap`。

- **保留**：当前边的 `retained_return.verified=true` 时选 `preserve`。在该边的理由中引用实测环数或可用的 `turn_fraction`，说明连续布面如何转向。原模型有折边但当前取面已经剥掉返回段时，以当前截面为准。
- **重建**：需要折边且 `verified=false` 时选 `build`。结合该边局部空间、邻层与曲率选厘米尺寸，满足 `0 < gap < width < perimeter / 3`。区分碰撞集中在少数角点与整段拥挤，只调整证据指向的边。
- **跳过**：仅在该边的结构用途明确无需新增返回段时选 `skip`，说明具体原因。若缺少截面测量，在理由中指出缺项，避免把未测结果写成已验证保留。

重试时先看 `previous_validation`。若报动作冲突，复核该 ID 的截面并修正动作；若动作成立但构造自交，再对照该边已试尺寸和相交记录调整参数。其余已通过的边沿用各自决策。最终理由交代本轮改了哪条边、为什么改，验收留给下游原生检查。
