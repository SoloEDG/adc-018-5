# 双边质量匹配学习台

输入两组加权嵌入，计算双边总质量相同的连续概率耦合。成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。学习器根据最优耦合学习一个成本尺度，使用带动量的更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
python3 masslab.py fixture > demo.ndjson
python3 masslab.py solve demo.ndjson --chunk 1
python3 masslab.py report demo.ndjson
python3 masslab.py train demo.ndjson --workers 2 --save model.json
python3 masslab.py train demo.ndjson --model model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量，总质量相同。epsilon 为正正则强度。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。求解输出质量矩阵、正则目标、势、残差和收敛状态。未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。

## 明确禁边的匹配入口

稠密 `solve` 把每一对点都视为可连接；把禁边写成“很大的有限成本”只会让该边质量变小，永远不能在结构上保证为零，也无法表达图不连通时的不可行。新增的支持感知入口把边集作为**结构约束**：禁边在输出矩阵中严格为 `0.0`（不是近似值），允许图不连通，并把“已证实不可行”与“迭代未收敛”分成不同状态。

```python
from masslab import match, solve_forbidden, solve_edges, solve_masked

# 方式一：显式禁边列表（其余全部允许）
r = solve_forbidden(cost, a, b, forbidden=[(0, 0), (2, 1)], epsilon=0.3)

# 方式二：显式允许边列表（其余全部禁边）；重复边自动去重并计数
r = solve_edges(cost, a, b, edges=[(0, 0), (0, 1), (1, 0)], epsilon=0.3)

# 方式三：n×m 布尔掩码（True=允许）
r = solve_masked(cost, a, b, 0.3, allowed=mask)

# 统一入口；solve(..., forbidden=...) 也会路由到同一实现
r = match(cost, a, b, 0.3, forbidden=...)
```

返回字典的 `status` 取三种值：

- `"converged"`：支持可行且迭代达到容差。含 `plan`（n×m，禁边恰为 `0.0`）、`value`/`objective`、`source_potential`、`target_potential`、`residual`（两边最大边际误差）、`iterations`、`solver`（`native_sinkhorn` / `newton_dual` / `native_masked_sinkhorn` / `python_sinkhorn`）。
- `"unconverged"`：支持已证实可行（Hall 条件成立）但迭代在 `limit` 内未达容差；`plan` 为诊断结果，`converged=False`、`feasible=True`。它不是不可行证明。
- `"infeasible"`：精确（`Fraction` 容量）最大流/最小割证明无耦合可行；`plan=None`，并给出 `witness`。

不可行见证 `witness` 可直接用输入复算核对：

```python
w = r["witness"]
w["sources"]          # 一组源身份（下标；若给了 source_ids 则另有标签列表）
w["targets"]          # 该组在允许图中的全部可达目标（邻接闭包）
w["source_mass"]     # math.fsum(a[i] for i in sources)
w["target_mass"]     # math.fsum(b[j] for j in targets)
w["mass_gap"]         # source_mass - target_mass > 0
# 核对：math.fsum(a[i] for i in w["sources"]) >
#       math.fsum(b[j] for j in w["targets"])
```

每个点都有邻边仍可能整体不可行（例如路径支持 `{(0,0),(1,0),(1,1)}`、`a=[0.9,0.1]`、`b=[0.5,0.5]`：源 0 的全部可达目标只有目标 0，需求 0.9 > 供给 0.5）。因此可行性不只检查孤点，也不只看连通分量总量；`components` 给出每个连通分量的源/目标下标、两边质量、`exact_balanced` 与边数，供核对“分量内总量恰相等”。分量总量相等仍不足以排除分量内部的 Hall 违例，见证由最小割源侧集合给出。

输入边表中的重复对会折叠，`support.duplicate_count` 与 `support.duplicates` 报告重复次数；空边表表示零边支持，立即给出全源、空目标的见证。近饱和子集（违例或松弛仅约 1e-9）由精确有理容量流分类；可行的紧树/强制零边由对偶 Newton 求解器恢复解析耦合，默认容差下小样本质量与目标误差优于 1e-7。需要在不可行时直接抛异常的调用方可用 `raise_on_infeasible=True`（抛出带 `.witness` 的 `InfeasibleMatchError`），或用 `verify_support` / `hall_witness` 只做诊断。

NDJSON 记录可携带可选字段 `edges`、`forbidden`（别名 `allowed_edges`、`forbidden_edges`、`blocked`、`blocked_edges`）、`mask`/`allowed`/`support`，以及 `source_ids`、`target_ids` 标签：

```sh
python3 masslab.py match cases.ndjson --chunk 4096
python3 masslab.py solve cases.ndjson          # 含边字段时自动走支持感知入口
python3 masslab.py report cases.ndjson         # 分别统计 unconverged 与 infeasible
python3 -m unittest discover -s tests -v         # 含禁边/见证/性能全套验收
make bench-match                               # 种子18、24×20、二维平方距离、ε=0.3
```

性能契约：种子 18、24×20、二维平方距离、正则 0.3、全允许参照，三轮求解中位限 90.45 ms；本机 C++ 原生路径（`build/libmass.so`/`libmass.dylib`，`make` 按平台构建）约 1–2 ms，无原生库时纯 Python 回退也约 2 ms。
