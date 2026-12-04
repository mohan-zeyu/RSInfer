# 一次 apply 的时间花在哪：单机上的分解（2026-12-04）

- 记录人：Claude（Claude Code），应 mohan 的要求。
- 范围：改一行 kernel 代码、`apply --source` 的一次变更，从命令发出到返回。在 CPU 引擎上量的（没有 GPU）；录图那一段要等 5090，步骤在最后。没有改仓库里引擎的代码，试验用的改动只在临时工作区里。

## 结论

1. **单卡上一次 apply 的瓶颈不在 GPU，在控制面的静态检查和影响分析（check+plan）。** 这里量到它占一次 apply 的约 80%（2.9 秒 / 3.5 秒）；SM100 主机上记录的是 0.7–1.0 秒 / 1.4–2.3 秒（`reload-time-vs-vllm-sglang.md`、`real-kernels-4090d.md`），同一个形状。它和改了什么无关：每次都把整棵源码树重读、重解析一遍。
2. **check+plan 里最大的三项**（这台机器上每次 apply 的 CPU 时间）：
   - 1.07 秒：`core.sourcetree.read_tree` 里给每个模块找所属单元的循环，每个模块对每个单元做一次 `Path.is_relative_to`（约 260 × 44 次 pathlib 运算）。一次 apply 调三遍：检查一遍，规划时新树、旧树各一遍。
   - 1.36 秒：全部约 260 个模块 `ast.parse` 两遍：`core.manifest` 的 `_parse_all` 一遍（0.64），`unit.runtime.imports` 为 import 图再一遍（0.72，含遍历）。后者有 `lru_cache`，但键里是快照的路径，每次变更都是新快照，命中不了。
   - 0.63 秒：对全部语法树再走三遍（`_config_keys`、`_modules`、`_calls_graph`）。
3. **去掉前两项里单元一侧能去的部分，apply 从 3.5 秒降到 1.95 秒。** 两处小改动（查表代替 pathlib 循环；语法树按文件内容缓存）热改到跑着的引擎上（控制面重载 `core.deps`、`core.manifest`，不重启），check+plan 从 2.9 秒降到 1.1 秒。这是为了确认瓶颈做的试验，改动没有进仓库。
4. 其余的固定开销都是零点几秒：变更之后清理快照 0.26 秒（`prune_snapshots`，又是对 `sys.modules` 逐个 `Path.resolve()` 再逐个目录比）、客户端启动加算哈希 0.25 秒、commit 0.17 秒、prepare 0.1 秒。
5. **还不知道的只有 execute 里录图那一段**，要 GPU。按 P9 的数（64 层，每个桶约 0.2 秒），5090 上放得下的层数和默认的桶数下估计是 1 秒上下，没有量过。

## 方法

- 引擎：`deploy/rsinfer.py serve --device cpu`，小的随机 Qwen 模型（和 `tests/scenarios/test_m2a.py` 一样），一个前端、一个调度宿主、一个 worker。源码是 `fd37e72` 的 `engine/`（262 个模块，44 个单元）。
- 机器：云上的容器，4 核，比 SM100 主机的 CPU 慢约 3 倍，所以看比例，不看绝对值。
- 变更：给 `engine/kernels/reference/ops.py` 加一行注释，`python -m core.control.client apply --source <拷贝>`，worker 重载 `kernels.reference`、`core.plan`（和 A4 那一行同类）。
- 墙钟和阶段：客户端计墙钟，阶段用变更结果里的 `timings_s`。4 次，不带任何探针。
- 控制面进程里的分解：`py-spy record --rate 200`（进程外采样，只算在跑的线程）连着 4 次 apply，除以 4。
- 客户端：`cProfile` 一次。

## 数

不带探针的 4 次（秒）：

| | 墙钟 | check+plan | prepare | pause | execute | commit | 墙钟减各阶段 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.76 | 3.00 | 0.31 | 0.01 | 0.02 | 0.17 | 0.24 |
| 2 | 3.44 | 2.90 | 0.08 | 0.02 | 0.02 | 0.17 | 0.25 |
| 3 | 3.65 | 2.92 | 0.11 | 0.01 | 0.03 | 0.25 | 0.32 |
| 4 | 3.37 | 2.72 | 0.08 | 0.01 | 0.03 | 0.21 | 0.31 |

控制面进程每次 apply 的 CPU 时间（采样，共 3.34 秒；采样时 apply 本身慢了约两成）：

| 秒 | 在哪 | 是什么 |
|---:|---|---|
| 2.23 | `core.manifest` 的 `check_tree` | 静态检查，下面五行是它的 |
| 0.43 | `read_tree`（`core/sourcetree.py:65`） | 模块归属的 pathlib 循环 |
| 0.64 | `_parse_all` | 全部模块 `ast.parse` |
| 0.58 | `_imports` → `unit.runtime.imports._imports_cached` | 再解析一遍取 import，缓存按路径，命中不了 |
| 0.28 + 0.21 + 0.14 | `_modules`、`_config`、`_calls_graph` | 各走一遍全部语法树 |
| 0.80 | `core.deps` 的 `Planner.plan` | 影响分析，下面两行是它的 |
| 0.65 | `read_tree` 两次（新树、旧树） | 同一个 pathlib 循环 |
| 0.15 | `ImportGraph`（又一次 `_imports_cached`） | |
| 0.26 | `ControlPlane.prune_snapshots` | 变更之后和 API 请求之后各清一次快照 |

客户端一次（`cProfile`，2.04 秒里 1.83 秒在等回复）：解释器和 import 0.17 秒，给工作区算哈希 0.07 秒。

## 试验：去掉最大的两项

临时工作区里改两处，apply 到跑着的引擎上（计划里控制面重载 `core.deps`、`core.manifest`，提交，没有重启）：

- `core/sourcetree.py`：模块归属改成从文件所在目录往上逐级查字典，不再对每个单元调 `is_relative_to`；
- `core/manifest/checks.py`：`ast.parse` 的结果按文件内容缓存（两次变更之间通常只有一个文件不同）。

之后同样的 apply 5 次（秒）：

| | 墙钟 | check+plan |
|---|---:|---:|
| 改之前（上表 4 次） | 3.37–3.76 | 2.72–3.00 |
| 改之后第 1 次（缓存是空的） | 2.43 | 1.61 |
| 改之后第 2–5 次 | 1.88–2.14 | 1.06–1.36 |

剩下的约 1.1 秒是第二遍解析（在框架本体的 `unit.runtime.imports` 里，单元一侧动不了）和三遍语法树遍历。这两样都可以按文件内容缓存结果，那样 check+plan 应当只剩读清单和 RPC 的几十毫秒；没有试。

这两处改动只是为了确认时间确实花在那里，没有按正式改动来写（没有测试，语法错误的报错里文件名也没管）。

## 要 GPU 的部分：5090 上量 execute

要回答的只剩一个问题：带着真的 graph 时，execute（单元重载加重录）在一次 apply 里占多少。5090 是 32 GB，放不下完整的 27B，用前 N 层加 dummy 权重：

```sh
A="uv run python deploy/rsinfer.py"          # GPU 环境：uv sync --python 3.12 --extra gpu
$A serve /path/to/Qwen3.8-27B --layers 24 --dummy --cuda-graph required --max-rows 64 --detach
$A chat "Hello"
python tests/gpu/probe_reload_time.py --repeat 2      # 默认重载 kernels.reference 和 core.plan
$A stop
```

- 模型目录只要 `config.json` 和 tokenizer；24 层 bf16 约 20 GiB，放不下就减层数。
- 看 `report.md` 第一张表里 `restore` 那一行的各阶段（不带探针），和各 worker 日志里最后一条 `core.plan:` 的 `seconds`（每个桶的录制时间）。
- 树里 `on_execute` 之下是重载和录图的分解；带探针的那几次 Python 密的部分会偏大，见 [kernel-reload-breakdown-plan.md](kernel-reload-breakdown-plan.md)「读结果时要注意」。

## 没有做的

- 没有在 GPU 上量任何东西；CPU 引擎不录图，execute 只有 0.02–0.05 秒。
- 只量了改 kernel 文件这一种变更。改配置的（B 组）不上传文件，但 check+plan 走的是同一条路。
- commit 的 0.17 秒、prepare 的 0.1 秒没有拆。
- 采样和 `cProfile` 各只跑了一轮。
