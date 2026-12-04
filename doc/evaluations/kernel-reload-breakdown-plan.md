# 重载 `kernels.deepinfer` 的 60 秒花在哪：现有记录、候选和 GPU 上的测量计划（2026-12-04）

- 记录人：Claude（Claude Code），应 mohan 的要求。
- 状态：**搁置**（2026-12-04 当天更新）。mohan 手上只有一张 5090，不去复现 4×SM100 上的那个数；改成在单卡上找一次 apply 的瓶颈，结果在 [apply-time-breakdown.md](apply-time-breakdown.md)。下面的候选和多卡步骤留着，等有 SM100 时用。探针的默认参数已经改成每个引擎都有的 `kernels.reference`，在 DS 引擎上跑要显式给 `--inject engine/kernels/deepinfer/unit.py --touch engine/kernels/deepinfer/mega.py`。
- GPU 上还没有跑；探针工具在 CPU 引擎上跑通了。没有改引擎的任何代码。
- 起因：想把热更新从"秒级"再往下压，先要知道一次重载里除了重录 CUDA graph 还有什么。4×SM100 上重载 `kernels.deepinfer` 记到过 58–74 秒，其中录图只有约 3 秒，剩下的约 55 秒没有人拆过。

## 现在能说的

1. **仓库里没有这 55 秒的分解。** 文档、提交信息和 `doc/evaluations/gpu-probes/logs/` 都查过，只有总数：

   | 记录 | 数 | 出处 |
   |---|---|---|
   | 双集体缓冲下重载 `kernels.deepinfer`（改 `mega.py`，`apply --source`） | 59.43 s、61.10 s | `doc/rsi/2026-11-16-ds1017-multi-gpu-hot-apply-and-fusion.md` |
   | 第一次把融合算子热改上去 | 72.02 s | 同上 |
   | `sched.token_budget` 改成 32,768（重建缓冲、重录图） | 60 s、64 s、71 s | 同上；`doc/rsi/2026-11-16-ds1017-prefill-overhead.md` |
   | `--wait-empty` 之后恢复桶 `[1..64]`（7 个桶） | 3.33 s | `…multi-gpu-hot-apply-and-fusion.md` |
   | 只重载层或 executor | 3–6 s | `doc/rsi/2026-11-16-ds1017-hot-apply-time-saved.md` |
   | 单卡、8 层，改 `kernels/deepinfer/ops.py` 一行 | 3 s | `doc/rsi/2026-11-14-ds1017-production-kernels.md` |

   变更结果里的 `timings_s` 只到阶段（check+plan、prepare、pause、execute、commit），`core.plan` 只记每个桶的录制秒数；单元运行时的 `ReloadReport` 没有每个单元的用时。所以 `execute` 里录图以外的部分现在看不到。

2. **这些数是旧代码上的。** 都在 `49b9932`（2026-11-16）上量的。三天后的 `3230c7a` 改了这条路径上的两处，之后没有人重新量过重载 `kernels.deepinfer`：
   - `SymmBuffer` 进了进程级的池（`sys._rsinfer_symm_buf_pool`）：单元卸载时只减引用，新实例的 `max_tokens` 不超过池里那个的容量就复用，不再销毁重建；
   - Engram 默认走 `NvlinkEngram`（`deepinfer.nvlink_engram`，对已有的表做 `symm_mem.rendezvous`），失败才退回 `deep_ep.EngramBuffer`。

   README 图 4(b) 给的 4×SM100 "Worker code + graphs" 是 5.55 秒，但原始数据不在仓库里，看不出那一行重载了 `kernels.deepinfer` 没有。**所以第一个要回答的问题是：现在的 master 上这次重载还要不要 60 秒。** 55 秒可能已经没了，只是没有记录。

3. **单卡 3 秒、四卡 60 秒**，差别是多 rank 才有的东西（集体缓冲、rank 之间互相等），不是 kernel 库本身的加载。

## 候选：`execute` 里录图以外可能有什么

按代码列的，哪一项占多少都还不知道。

| | 候选 | 在哪 | `49b9932` | 现在的 master |
|---|---|---|---|---|
| H1 | 销毁、重建 `SymmBuffer`（4 个 rank 的 NVLink 对称内存，集体操作） | `kernels/deepinfer/mega.py`：`Mega._release_symm`、`Mega.symm` | 每次重载都做 | 池里的够大就复用 |
| H2 | 销毁、重建 `EngramBuffer`，再把全部 Engram 表写进去 | `Mega._engram_buf`：`destroy`、`EngramBuffer(...)`（`use_cpu_rdma_storage=True`，要建 QP）、`all_gather` 各表的 scale、`write` | 每次重载都做 | 默认走 `Mega._nvlink_buf`：每张表一次 `rendezvous`，不拷表；退回时同左 |
| H3 | 派生权重重算：`Mega._cache` 在 `close` 里清空，重载后第一次前向重新合并 `wq_a + wkv`、`wq_b`、`wo_a`，重新检查 `lossless-bf16-linear` | `Mega._cached` 和调它的 `_qkv_weights`、`_qb_weights`、`_wv_weights`、`linear` | 有 | 有 |
| H4 | JIT：模块重新 import 以后进程里的编译结果没了；`kernels.version` 变了，`Layers._warm_prefill` 重跑 | `layers/ds1017/unit.py`；TileLang、Triton、DeepGEMM 各自的缓存 | 有（文档里：冷缓存首次约 70 秒，之后 5 秒） | 有 |
| H5 | `deep_gemm.locality_domain.get_balanced_sm_locality_domains()`，注释说它要等设备 | `Mega.symm` | 每次重建缓冲时 | 只在池没命中时 |
| H6 | 录图：每个桶一次 eager、一次录制、一次回放，再加 idle graph | `core/plan/unit.py` 的 `record` | 约 3.3 s / 7 桶 | 同左；桶数按启动参数 |
| H7 | 等别的 rank：一个 rank 慢，其余的在集体操作里等（`mega_moe` 有 60 秒的屏障） | 各 rank 的分解对不上时就是它 | 可能 | 可能 |

读代码时顺带看到的一处，没有验证：`Mega.symm` 里池中的缓冲不够大时会新建一个并覆盖池里的那一项，旧的那个没有 `destroy()`。如果 `SymmBuffer` 不靠析构释放对称内存，调大 `sched.token_budget` 的每次热改会漏一个。

## 怎么量：`tests/gpu/probe_reload_time.py`

照 skill「在引擎里做检查」的做法：探针写在工作区的一份拷贝里（带 `# PROBE`），不进仓库的单元。对一个空引擎依次做：

1. `install`：apply 拷贝。拷贝里 `--inject` 的模块（这里用 `engine/kernels/deepinfer/unit.py`）末尾多一段，import 时在重载线程上装 `sys.setprofile` 钩子：给这个线程的每个 Python 调用和 C 调用计时，用时不小于 `--threshold`（默认 0.05 秒）的写进进程目录下的 `reload_probe.trace`，带深度和调用处的行号。
2. `reload-N`（默认 2 次）：给 `--touch`（这里用 `engine/kernels/deepinfer/mega.py`，和 11-16 那两次一样）加一行注释，apply。这几次是被测的：旧单元卸载之前钩子就在了。
3. `uninstall`：apply 去掉钩子的拷贝。
4. `restore`：apply 仓库本身，身份回到探针之前的值。这一次没有钩子，它的 `timings_s` 是不带探针开销的对照。

然后按 apply 前后写进文件的标记取出每次被测重载的调用，只留参与者处理这次变更的那些（`Participant.on_prepare`、`on_execute`、`on_commit`、`on_resume` 之下的），按进程打印两样：按调用自身用时的排名（自身用时 = 它的总用时减去它下面被记下的调用），和长调用的树。结果在 `<run>/reload-probe/report.md`、`report.json`，原始记录也拷在那里。

工具自己中途死了也没关系：钩子在最后一次 import 它的 apply 之后 `--window` 秒（默认 900）自己卸掉；`apply --source <仓库>` 把代码改回去。

### 已经验证的（CPU，2026-12-04）

- 小的随机 Qwen 模型、`--device cpu` 的引擎，`--inject engine/kernels/reference/unit.py --touch engine/kernels/reference/ops.py`：install、reload、uninstall、restore 全部 `committed`，身份回到原值，报告里 `on_prepare`、`on_execute` 之下的调用按深度嵌套正确。
- 持着 GIL 的 C 调用（`sum(range(3e7))`，0.32 秒）记成了调用它的那一行上的 `C:builtins.sum`；模块再次 import 后钩子不断；过了 `--window` 钩子自己卸掉。
- pyright 0 错误。

没有验证的：`kernels.deepinfer` 本身（要 SM 10.0 和那四个库）、多 rank、录图期间带着钩子。钩子只在主机上记时间，不碰设备，按理不影响 capture，但没有试过。

### 试过、不能用的做法

**不要用 `faulthandler.dump_traceback_later` 做采样。** 第一版是它（解释器自带的看门狗线程，不拿 GIL 就能把各线程的栈写出来，本想用它看持 GIL 的长调用）。单独的脚本里好用，放进 CPU 引擎以后第一次采样 worker 进程就死了，变更以"resume 未确认、要求恢复"失败：Python 3.12 下不拿 GIL 去读一个正在跑的线程的帧，读到的是半截的帧。它只适合线程已经卡住的时候用。在 475 GiB 的引擎上这样死一次就是一次 20 分钟的冷启动。

### 读结果时要注意

- **钩子有开销**：每个调用两次回调，各约 0.3 微秒。长的 C 调用不受影响；Python 调用密的代码会被放大很多。CPU 上 `Participant._snapshots`（对 `sys.modules` 里每个模块做一次 `Path.resolve()`）不带钩子是 63 毫秒，带钩子记成 0.32 秒。所以只看秒级的项，总数以 `restore` 那次和步骤 1 的基线为准。
- 钩子只在装它的那个线程上。重载如果换了线程做，那次的记录是空的，报告里会看出来。
- 调用扩展类型（比如 `deep_gemm.SymmBuffer(...)`）不产生 C 调用事件，时间记在调它的 Python 函数的自身用时上（这里是 `Mega.symm`）。要看 C 以下，加 `--py-spy`（进程外，`py-spy record --native`；要装 py-spy，要有 ptrace 的权限）。

## 要 GPU 的部分：在 4×SM100 上按这个顺序跑

引擎用现在的 master 冷启动一次（约 20 分钟），之后都是热改。预计占用：冷启动之外约 15 分钟；做第 3 步的话再加一次冷启动。

0. 起引擎，发一个请求预热：

   ```sh
   ./deploy/serve_ds1017.sh serve --model /path/to/DeepSeek-V4.1-Flash-1017 --gpus 0,1,2,3
   ./deploy/serve_ds1017.sh chat "Hello"
   ```

   默认的桶是 `1 2 4 8 12 16 24 32 48 64 96 128`。要和 11-16 的矩阵对齐，另起一次时用 `deploy/rsinfer.py serve ... --graph-buckets 1 2 4 8 16 32 64`。

1. **基线，不带探针**：在一份拷贝里给 `engine/kernels/deepinfer/mega.py` 加一行注释，apply 两次，记下每次的 `timings_s` 和各 worker 日志里最后一条 `core.plan:` 的 `seconds`。

   ```sh
   WS=$(mktemp -d) && cp -r engine $WS/ && echo "# PROBE baseline 1" >> $WS/engine/kernels/deepinfer/mega.py
   ./deploy/serve_ds1017.sh control apply --source $WS --dry-run   # 计划里应当有 kernels.deepinfer 和 core.plan
   ./deploy/serve_ds1017.sh control apply --source $WS
   echo "# PROBE baseline 2" >> $WS/engine/kernels/deepinfer/mega.py
   ./deploy/serve_ds1017.sh control apply --source $WS
   ./deploy/serve_ds1017.sh control apply --source .
   ```

   这一步就回答了"现在还要不要 60 秒"。

2. **带探针**：

   ```sh
   python tests/gpu/probe_reload_time.py --run run/rsinfer --repeat 2 \
       --inject engine/kernels/deepinfer/unit.py --touch engine/kernels/deepinfer/mega.py
   ```

   用引擎的那个 Python 跑。四个 worker 各出一份分解；先看 `on_execute` 之下自身用时最大的几项对上了哪个候选，再看四个 rank 之间差多少（H7）。

3. **如果 master 上已经只有几秒**，要确认 55 秒当时是哪一项，有两条路，先试便宜的：
   - 在 master 上把旧路径逼出来：`apply --config '{"deepinfer.nvlink_engram": false}'` 之后重复第 2 步（走 `EngramBuffer`，H2）；`apply --config '{"sched.token_budget": <比现在大的值>}'` 时带着探针（池里的不够大，重建 `SymmBuffer`，H1、H5）。第二条用 `--inject engine/kernels/deepinfer/unit.py` 装好钩子以后手工 apply，再读 `reload_probe.trace`。
   - 还对不上，再在 `49b9932` 上冷启动重复第 1、2 步（工具不依赖引擎的版本，只要 `--inject`、`--touch` 的文件在）。

4. 哪个 C 调用占了大头而且看不出它在干什么，再带 `--py-spy` 跑一次第 2 步。

## 结果出来以后怎么用

| 看到的 | 说明 | 下一步 |
|---|---|---|
| master 上 `execute` 和各桶 `seconds` 之和差不多 | 55 秒已经被 `3230c7a` 去掉了，剩下的就是录图 | 做录图本身：只录接下来要用的桶，其余在步边界上补；每个版本只做一次 warm-up；撤回时把上一版的图留着直接换回 |
| H1、H2、H5 占大头 | 这些是状态，不是逻辑：缓冲和表不随 kernel 的代码变 | 放进状态单元跨重载保留（现在是 `sys.__dict__` 里的一个池，只管 `SymmBuffer`），重载时只重新绑定 |
| H3 占大头 | 派生权重只跟权重有关 | 按权重的地址和版本缓存到权重存储那一侧，kernel 单元重载不清 |
| H4 占大头 | 编译落在暂停期里 | 编译结果按源码哈希存盘；预热挪到 prepare 阶段，引擎还在服务时做（`kernels.cuda` 的构建步骤已经是这样） |
| 四个 rank 的分解差很多（H7） | 多数 rank 在等一个 rank | 看最慢的那个 rank 的分解；其余的时间是等出来的 |

这次没有碰的另外两块固定开销，量过的数在这里，供排优先级：单卡 1.4–2.3 秒的 apply 里 check+plan 占 0.7–1.0 秒（`core.manifest` 每次把全部约 260 个模块重新解析并遍历三遍语法树，在一台云主机的 CPU 上单独计时是 1.1 秒）、commit 约 0.4 秒（没有拆）。
