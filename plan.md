# 基于 CUDA 的并行 Cholesky 分解实验方案

## 1. 实验目标

本实验方案的目标不是单纯“跑通程序”，而是系统回答以下问题：

1. 并行 Cholesky 分解程序能否保持与串行程序一致的分解正确性。
2. 在不同矩阵规模下，GPU 并行实现相对于传统串行实现能够获得多大的时间收益。
3. 不同 GPU 后端和不同自定义并行策略之间是否存在明显性能差异。
4. 优化串行后端 `serial_mkl` 与朴素串行后端 `serial_naive` 的差距有多大，GPU 并行是否仍具备明显优势。
5. 基于上述实验结果，能否支撑“基于 GPU 的并行算法具有重要性和必要性”这一论文结论。

---

## 2. 实验问题与假设

### 2.1 实验问题

- Q1：并行后端得到的分解结果是否与串行后端一致。
- Q2：随着矩阵规模增大，GPU 并行程序的加速效果是否更明显。
- Q3：cuSolver、cuBLAS 和自定义 CUDA 策略之间的性能是否存在层次差异。
- Q4：在本课题实现中，自定义并行策略中哪一种更适合作为论文重点展示方案。

### 2.2 实验假设

- H1：所有参与对比的后端在容差范围内都能通过正确性验证。
- H2：小规模矩阵下 GPU 可能不占优，但中大规模矩阵下 GPU 会明显快于 `serial_naive`。
- H3：`serial_mkl` 会优于 `serial_naive`，但在更大规模矩阵下仍难以超过 GPU 并行后端。
- H4：`parallel_custom` 中的 `blocked` 或 `recursive` 策略更有机会在较大规模下表现出较好性能。

---

## 3. 实验环境

建议在论文中将实验平台单独列为一小节。当前机器已经确认的信息如下：

| 项目 | 内容 |
|------|------|
| 操作系统 | Windows 10.0.26200.8117 |
| CUDA Toolkit | 11.8 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU 显存 | 4096 MiB |
| NVIDIA 驱动 | 552.12 |
| 编译器 | Visual Studio 2022 + MSVC 19.39 |
| 构建工具 | CMake 3.26 |
| MKL | Intel oneAPI MKL，根目录 `D:/Program/Intel/oneAPI` |

建议补充记录但当前未自动获取到的信息：

- CPU 具体型号；
- 系统内存容量；
- CUDA Driver Version；
- 实验时是否接电、是否关闭后台高占用程序。

---

## 4. 实验对象与对比组

### 4.1 串行对比组

- `serial_naive`：传统串行基线。
- `serial_mkl`：优化串行基线，用于衡量 CPU 端高性能库的提升效果。

### 4.2 并行对比组

- `parallel_cusolver`：基于 cuSolver 的并行实现。
- `parallel_cublas`：基于 cuBLAS 的并行实现。
- `parallel_custom --variant column_parallel`
- `parallel_custom --variant blocked`
- `parallel_custom --variant rank_update`
- `parallel_custom --variant recursive`

### 4.3 论文分层展示

- 第一层：`serial_naive` 对比 `serial_mkl`，说明 CPU 优化效果。
- 第二层：`serial_naive` 对比 GPU 库后端，说明 GPU 并行优势。
- 第三层：GPU 库后端对比自定义 CUDA 策略，说明本课题自定义实现的意义。
- 第四层：自定义策略内部对比，说明策略设计和参数选择对性能的影响。

---

## 5. 实验变量设计

### 5.1 自变量

- 后端类型：串行 / 并行 / 自定义并行策略。
- 矩阵规模 `n`。
- 自定义策略类型 `variant`。
- 分块大小 `block-size`。

### 5.2 因变量

- 分解是否成功；
- 分解时间 `compute_ms`；
- 端到端总时间 `total_ms`；
- GPU kernel 时间 `kernel_ms`；
- 主机到设备传输时间 `host_to_device_ms`；
- 设备到主机传输时间 `device_to_host_ms`；
- 重构误差 `reconstruction_max_abs`；
- 相对误差 `reconstruction_rel_fro`；
- 相对串行基线的加速比。

### 5.3 控制变量

- `numeric_type` 固定为 `double`；
- 存储布局固定为 `row_major`；
- 并行实验统一使用 `triangle=lower`；
- 同一组实验中随机种子固定；
- 相同规模和后端使用相同的 `warmup` 与 `repeats`；
- 实验期间尽量关闭后台占用 GPU 的程序。

---

## 6. 实验配置建议

为避免打印矩阵对性能测试造成干扰，建议单独准备一份性能实验配置，例如：

```ini
numeric_type=double
random_seed=42
diagonal_shift=2.0
print_matrix=false
print_factor=false
print_expected_factor=false
print_validation_details=true
save_outputs=true
output_dir=output
print_precision=6
validation_tolerance=0
benchmark_repeats=5
```

说明：

- 正确性实验可以打开 `print_validation_details`，必要时保留分解结果文件；
- 大规模性能测试应关闭矩阵和因子打印；
- 建议 `warmup=2`，`repeats=5` 或 `10`；
- 在 4GB 显存条件下，性能实验推荐从 `256` 起步，逐步增加到 `4096`，条件允许时可尝试 `6144`。

---

## 7. 具体实验设计

### 实验一：正确性验证实验

**目的**

验证各后端输出的 Cholesky 因子在数值上正确，并与串行基线保持一致。

**推荐规模**

- `n = 64, 128, 256, 512`

**对比对象**

- `serial_naive`
- `serial_mkl`
- `parallel_cusolver`
- `parallel_cublas`
- `parallel_custom` 的四种策略

**记录指标**

- 是否成功；
- `reconstruction_max_abs`；
- `reconstruction_rel_fro`；
- 相对于 `serial_naive` 的因子最大差值。

**预期结论**

所有可用后端在容差范围内均通过验证，说明并行程序没有牺牲正确性。

---

### 实验二：串行基线性能对比实验

**目的**

比较传统串行实现与优化串行实现之间的差异，为后续 GPU 实验提供更完整的 CPU 基线。

**推荐规模**

- `n = 256, 512, 1024, 2048, 3072, 4096`

**对比对象**

- `serial_naive`
- `serial_mkl`

**记录指标**

- `compute_ms`
- `total_ms`
- `speedup_vs_serial_naive(serial_mkl)`

**预期结论**

`serial_mkl` 在中大规模下应优于 `serial_naive`，说明高性能数学库对串行程序有明显优化作用。

---

### 实验三：GPU 并行加速实验

**目的**

证明 GPU 并行实现相对于传统串行实现具有执行效率优势，这是论文最核心的实验。

**推荐规模**

- `n = 256, 512, 1024, 2048, 3072, 4096`
- 如显存允许，可扩展到 `6144`

**对比对象**

- `serial_naive`
- `parallel_cusolver`
- `parallel_cublas`
- `parallel_custom --variant recursive`

说明：若论文篇幅有限，可以先把 `recursive` 作为自定义策略代表，再将其他策略放到扩展实验。

**记录指标**

- `compute_ms`
- `total_ms`
- `kernel_ms`
- `speedup_vs_serial_naive`

**预期结论**

- 小规模矩阵下 GPU 可能因启动与传输开销不占优；
- 中大规模矩阵下 GPU 并行实现应获得更高的执行效率；
- 该实验可直接支撑“GPU 并行算法具有重要性和必要性”的结论。

---

### 实验四：自定义 CUDA 策略对比实验

**目的**

分析不同自定义并行策略的性能差异，体现本课题在 CUDA 算法设计层面的工作量与价值。

**推荐规模**

- `n = 1024, 2048, 3072, 4096`

**对比对象**

- `parallel_custom --variant column_parallel`
- `parallel_custom --variant blocked`
- `parallel_custom --variant rank_update`
- `parallel_custom --variant recursive`

**记录指标**

- `compute_ms`
- `kernel_ms`
- `strategy_summary`
- 策略诊断信息

**预期结论**

不同策略适用范围不同，可据此解释为什么某一策略更适合作为论文主展示方案。

---

### 实验五：分块大小敏感性实验

**目的**

分析 `block-size` 对性能的影响，为解释策略参数选择提供证据。

**推荐对象**

- `parallel_custom --variant blocked`
- `parallel_custom --variant rank_update`
- `parallel_custom --variant recursive`
- 可选：`parallel_cublas`

**推荐规模**

- `n = 1024, 2048, 4096`

**推荐参数**

- `block-size = 16, 32, 64, 96, 128`

**记录指标**

- `compute_ms`
- `kernel_ms`
- 最优块大小对应的加速比

**预期结论**

块大小并非越大越好，需要在并行度、访存效率和 kernel 调度之间折中。

---

## 8. 实验执行顺序

建议按以下顺序进行，避免一次性做太多导致数据混乱：

1. 先做正确性实验，确认所有后端结果可靠。
2. 再做 `serial_naive` 与 `serial_mkl` 的 CPU 基线对比。
3. 然后做 GPU 并行加速实验，得到论文核心图表。
4. 最后补做自定义策略对比和分块大小敏感性实验。

这样安排的好处是：一旦核心实验已经得到可靠结论，后续实验可以作为增强论证，而不是阻塞主线。

---

## 9. 命令模板

### 9.1 构建

```powershell
cd D:\DeskTop\GraduationProject\V2_program\program
cmake -S . -B build_task2 -G "Visual Studio 17 2022" -A x64 -DENABLE_MKL=ON -DMKL_ROOT=D:/Program/Intel/oneAPI
cmake --build .\build_task2 --config Release
```

### 9.2 正确性实验

```powershell
.\build_task2\Release\cholesky_serial.exe 256 --backend serial_naive --config .\config.txt
.\build_task2\Release\cholesky_serial.exe 256 --backend serial_mkl --config .\config.txt
.\build_task2\Release\cholesky_parallel.exe 256 --backend parallel_cusolver --config .\config.txt
.\build_task2\Release\cholesky_parallel.exe 256 --backend parallel_custom --variant recursive --config .\config.txt
```

### 9.3 串行基线性能实验

```powershell
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend serial_mkl --warmup 2 --repeats 5 --output .\output\cpu_baseline_n2048.csv
```

### 9.4 GPU 并行性能实验

```powershell
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend parallel_cusolver --warmup 2 --repeats 5 --output .\output\cusolver_n2048.csv
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend parallel_cublas --warmup 2 --repeats 5 --output .\output\cublas_n2048.csv
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend parallel_custom --variant recursive --warmup 2 --repeats 5 --output .\output\custom_recursive_n2048.csv
```

### 9.5 自定义策略与分块大小实验

```powershell
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend parallel_custom --variant blocked --block-size 32 --warmup 2 --repeats 5 --output .\output\blocked_bs32_n2048.csv
.\build_task2\Release\cholesky_benchmark.exe 2048 --backend parallel_custom --variant recursive --block-size 64 --warmup 2 --repeats 5 --output .\output\recursive_bs64_n2048.csv
```

---

## 10. 数据整理与论文图表建议

建议最终形成以下表格和图形：

- 表 1：实验平台配置表；
- 表 2：各后端正确性验证结果表；
- 表 3：`serial_naive` 与 `serial_mkl` 性能对比表；
- 图 1：不同后端运行时间随矩阵规模变化曲线；
- 图 2：GPU 后端相对 `serial_naive` 的加速比曲线；
- 图 3：不同自定义策略的运行时间柱状图；
- 图 4：不同 `block-size` 对性能影响曲线；
- 表 4：代表性规模下各后端误差与加速比汇总表。

论文中的分析重点建议如下：

- 先证明“结果正确”；
- 再说明“串行优化有效，但提升有限”；
- 最后强调“GPU 在中大规模问题上具有更明显优势”；
- 对自定义策略给出合理解释，而不是只给快慢排序。

---

## 11. 风险与控制措施

### 11.1 可能风险

- 小规模矩阵下 GPU 不一定比 CPU 快；
- 打印矩阵会严重干扰计时；
- 后台程序会影响 GPU 计时稳定性；
- 显存容量限制会导致超大规模矩阵无法运行；
- 不同重复次数下统计结果可能波动。

### 11.2 控制措施

- 明确区分“小规模不占优”和“中大规模占优”；
- 所有性能实验关闭矩阵与因子打印；
- 固定随机种子、预热次数和重复次数；
- 每组数据至少重复 5 次，取平均值；
- 超过显存上限的规模不纳入正式对比结论。

---

## 12. 预期结论

如果实验结果符合预期，结论可以围绕以下逻辑展开：

1. 串行与并行实现均能正确完成 Cholesky 分解，说明程序设计正确。
2. `serial_mkl` 相较于 `serial_naive` 有一定优化效果，但仍属于 CPU 串行思路。
3. 随着矩阵规模增大，GPU 并行后端在运行时间上逐渐展现明显优势。
4. 自定义 CUDA 策略能够在一定程度上逼近或补充库后端表现，说明并行算法设计具有研究意义。
5. 因此，基于 GPU 的并行算法对于提高 Cholesky 分解执行效率具有现实必要性。
