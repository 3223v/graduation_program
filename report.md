# 基于 CUDA 的并行 Cholesky 分解实验报告

## 1. 实验说明

本实验按照 `doc/plan.md` 中的方案执行，但结合当前实验平台做了范围收敛，以保证实验可以在一台 4GB 显存的 RTX 3050 Laptop GPU 上稳定完成，并且能够在有限时间内生成可用于论文正文的图表和结论。

本次实验共执行 50 组 benchmark 任务，覆盖以下内容：

- 正确性验证实验；
- CPU 串行基线实验；
- GPU 主性能实验；
- 自定义 CUDA 策略对比实验；
- 分块大小敏感性实验。

实验自动化与绘图均已脚本化：

- 运行脚本：`scripts/run_experiments.py`
- 绘图脚本：`scripts/plot_results.py`
- 实验配置：`configs/benchmark_config.txt`

---

## 2. 实验环境

| 项目 | 内容 |
|---|---|
| 操作系统 | Windows 10.0.26200.8117 |
| CUDA Toolkit | 11.8 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU 显存 | 4096 MiB |
| NVIDIA 驱动 | 552.12 |
| 编译器 | Visual Studio 2022 + MSVC 19.39 |
| 构建工具 | CMake 3.26 |
| MKL | Intel oneAPI MKL，根目录 `D:/Program/Intel/oneAPI` |

实验配置说明：

- 数据类型固定为 `double`；
- 存储布局固定为 `row_major`；
- 并行实验统一使用 `triangle=lower`；
- 为避免大规模随机矩阵在预检查阶段出现数值不稳定，实验配置将 `diagonal_shift` 提高到 `10.0`；
- 性能实验关闭矩阵与因子打印，避免 I/O 干扰；
- 正确性实验使用 `repeats=1`，性能实验统一使用 `warmup=1, repeats=2`。

---

## 3. 实验范围

结合当前硬件条件，本次正式实验的矩阵规模选择如下：

- 正确性实验：`n = 64, 128, 256, 512`
- CPU 基线实验：`n = 256, 512, 1024, 2048`
- GPU 主实验：`n = 256, 512, 1024, 2048`
- 自定义策略实验：`n = 1024, 2048`
- 分块大小实验：`n = 2048`

没有把 `3072` 和 `4096` 规模纳入正式整套实验，主要是因为 benchmark 每次都会同时运行 `serial_naive` 基线，而 `serial_naive` 的复杂度为 `O(n^3)`。在当前实验平台上继续向更大规模扩展会显著增加总实验时间，不利于在一轮实验中同时完成全部图表和报告整理。

---

## 4. 正确性验证实验

本实验选取 `serial_mkl`、`parallel_cusolver`、`parallel_cublas` 和 `parallel_custom_recursive` 四类代表性后端，在 `64~512` 规模上验证数值正确性。

### 4.1 正确性结果表

| backend | variant | tested_sizes | max_abs_error | avg_compute_ms |
|---|---|---|---|---|
| parallel_cublas | - | 64, 128, 256, 512 | 1.24345e-14 | 3.017 |
| parallel_cusolver | - | 64, 128, 256, 512 | 1.24345e-14 | 2.103 |
| parallel_custom | recursive | 64, 128, 256, 512 | 1.06581e-14 | 105.795 |
| serial_mkl | - | 64, 128, 256, 512 | 1.24345e-14 | 4.753 |

### 4.2 结果分析

- 所有实验组均成功完成分解并通过校验；
- 本轮实验中观测到的最大绝对误差为 `1.24345e-14`，处于 `double` 精度下可接受范围；
- 因此可以认为当前项目的串行和并行实现都具备较好的数值正确性，后续性能分析建立在可信的结果基础上。

---

## 5. CPU 串行基线实验

本实验对比 `serial_naive` 与 `serial_mkl`，用于说明在 CPU 端引入高性能数学库后，串行程序仍然属于串行计算范式，但性能会明显提升。

### 5.1 CPU 基线结果表

| backend | n | compute_ms | total_ms | speedup_vs_serial_naive |
|---|---:|---:|---:|---:|
| serial_mkl | 256 | 0.699 | 6.700 | 3.340 |
| serial_mkl | 512 | 4.706 | 47.873 | 4.034 |
| serial_mkl | 1024 | 29.762 | 339.819 | 5.194 |
| serial_mkl | 2048 | 205.566 | 3244.110 | 6.917 |

### 5.2 结果分析

- `serial_mkl` 在全部测试规模上都优于 `serial_naive`；
- 随着矩阵规模增大，`serial_mkl` 的加速比从 `3.340x` 提升到 `6.917x`；
- 这说明高性能数值库对串行 Cholesky 分解有明显优化作用；
- 但即便如此，CPU 串行优化仍然没有改变其串行本质，后续仍需要和 GPU 并行实现继续比较。

---

## 6. GPU 主性能实验

本实验选择三类代表性 GPU 后端：

- `parallel_cusolver`
- `parallel_cublas`
- `parallel_custom_recursive`

并统一以 `serial_naive` 作为对照基线。

### 6.1 主实验结果表

| series | n | compute_ms | kernel_ms | speedup_vs_serial_naive |
|---|---:|---:|---:|---:|
| parallel_cublas | 256 | 0.956 | 0.691 | 2.495 |
| parallel_cublas | 512 | 2.816 | 1.542 | 6.501 |
| parallel_cublas | 1024 | 10.760 | 8.271 | 13.341 |
| parallel_cublas | 2048 | 109.976 | 103.626 | 12.594 |
| parallel_cusolver | 256 | 0.871 | 0.871 | 2.959 |
| parallel_cusolver | 512 | 2.533 | 2.533 | 7.298 |
| parallel_cusolver | 1024 | 11.065 | 11.065 | 12.997 |
| parallel_cusolver | 2048 | 120.036 | 120.036 | 12.789 |
| parallel_custom_recursive | 256 | 18.473 | 16.319 | 0.131 |
| parallel_custom_recursive | 512 | 39.017 | 34.625 | 0.466 |
| parallel_custom_recursive | 1024 | 81.260 | 69.929 | 1.774 |
| parallel_custom_recursive | 2048 | 260.903 | 217.183 | 5.368 |

### 6.2 主实验图

![Runtime Comparison](./figures/runtime_main.png)

![Speedup Comparison](./figures/speedup_main.png)

### 6.3 结果分析

- `parallel_cusolver` 和 `parallel_cublas` 在全部规模上都优于 `serial_naive`；
- 最优加速比出现在 `parallel_cublas`、`n=1024` 的情况下，达到 `13.341x`；
- 在 `n=2048` 时，`parallel_cusolver` 和 `parallel_cublas` 依然保持大约 `12.6x~12.8x` 的加速效果；
- 这表明随着矩阵规模增大，GPU 并行程序确实能够获得显著时间收益；
- `parallel_custom_recursive` 在小规模下明显慢于 `serial_naive`，到 `n=1024` 才开始体现并行收益，在 `n=2048` 时加速比达到 `5.368x`；
- 因此，论文中应明确区分“成熟 GPU 库后端”和“自定义 CUDA 实现”的性能层级，不宜把二者混为一谈。

---

## 7. 自定义 CUDA 策略对比实验

本实验比较 `parallel_custom` 的四种策略，以观察不同并行设计的性能差异。

### 7.1 自定义策略结果表

| variant | n | compute_ms | kernel_ms | speedup_vs_serial_naive |
|---|---:|---:|---:|---:|
| blocked | 1024 | 117.417 | 78.843 | 1.225 |
| blocked | 2048 | 465.596 | 226.272 | 2.978 |
| column_parallel | 1024 | 81.548 | 78.988 | 1.773 |
| column_parallel | 2048 | 285.455 | 277.255 | 4.932 |
| rank_update | 1024 | 111.243 | 73.581 | 1.300 |
| rank_update | 2048 | 478.579 | 224.020 | 2.988 |
| recursive | 1024 | 81.693 | 71.147 | 1.742 |
| recursive | 2048 | 233.874 | 198.663 | 6.022 |

### 7.2 自定义策略图

![Custom Variant Comparison](./figures/custom_variants.png)

### 7.3 结果分析

- 在 `n=1024` 时，`column_parallel` 与 `recursive` 的性能接近，其中 `column_parallel` 略快；
- 在 `n=2048` 时，`recursive` 明显优于其他三种策略，达到 `6.022x` 的加速比；
- `blocked` 和 `rank_update` 在当前实现下表现相近，但都明显落后于 `recursive`；
- `column_parallel` 在中等规模下表现较稳，但在更大规模时不如 `recursive`；
- 因此，如果论文需要从自定义 CUDA 策略中选一个重点展示对象，`recursive` 更适合作为主方案，`column_parallel` 可作为中等规模下的对照方案。

---

## 8. 分块大小敏感性实验

本实验只针对 `blocked` 和 `recursive` 两类较有代表性的策略，在 `n=2048` 下扫描不同 `block-size`。

### 8.1 最优块大小结果表

| variant | target_block_size | compute_ms | speedup_vs_serial_naive |
|---|---:|---:|---:|
| blocked | 128 | 257.132 | 5.330 |
| recursive | 32 | 267.745 | 5.560 |

### 8.2 分块敏感性图

![Block Size Sensitivity](./figures/block_sensitivity.png)

### 8.3 结果分析

- `blocked` 策略的性能随块大小增大而逐步改善，在本轮实验中 `block-size=128` 最优；
- `recursive` 策略在较小块大小时更有优势，其中 `block-size=32` 最优；
- 这说明不同策略的最佳参数并不一致；
- 因此在论文中不能简单地给出统一块大小，而应强调“参数需要结合策略结构和硬件特性进行调优”。

---

## 9. 结论

基于本轮实验，可以得到以下结论：

1. 所有参与对比的串行与并行后端均通过了数值正确性验证，最大绝对误差控制在 `1e-14` 量级。
2. `serial_mkl` 相对于 `serial_naive` 具有明显优化效果，在 `n=2048` 时达到 `6.917x` 加速。
3. GPU 库后端表现最突出，其中 `parallel_cusolver` 和 `parallel_cublas` 在 `n=1024~2048` 上稳定取得约 `13x` 级别加速。
4. 自定义 CUDA 实现中，`recursive` 是更适合作为论文重点分析的策略；`column_parallel` 在中等规模下也具备一定竞争力。
5. 分块大小对性能影响显著，不同策略对应的最优块大小不同。
6. 因此，本实验可以支撑论文中的核心结论：基于 GPU 的并行 Cholesky 分解程序在中大规模问题上具有明显执行效率优势，体现了 GPU 并行算法的重要性和必要性。

---

## 10. 复现实验产物

本次实验相关产物已全部写入 `experiment` 目录：

- 原始 CSV：`data/raw/`
- 汇总 CSV：`data/processed/`
- Markdown 表格：`data/processed/*.md`
- 图像：`figures/`
- 运行日志：`logs/`
- 自动化脚本：`scripts/run_experiments.py`
- 绘图脚本：`scripts/plot_results.py`

完整复现步骤：

```powershell
cd D:\DeskTop\GraduationProject\V2_program
python .\experiment\scripts\run_experiments.py
python .\experiment\scripts\plot_results.py
```
