# AsterLatch

**给一张没有指向信息的 TESS 图像，恢复每个像素对应的天空坐标。** 程序先从星点形状辨认相机和 CCD，再用恒星之间的角距离匹配星表。即使删掉时间、相机编号和整段天球坐标头，也能从校准后的科学像素出发，导出带新坐标的 FITS。

[**在线试用**](https://eeeericxiao.github.io/asterlatch/?lang=zh) · [下载离线版与命令行程序](https://github.com/EeeEricxiao/asterlatch/releases/latest) · [English](README.md) · [实验报告](survey/RESULTS.md) · [构建检查](https://github.com/EeeEricxiao/asterlatch/actions/workflows/verify.yml)

[![AsterLatch 解算 TESS 第 7 扇区图像，标出配准星和局部像素](docs/lab.png)](https://eeeericxiao.github.io/asterlatch/?lang=zh)

## 从一颗星开始

打开网页后，浏览器会实际解算一张来自 NASA TESS 的南天验证图。它只包含 2,048 × 2,048 个浮点像素。打开「探测器识别」，把样本数降到 1，点几次「重新抽样」。观察模型看见一颗星时的判断，再把数量调回 512，比较 16 个探测器的得分。

回到「解算结果」，勾选「坐标网格」和「残差向量」。用「查找」定位 HIP 39688，放大检查星点与星表投影之间的差距。还可以打开「暗星」，查看没有参与配准的候选峰。你选择的文件始终在浏览器本地处理。[直接打开本地 FITS](https://eeeericxiao.github.io/asterlatch/?lang=zh&sample=0) 可以跳过 13 MB 的样例下载。[单文件离线版](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/AsterLatch.html) 已内置样例、模型和星表，下载后可断网打开。

## 在本地运行

从 [v0.1.0 发布页](https://github.com/EeeEricxiao/asterlatch/releases/tag/v0.1.0) 选择系统和处理器对应的 ZIP。先解压，保留可执行文件旁边的 `stars.acat`，再将 [s0007-2-3.f32](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/s0007-2-3.f32) 下载到同一个文件夹。以下示例使用 Windows PowerShell。

```powershell
.\asterlatch.exe solve --raw-f32 s0007-2-3.f32 --out sample --fits --sources
.\asterlatch.exe solve observation.fits --out plate --fits --pixel 1023.5 1023.5
```

第一条命令应该得到相机 2、CCD 3、约 (121.029055°, −15.969653°) 的视场中心、202 个配准内点和 8,514 个暗星候选。第二条命令读取自己的观测文件。Linux 和 macOS 用户把程序名改为 `./asterlatch`。每次用新的输出目录。批量处理时可连续指定多个文件，共用一次星表索引。

| 文件 | 内容 |
| --- | --- |
| `science.fits` | 裁切后的原始科学像素、新的 TAN-SIP 天球坐标和校验值 |
| `input.hdr` | 对应输入图像尺寸的坐标头。输入整幅图像时，另有裁切后的 `science.hdr` |
| `ties.csv` | 配准星编号、拟合位置、残差、权重和内点标记 |
| `sources.csv` | 可选的暗星读数，包含位置、局部亮度、背景和模型尺度 |
| `summary.json` | 视场中心、探测器、配准统计和坐标查询结果 |

仅适用于 **TESS 主任务的校准全帧图像**，单位为电子数每秒。支持未压缩、无额外缩放的 32 位浮点 FITS。完整图像高 2,078、宽 2,136。按 NumPy 下标，科学区域为 `image[:2048, 44:2092]`。也可以直接给裁好的 FITS，或使用 FITS 行序、小端浮点、恰好 16 MiB 的 `.f32`。输入前不要翻转、转置或调节亮度。

所有查询都使用裁切后从 0 开始的像素中心。查看器左下角为原点。原图从 0 开始的横坐标要加 44 列。天球查询使用十进制度数，逆变换落在图像外时返回 `null`。[文件与参数说明](docs/usage.md)

## 模型和几何算法各自做了什么

| 环节 | 做法 |
| --- | --- |
| 探测器识别 | 网络从 9 × 9 星点图块预测一组系数，再和芯片位置的多项式基函数组合。将多颗星的分数取平均，选择 16 套五阶光学模型之一。 |
| 全天匹配 | 在星表中建立 2,865,206 对恒星的角距离索引。亮星投票给出候选对应关系，再求三维旋转。整个过程不要求初始指向。 |
| 亮星定位 | 用实测像素响应生成训练样本，学习亚像素修正和相对可靠性。默认解将网络与对数峰值拟合组合，再稳健估计相机姿态。 |
| 暗星定位 | 在真实训练图像的背景上注入响应已知的星点，单独训练暗星模型。姿态确定后再测量，排除与探测器样本及配准候选重叠的图块。 |
| 导出 | 将切平面多项式直接转换成 TAN-SIP 坐标系。Rust 与 WebAssembly 共用推理代码，三个上线模型合计 68,566 个参数。 |

推理无需 Python 或 GPU。源码构建可用 Rust 1.91.1 执行 `cargo build --release --locked --offline`。命令行程序没有额外 Rust 包依赖。自行编译时通过 `--catalog stars.acat` 指定[星表](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/stars.acat)。[算法说明](docs/algorithm.md) · [Rust 示例](examples/pointing.rs) · [Python 示例](examples/read_plate.py)

## 北天盲测

在南天用 160 帧训练、48 帧验证。[冻结代码、参数和评价方案](https://github.com/EeeEricxiao/asterlatch/commit/398d97f178cb7cf7bc2131c6136456ab615e85ee) 后，读取北天 13 个观测扇区、每个扇区 16 个探测器的共 208 帧图像。纯几何基线拥有相同的星表和光学模型，通过几何匹配挑选探测器。

| 指标 | 混合方法 | 纯几何 |
| --- | ---: | ---: |
| 返回坐标解 | 208 / 208 | 208 / 208 |
| 与档案坐标比较，中心和全图 P95 都在 21 角秒内 | 207 / 208 | 207 / 208 |
| 每帧 33 × 33 网格误差 P95 的中位数 | 1.934″ | 2.017″ |
| 每帧预留恒星误差中位数的中位数 | 1.001″ | 1.232″ |
| 笔记本 CPU 单帧耗时中位数，已预热 | 10.95 ms | 13.82 ms |

**收益主要来自单星定位。** 预留了 23,587 个 HIP 编号，实际获得 12,249 次符合条件的对应观测。各自定位时，混合方法在 204 帧上降低了单星误差中位数。固定到相同的像素位置后，纯几何坐标在 131 帧上误差更低。按观测扇区重采样，网格 P95 配对差的区间跨过零。耗时不含文件读写、首次建索引和额外暗星测量。

[![三幅真实的坐标差异图，含最大局部偏差和唯一未达标图像](docs/regions.svg)](https://eeeericxiao.github.io/asterlatch/?lang=zh#evidence)

唯一未达标图像的中心只差 0.679″，但网格 P95 为 26.129″。另一幅通过的图像局部差异却达到 482.690″。我们对最大差距超过 21″ 的全部 23 个视场做了事后检查。在差异较大的 1,590 个暗星峰上，同样的像素坐标换用两套映射，混合解和档案解在 5″ 内分别得到 1,515 和 7 次去重后的 Gaia 匹配。这个极端子集不能代表整片天空，原始失败判定予以保留。

另有一组事先确定的 16 个角区，共 5,654 个暗星峰。固定天球映射后，专用暗星模型在其中 12 个区域把 P95 降到迭代响应拟合以下。两者的逐区 P95 中位数分别为 3.208″ 和 3.955″。这些数字受拥挤、邻星和星表筛选影响。[交互式逐帧结果](https://eeeericxiao.github.io/asterlatch/?lang=zh#evidence) · [完整实验报告](survey/RESULTS.md)

## 复现与边界

仅核查冻结清单、结果汇总和图表时，用 Python 3.12 标准库即可。

```sh
python -m survey.freeze
python -m survey.report --check
python -m survey.figures --check
```

在同一台 Windows 电脑的独立目录里，CUDA 重训的 13 个模型与另外 9 份文件全部逐字节一致。另一个纯 CPU 环境重算的 16 张表也完全一致。不同硬件和数值库上的逐字节结果仍需单独核验。[复现指南](docs/reproduce.md)

研究范围限于同一台仪器在不同观测方向上的迁移。其他仪器、不同曝光时长或预处理可能导致拒绝或误配。配准残差和模型给出的尺度都不能直接当成绝对天球精度。

源代码和自训模型使用 [MIT 许可证](LICENSE)。由 David Nash 的 HYG v4.1 改编的独立星表保留 CC BY-SA 4.0 许可。TESS 图像和标定数据来自 NASA 与 MAST，外部核查使用 Gaia DR3。[来源和署名](DATA.md)
