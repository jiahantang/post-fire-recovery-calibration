# Phase 0 环境检查报告

**Phase 0 复检通过（ok）。** 作者完成本机授权后，复用已有研究项目 [GEE_PROJECT]，成功读取 MCD64A1 首景索引。按阶段确认规则暂停，尚未开始 Phase 1。

## 实测结果

初检时 项目父目录 存在，deeprecover 尚不存在，无历史 Git 仓库、数据或报告。已创建规定目录，原始指令保存在 docs/SPEC.md。系统未找到 conda 命令，使用项目内 Micromamba 建立名为 deeprecover 的 conda 环境。环境和安装缓存位于 .local，依赖清单见 environment.yml，Windows 版本记录见 configs/requirements-win64.lock。Git 采用仓库本地自动化身份 DeepRecover Automation。

| 检查项 | 结果 |
| --- | --- |
| Python | 3.11.18，指定模块全部导入成功，uv pip check 通过 |
| PyTorch | 2.9.1+cu128，安装包 SHA-256 校验通过 |
| GPU | 实机 NVIDIA GeForce RTX 5080，与计划的 5060 不同。CUDA 12.8，torch.cuda.is_available() 为 True，32 × 32 全一矩阵在 GPU 相乘并逐元素核对通过 |
| R | PATH 中无 Rscript。借用已有便携版 R 4.6.2 只读检查，启动有语言区域警告。survival 已安装且可加载，cmprsk、riskRegression、randomForestSRC 未安装。没有修改其他项目 |
| Earth Engine | 首次检查因缺少授权失败。复检初始化成功，MODIS/061/MCD64A1 首景 system:index 为 2000_11_01。两次记录均已保留 |

检查记录见 runs/registry.csv，含脚本提交、UTC 时间、配置哈希和种子。日志见 logs/phase0_*.json、logs/r.log、logs/full.log。种子暂设 42，仅用于环境检查。

## 复核方法

已完成授权，当前无需重新登录。仅在凭据失效时由作者在项目环境运行 earthengine authenticate。下列命令从项目根目录复核环境和影像访问，每次检查会追加登记。

~~~powershell
Set-Location .
. .\scripts\env.ps1
& $uv pip check --python $py
& $py scripts/00_check.py
& Rscript --vanilla scripts/check_r.R
~~~

如后续要使用 R，在项目根目录的 R 会话中可安装到独立库，未执行以下命令。

~~~r
lib <- file.path(getwd(), ".local", "R-library")
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .libPaths()))
install.packages(c("cmprsk","riskRegression","randomForestSRC"), lib=lib, repos="https://cloud.r-project.org")
~~~

## Phase 1 前待作者决定

- 2003 年 1 月的完整火前窗口始于 2000 年 1 月，早于指定的 2001 年 1 月。需确定是否收紧入选起点，不能把无记录月份视为未过火。
- 从火前 36 月到火后 L 月含火灾月共有 37 + L 个月，与指定的 36 + L 相差一月。需确认张量是否跳过火灾月。
- 恢复起点可能在 landmark 之前，确认却需要之后的观测。需确定风险集如何处理此类样本，以及确认前发生再烧时的归类。尚未改动标签规则。
