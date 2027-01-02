# G1　复算与验收

[事前方案](g1_generation.md) · [结果报告](../verified/g1_20270101_173036/README.md) · [完整表](../verified/g1_20270101_173036/tables.md) · [事后上界](g1_limits.md) · [SHA-256 清单](../verified/g1_20270101_173036/manifest.json)

## 1　复核现有结果，无需重训

在本地 `gb_feature_selection` 下执行。首条只校验报告和结果，第二条还核对源文件与派生输入，第三条在临时目录重建全部机器生成的结果，比较字节并检查交互页。归档文件不会被覆盖。

```powershell
python -B -m scripts.g1_rebuild
python -B -m scripts.g1_rebuild --all
D:/Anaconda/python.exe -B -m scripts.g1_rebuild --replay
```

[复算入口](../scripts/g1_rebuild.py)按顺序执行 `g1_report`、`g1_detail`、`g1_posthoc`、`g1_verify`、`g1_tables`、`g1_figures`、`g1_view`、`g1_check_view`。前四个模块的参数为 `<正式目录>/derived.json.gz <新输出目录>`，后四个只接收新输出目录。需要断言处于开启状态。校验器以标准库从混淆矩阵独立计算结果，复算整套表格还需要 NumPy 和 pandas。图形依赖 Matplotlib 和中文字体，交互核验在临时用户目录用无头 Chrome 执行。可由 `--chrome` 指定浏览器路径。

本次分析环境为 Windows、Python 3.12.3、NumPy 1.26.4、pandas 2.2.2、Matplotlib 3.9.2。字体、平台换行与依赖版本会影响逐字节比对，异平台优先分开检查指标与渲染差异。本次在空目录生成的 47 份 CSV、3 份检查 JSON、3 张图、完整表和独立 HTML 均与原结果逐字节一致。正文与校验清单单独维护。交互页的 420 种汇总筛选和 300 个前缀视图都通过浏览器检查。

**本地输入**包括 `runs/full3_20270101_165113_1990691/derived.json.gz`、`verified/c1_20270101_165113/folds.csv`、下面八个 G1 派生文件及本轮锁定的代码。无需原始数据或逐行预测。正式训练仍需服务器上既有的分组、缓存和运行环境。

## 2　a100 正式目录

基准目录为 `~/panyunze/projects/IFFS/gb_feature_selection`。为保护共享工作区的独立改动，本轮在其下新建 `runs/g1_XyDp2cVc` 作为隔离项目根目录，内部仍以 `gb_feature_selection/scripts/run_a100.sh` 为入口。共享启动脚本没有被本轮覆盖。服务器 Python 为 `~/miniconda3/envs/gb-demo/bin/python`。本轮运行使用 CPU，24 个低优先级并行任务，各数学库与单模型单线程。

| 内容 | 相对基准目录的位置 |
|---|---|
| 全量划分和特征登记 | `runs/full3_20261231_001413_1277185` |
| P1 训练规模、编码与 RF 输入 | `runs/full3_20270101_002949_1523601` |
| P2 内部归组 | `runs/full3_20270101_015029_1580841` |
| C1 基线和冻结文件 | `runs/full3_20270101_165113_1990691` |
| G1 试跑 | `runs/g1_XyDp2cVc/gb_feature_selection/runs/full3_20270101_173001_2024110` |
| G1 正式 | `runs/g1_XyDp2cVc/gb_feature_selection/runs/full3_20270101_173036_2026563` |
| 正式派生文件的本地副本 | 本地 `gb_feature_selection/runs/full3_20270101_173036_2026563` |

服务器使用 Python 3.12.16、NumPy 2.5.5、pandas 3.1.2、scikit-learn 1.10.0。确定输入后，先做选择，再锁定 150 份 `choices.json` 的 SHA-256，之后才做外层探针和 RF。三阶段耗时分别为 430.27、51.93、487.47 秒。这是共用基线缓存、多种设置并行的阶段时间，不能用于比较单个算法的速度。试跑与正式、主审计和终止原因重放的退出码均为 0。试跑 4 个配置、8 个前缀、168 条评价、41 个 RF，未计入正式汇总。

## 3　需要重新训练时

先确认上述基准目录的 C1 依赖、数据和各轮缓存仍然可用。只向全新工作区上传文件。下面的示例在本地 `gb_feature_selection` 下用 Python 运行，输出本次新工作区的相对路径。它通过 SCP 传输源文件并验证 SHA-256，沿用实际运行的隔离方式。保持 [G1 启动器](../scripts/g1_run_a100.sh) 的 LF 换行。

```python
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json, subprocess

base = 'panyunze/projects/IFFS/gb_feature_selection'
py = '$HOME/miniconda3/envs/gb-demo/bin/python'
def ssh(cmd):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','a100',cmd], text=True).strip()

stage = ssh('cd '+base+' && mktemp -d runs/g1_XXXXXXXX')
assert stage.startswith('runs/g1_') and len(stage.split('/')) == 2
ssh(f'cd {base} && mkdir {stage}/incoming')
core = [Path('scripts')/n for n in ['g1_balls.py','g1_generation.py','g1_prepare.py','g1_run_a100.sh']]
core += [Path('docs/g1_generation.md'),Path('tests/test_g1_generation.py')]
extra = [Path('scripts')/('g1_'+n+'.py') for n in
         ['audit','terminal','xcheck','groupcheck','limits','limitcheck','freedom']]
with TemporaryDirectory() as tmp:
    spec = Path(tmp)/'files.json'
    spec.write_text(json.dumps({f.name:sha256(f.read_bytes()).hexdigest() for f in core}))
    subprocess.run(['scp', *core, spec, f'a100:{base}/{stage}/incoming/'],check=True)
print(ssh(f'cd {base} && {py} -B {stage}/incoming/g1_prepare.py'))
work = f'{base}/{stage}/gb_feature_selection'
subprocess.run(['scp', *extra, f'a100:{work}/scripts/'],check=True)
for f in extra:
    assert ssh(f'cd {work} && sha256sum {f.as_posix()}').split()[0] == sha256(f.read_bytes()).hexdigest()
print(stage)
```

[工作区准备脚本](../scripts/g1_prepare.py)在新目录中复制已比对的依赖，把 G1 启动器就地命名为 `scripts/run_a100.sh`，并链接原始数据和四轮历史目录。该启动器专用于 G1。把下方 `STAGE` 设为上一步输出的新相对路径，勿填已有的正式目录。先试跑，确认完成后再用同一隔离工作区启动正式任务，两次会产生不同的输出目录。

```bash
set -eu
cd ~/panyunze/projects/IFFS/gb_feature_selection
test -n "$STAGE" && cd "$STAGE"
PY="$HOME/miniconda3/envs/gb-demo/bin/python"
(cd gb_feature_selection && "$PY" -B -m unittest discover -s tests -p 'test_g1_generation.py')
G1_JOBS=4 bash gb_feature_selection/scripts/run_a100.sh --g1 --smoke
G1_JOBS=24 bash gb_feature_selection/scripts/run_a100.sh --g1
```

在上面的隔离项目根目录继续，把 `R` 设置为正式启动器打印的 `runs/full3_...`。审计程序只写新文件，已存在时会停止。前两项复核正式选择及叶贡献，后五项是事后诊断。只有训练目录中的导出和计数文件用于本地汇总。

```bash
set -eu
cd gb_feature_selection
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
test -s "$R/done.json"
nice -n 15 "$PY" -B -m scripts.g1_audit "$R" --jobs 10
nice -n 15 "$PY" -B -m scripts.g1_terminal "$R" --jobs 6
for module in xcheck groupcheck limits limitcheck freedom; do
    nice -n 15 "$PY" -B -m "scripts.g1_$module" "$R"
done
```

| 派生文件 | 校验用途 |
|---|---|
| `derived.json.gz` | 原始配置、选择哈希、分数、控制信号、外层探针与混淆矩阵 |
| `g1_audit.json.gz` | 原树成员与新树细化、内外部候选得分、支持和控制信号 |
| `terminal.json.gz` | 最终叶的停止原因、标签熵差、候选贡献和两类攻击的覆盖 |
| `x_switch.json` | X 五字段 10% 的 3 次换列和误判重合 |
| `group_sensitivity.json` | 相同模型的每组等权混淆矩阵、最大误判组与配对差 |
| `training_limits.json` | Edge 1% 末端叶分差上界和原始分差 |
| `limit_check.json` | 独立计数的项数、最大绝对差与输入哈希 |
| `proposal_choices.json` | 1%、3% 既有提案重放与可改选区域的上界 |

复跑时将这八个文件按新运行名放在本地 `runs` 下，为分析选用新输出目录。按第一节模块顺序生成新结果即可。`--replay` 专用于验证本轮已归档的字节，重训产生的新目录与耗时会改变输入哈希。

## 4　验收记录

- [主流程](../scripts/g1_generation.py)与[备用提案](../scripts/g1_balls.py)运行时锁定的 20 个源文件和 150 个选择文件均已在 a100 复核。模型输入按有序列去重。核验 3,600 条旧设置评价，1,117 个可匹配的 C1 模型和 1,097 个 P1 模型逐矩阵一致。
- [主核验](../verified/g1_20270101_173036/checks.json)覆盖 28,214 个原叶、34,516 个新叶、600 个内部方向、2,082 项控制信号、12,346 个候选行、6,300 条评价、107,100 行类别指标和 420 个汇总单元。叶数为 300 个完整开发区前缀的累计量。
- [终止原因核验](../verified/g1_20270101_173036/terminal_checks.json)检查逐区域熵差、记录质量及候选得分加和。[事后核验](../verified/g1_20270101_173036/posthoc_checks.json)绑定原导出、重放脚本与结果，不更改任何正式选择。
- 本地 `.venv/Scripts/python.exe -B -m unittest discover -s tests` 运行 59 项，58 项通过，仅依赖 Linux `counts.so` 的一项跳过。a100 使用本次正式目录中的 `counts.so` 补跑 `test_safe.py`，全部 3 项通过。5 项 G1 生成测试在两地均通过，另有 1 项小样本穷举测试在本地通过。

