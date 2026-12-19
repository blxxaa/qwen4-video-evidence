# Qwen4 Local Video Evidence CLI & Skill (Experimental Release)

基于本地 **Basalt** 服务的视频取证命令行工具与 Agent Skill，用于从本地录屏/教程视频中提取**可回查原片时间（PTS）的阶段边界**与**逐字画面文字**，并在首轮漏拍亚秒短提示或定位失败时执行定点补帧取证。

---

## 目录说明

```text
qwen4-video-evidence-release/
├── qwen4_video_cli.py          # 独立 CLI 入口（首轮 16+4 覆盖 + 定点补帧 + 定位兜底）
├── SKILL.md                    # Agent Skill 说明（已脱敏，可直接配合工作流使用）
├── requirements.txt            # Python 依赖清单
├── README.md                   # 本文档
├── LICENSE                     # MIT 许可证
└── demo/
    ├── demo_screen_recording.mp4  # 原创合成演示录屏（1280x720, 30fps, 18.0s, 无音轨）
    ├── demo_questions.txt         # 演示题目文件（阶段 + T1~T4 逐字字段）
    └── sample_output/             # 按本文命令实跑产出的参考输出
```

---

## 运行环境与 Basalt 启动方式

### 1. Python 依赖安装

需要 Python 3.10+：

```bash
pip install -r requirements.txt
```

### 2. Basalt 与模型版本

- **推理服务**：Basalt `v0.8.0`（OpenAI 兼容 `/v1/chat/completions` 接口）
- **模型权重**：`Qwen4-35B-A3B-NVFP4`（模型文件如 `Qwen4-35B-A3B-NVFP4.basalt`，需用户自行准备，不包含在本目录内）
- **默认请求别名**：`qwen4-35b-a3b-basalt`
- **默认服务地址**：`http://127.0.0.1:18080/v1/chat/completions`

参考启动参数（请将模型路径替换为你本地的权重路径）：

```bash
basalt-server \
  --model ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --alias qwen4-35b-a3b-basalt \
  --host 127.0.0.1 \
  --port 18080 \
  --gpu 0 \
  --max-context 8192 \
  --kv int8 \
  --ple-io direct \
  --vision dynamic \
  --mmap-experts
```

---

## 快速演示（相对路径）

先切换到本目录，再直接复制运行下面这条 PowerShell 单行命令（输出写入 `demo/run`，避免覆盖随包附带的参考输出 `demo/sample_output`）：

```powershell
python qwen4_video_cli.py --video demo/demo_screen_recording.mp4 --questions demo/demo_questions.txt --out-dir demo/run
```

运行完成后，输出目录会包含：

- `result.json`：结构化阶段边界（含原片 PTS 区间）、各字段最终答案、引用帧编号、原片 PTS、耗时拆解与用量统计
- `round1_grid.jpg`：首轮 20 帧取证网格图（16 帧均匀锚点 + 4 帧转场峰值，仅标 `F01`–`F20`）
- `cited_evidence/`：最终答案引用的原片/补看证据截图（文件名含字段编号、帧编号与原片秒数）
- 中间过程记录：`round1_frames.json`、`round1_stages.json`、`round1_text.json`、触发补帧时的 `reframe_T*_result.json` 及截图目录

---

## 命令行参数与功能说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--video` | 必填 | 本地视频路径 |
| `--questions` | 必填 | 题目文件路径（支持 `A. 阶段 + B. 逐字字段` 或纯 `T编号:` 字段） |
| `--out-dir` | 必填 | 输出目录 |
| `--api-url` | `http://127.0.0.1:18080/v1/chat/completions` | Basalt 对话接口地址 |
| `--model` | `qwen4-35b-a3b-basalt` | Basalt 模型别名 |
| `--total-frames` | `20` | 首轮候选帧总数 |
| `--uniform-frames` | `16` | 首轮均匀锚点帧数（剩余名额分给变化峰值） |
| `--reframe-step` | `0.1` | 补帧抽样间隔（秒） |
| `--batch-size` | `6` | 补帧每次请求的截图张数 |
| `--no-reframe` | 关闭 | 禁用未确认字段自动补帧，仅运行首轮 |
| `--early-stop` | 关闭 | **实验功能**：同一字段出现 2 个不同批次引用 2 张不同有效帧且逐字答案完全一致时提前停批 |

### 默认策略与可选实验开关

1. **默认全扫**：未确认字段盲定位转场中心帧后，向前后各扩一格构成包络窗口，默认扫描窗口内的全部批次，结合多数一致命中给出最终引用帧。
2. **`--early-stop`（可选实验功能）**：默认关闭。仅当两批分别引用两张不同有效帧且逐字答案完全一致时才提前停止，否则继续扫完窗口。
3. **定位失败兜底**：当盲定位返回「无法定位」或无效帧编号时，基于首轮阶段摘要与题目关键词/尾段线索抽取一次局部兜底窗口再补看；找不到任何线索则保留「未确认」。

---

## 已知限制与本机单次实测说明

### 已知限制

- **短阶段可能被合并**：首轮 20 帧网格主要按 16 个均匀锚点 + 4 个变化峰值采样。对于持续时间较短或画面变化幅度较小的相邻阶段（例如多屏连续代码对照过程中的短过渡段），模型仍可能将短阶段合并入相邻阶段；本实验版保留现有阶段提示词。
- 本机端到端仅面向本地视频、图像转帧与文本取证，不包含外部云端 API 上传逻辑。

### 实测验证记录（实验版基线，非跨环境通用基准）

- **兜底与同批对照结论**：**T9 在强制定位失败的复测中被兜底找回，同批帧对照少发了 1 次和 3 次请求，两项文字都读对。**
- **本机单次实测参考（仅作当前硬件与单样本记录，受模型单次请求波动影响）**：
  - 兜底复测（强制定位失败场景）：兜底命中末尾窗口并正确召回目标逐字文字与有效证据帧，单次准备耗时 `1.338s`，模型查询耗时 `12.893s`；无线索负样本未触发误补。
  - 同批帧全扫 vs `--early-stop` 单次对照 A（窗口 35 帧 / 6 批，仅少跑 1 批）：全扫 `6/6` 批耗时 `22.197s`，提前停止 `5/6` 批耗时 `8.971s`，两者逐字结果一致且均有有效证据帧。**注意：该场景仅少发 1 批请求，单次相差 13.23 秒主要反映当次模型响应耗时波动，不能将其视为 `--early-stop` 的稳定提速倍数。**
  - 同批帧全扫 vs `--early-stop` 单次对照 B（窗口 49 帧 / 9 批，少跑 3 批）：全扫 `9/9` 批耗时 `15.710s`，提前停止 `6/9` 批耗时 `10.604s`（本机单次实测减少 `5.11s`），两者逐字结果一致且均有有效证据帧。

---

## 许可证与素材来源

本项目的代码、文档、合成演示和参考输出按 MIT 许可证发布。外部依赖、Basalt 和模型权重各自适用其原始许可。详见 [LICENSE](LICENSE)。

| 组件 / 文件 | 来源 | 许可与分发说明 |
|---|---|---|
| `qwen4_video_cli.py`、`SKILL.md`、`README.md`、`requirements.txt` | 本项目原创脚本与文档 | MIT |
| `demo/demo_screen_recording.mp4`、`demo/demo_questions.txt`、`demo/sample_output/` | 使用 PyAV + Pillow 程序化生成的合成演示录屏及本地运行结果 | MIT |
| `av` (PyAV) | 外部 Python 依赖（未打包） | BSD-3-Clause（底层关联 FFmpeg，实际许可取决于用户本地安装的轮子构建） |
| `numpy` | 外部 Python 依赖（未打包） | BSD-3-Clause |
| `Pillow` | 外部 Python 依赖（未打包） | MIT-CMU |
| Basalt (`v0.8.0`) & `Qwen4-35B-A3B-NVFP4` | 外部本地推理引擎与模型权重（未打包） | 由用户自行按各自原始开源/模型许可协议下载运行，未包含在本目录内 |
