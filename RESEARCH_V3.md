# 低显存 AI 工作台 v3.0.0 — 第四轮深度调研报告（RESEARCH_V3）

> 调研日期：2026-12-30（Asia/Shanghai）。所有链接均为本轮实际访问/检索到的公开页面（检索日期 2026-12-30）；标注「已核实」的是官方仓库 / 文档 / 模型卡原文或本轮检索到的源码片段；标注「未验证」的是本沙盒没有 RTX 5070 8GB / ComfyUI 运行时 / 模型权重可复现，须在本机实测确认。
> 目标机：Windows · RTX 5070 笔记本 8GB（Blackwell sm_120）· 32GB 内存 · ComfyUI（SDXL / FLUX.2 klein）+ WanGP（MiniMax H3）· 模型在 E 盘 · 成品 `E:\成品`。

---

## 0. 一页结论（先看这里）

| 议题 | 本轮结论 | 落到 v3.0.0 的哪里 |
| --- | --- | --- |
| 本地配音 TTS（GPU） | **Qwen3-TTS**（Apache-2.0，2026-01-22 开源，0.6B/1.7B 共 5 个模型，10 种语言含普通话，3 秒参考音频克隆）。社区实测峰值显存（bf16 + SDPA）：CustomVoice 0.6B ≈ **2.8 GiB**、CustomVoice/VoiceDesign 1.7B ≈ **3.8 GiB**、Base 0.6B 克隆 ≈ **5.6 GiB**、Base 1.7B 克隆 ≈ **7.5 GiB**（开 FlashAttention2 再省 15–20%）。8GB 卡上推荐 **0.6B-CustomVoice（预设 9 音色）或 0.6B-Base（克隆）**，1.7B 克隆档贴边、**必须与 ComfyUI/WanGP 串行互斥**。官方 `pip install -U qwen-tts`，Python 侧 `Qwen3TTSModel.from_pretrained(...)`；第三方 `qwen3-tts-cli`（Apache-2.0）提供 `speak/design/clone` 子命令。 | `app/audio_pipeline.py`（TTS 注册表 + `gpu_mutex` 串行） |
| 超轻 CPU TTS | **Kokoro-82M**（Apache-2.0，82M 参数；`kokoro-onnx` MIT，fp32 ~300MB / int8 ~110MB，纯 CPU 数百 MB 内存；中文需 `misaki[zh]` 或官方 `KPipeline(lang_code='z')`，v1.1-zh 有 100 个中文音色 `zf_001…` / `zm_001…`，**不支持声音克隆**）；**Piper**（引擎 `piper1-gpl` 为 **GPL-3.0-or-later**，语音各自有 MODEL_CARD 许可，实时率最高但音质/音色少，无克隆）；**Edge TTS** 是微软 Edge「朗读」的**非官方在线接口**（需联网、不保证可用、不适合离线/商用，不集成为本地后端）。 | `audio_pipeline.py` 的 `kokoro_onnx`（CPU/外部命令）与 `custom_command` 通用外部命令 TTS |
| 本地 BGM 音乐（GPU） | **ACE-Step 1.5**（MIT，GitHub `ACE-Music/ACE-Step-1.5`）。官方口径：**≥4GB 显存可跑 DiT-only**，≥6GB 可带 LLM；**6–8GB 档 = 2B turbo + INT8 + CPU offload**（LM 可选 `acestep-5Hz-lm-0.6B`，后端用 `pt`）；8–12GB 才推荐 `vllm`；XL（4B DiT，2026-04-02 发布）要 ≥12GB（offload）。核心模型约 10GB 磁盘，需单独 Python 3.11–3.12 环境。`uv run acestep-api` 起 REST（默认 8001）或 `python acestep/api_server.py`；Python API `from acestep.inference import GenerationParams, GenerationConfig, generate_music`。**必须与生图/生视频错峰，走 `gpu_mutex`。** | `audio_pipeline.py` 的 `ace_step_1_5` 适配器 + 本地音频库混音 |
| 智能抠图 | **SAM 3 / 3.1 已进 ComfyUI 原生**（PR #13408，2026-04-23 合并，v0.20.0 起；节点 `SAM3_Detect`，输入 `model/image/conditioning/threshold/refine_iterations/individual_masks/bboxes/positive_coords/negative_coords`）；官方重打包 `Comfy-Org/sam3.1` 的 `sam3.1_multiplex_fp16.safetensors` 1.75GB 放 `models/checkpoints/`，`Load Checkpoint → CLIP Text Encode → SAM3 Detect`，文本提示支持 `cat:3` 计数。许可改为 **SAM License（2025-11-19）**：允许商用，禁军事/核/间谍/逆向工程，Meta 可即时改条款——**不是 OSI 开源**。**SAM 2 / 2.1 仍是 Apache-2.0**（`facebookresearch/sam2`），8GB 下更轻但无文本提示。**rembg**（代码 MIT，v2.0.98，2026-12-24，需 Python ≥3.12）；**⚠ 默认模型已换成 `bria-rmbg`（BRIA RMBG-2.0，商用需付费协议）**，调用必须**显式 `-m u2net` 或 `-m isnet-general-use`**（两者源模型 Apache-2.0，约 176–179MB；CPU 2 vCPU 约 1.8–5.2 秒/张，峰值内存 1.5–1.9GB；BiRefNet lite 在 CPU 上要 ~12GB 内存，不推荐）。 | `app/mask_tools.py`（画布羽化/反相/扩张/腐蚀纯 Pillow+NumPy；Rembg / SAM3 只做探测 + 可选命令钩子，未装权重诚实降级） |
| 视频重制（放大/补帧） | **SeedVR2 已在 ComfyUI 原生**（PR #14424，2026-07-10 合并，v0.28.0 起）：预/后处理、条件、Split/Merge Latent 五个原生节点，`auto` 分块按空闲显存自适应；3B 量化档 `seedvr2_3b_nvfp4.safetensors` 2.0GB / `int8_convrot` 3.5GB（模板默认）/ `fp8` 3.4GB / `fp16` 6.8GB；7B 4.8–16.5GB；VAE 0.5GB；**Apache-2.0**。8GB 属官方未给出的边界：第三方仅在旧 `numz` 节点上给「GGUF Q4_K_M + blocks_to_swap + VAE tiling」经验档，且 2026-08 有 32GB RTX 5090 用原生模板 25 秒视频 OOM 的单例报告（ComfyUI #15422）。**补帧：ComfyUI 核心节点 `FrameInterpolationModelLoader` + `FrameInterpolate`**（PR #13258，v0.20.1 起；`multiplier` 2–16；RIFE `rife_v4.26.safetensors` 22.7MB **MIT**，FILM `film_net_fp16.safetensors` 68.9MB **Apache-2.0**，放 `models/frame_interpolation/`；OOM 会自动把批内插帧减半重试）。 | `app/video_post.py`（ffmpeg `minterpolate` 真跑 + RIFE 经 ComfyUI/外部命令的可选接口，未验证标注） |
| FLUX.2 klein 4B GGUF | **ComfyUI-GGUF**（city96，Apache-2.0）：`UnetLoaderGGUF`（仅输入 `unet_name`，读 `diffusion_models` / `unet` 目录；高级版 `UnetLoaderGGUFAdvanced` 多 `dequant_dtype/patch_dtype/patch_on_device`）；`CLIPLoaderGGUF`（输入 `clip_name` + `type`，**可同时读 `.gguf` 和 `.safetensors`**，但不能与 scaled FP8 混用）；`DualCLIPLoaderGGUF` 等。安装：`git clone` 到 `ComfyUI/custom_nodes/ComfyUI-GGUF` + `pip install -r requirements.txt`（依赖 `gguf`）+ 重启。FLUX.2 `CLIPLoader.type="flux2"`，`KSampler` euler/simple、CFG 1.0、4 步。 | `workflows.build_flux2_gguf_txt2img` + `jobs.py` 先查 `/object_info` 再提交（缺节点给中文安装指引） |
| Z-Image Turbo NVFP4 | 官方文档 docs.comfy.org（2026-12-24 页面）：6B S3-DiT，**8 步、CFG 1、`res_multistep` + `simple`**，负向用 `ConditioningZeroOut`；`CLIPLoader type="lumina2"`（不是 `flux2`）、文本编码器 `qwen_3_4b*.safetensors`（可换 `qwen_3_4b_fp8_mixed` 5.6GB）、VAE `ae.safetensors`、潜空间 `EmptySD3LatentImage`、必须串 **`ModelSamplingAuraFlow shift=3.0`**；`z_image_turbo_nvfp4.safetensors` 4.51GB（Comfy-Org/Z-Image-Turbo，**Apache-2.0**），NVFP4 为 RTX 50 系 Blackwell 4-bit 格式；官方仅称 bf16 版「16GB 消费卡可跑」，**8GB + NVFP4 未验证**。 | `workflows.build_zimage_turbo_txt2img` + 任务记录里写明硬件要求与许可 |
| Windows 打包 | **PyInstaller onedir** 优于 onefile（onefile 每次启动解压到 `%TEMP%`，杀软误报多、慢）；必须 `collect_all('webview')`、`pythonnet`、`clr_loader`（否则 `Failed to resolve Python.Runtime.Loader.Initialize`）、`collect_submodules('uvicorn')` + `uvicorn.loops.* / protocols.* / lifespan.*` 隐藏导入；`uvicorn.run(app)` 程序化启动（不要 `uvicorn module:app` 字符串）。**Nuitka** 对 pywebview 6.x 有插件漏模块历史（Issue #4161，2026-11 报，4.4 修复）且 uvicorn 多 worker 不兼容（只能单进程）。**Windows embedded Python** 的 `pythonXY._pth` 默认注释掉 `import site`，必须手动取消注释并加 `Lib\site-packages`；无 venv/ensurepip，官方明说 pip 不受支持（当作 vendoring）。 | `.github/workflows/release.yml` 可选的 Windows PyInstaller job + `packaging/lowvram_studio.spec`（标注未验证） |
| CI / 发行 | GitHub Release 规范：`SHA256SUMS` 覆盖所有产物且**先生成校验文件再做证明**（`actions/attest-build-provenance` 需要 `id-token: write`、`attestations: write`、`contents: write`）；矩阵 `fail-fast: false` + `release` job `needs: [build]` 防「半套发布」；校验和只能证明完整性不证明来源（要配 provenance / 签名）；用 `gh attestation verify` + `sha256sum -c` 验证。 | `.github/workflows/ci.yml`、`.github/workflows/release.yml`、`scripts/package_release.py`（排序 + 固定 `ZipInfo` 时间戳，两次打包哈希一致，产出包内/包外 `SHA256SUMS.txt`） |

---

## 1. 8GB 串行互斥有声成片生态

### 1.1 Qwen3-TTS（已核实）
- 官方仓库：<https://github.com/QwenLM/Qwen3-TTS>（Apache-2.0；仓库创建 2026-01-21；News「2026.1.22 发布 Qwen3-TTS 0.6B/1.7B 系列，基于 Qwen3-TTS-Tokenizer-12Hz」）。
- 官方博客：<https://qwen.ai/blog?id=qwen3tts-0115>（搜索结果显示标题「Qwen3-TTS Family is Now Open Sourced: Voice Design, Clone, and Generation!」）。
- 已核实模型表（README 原文）：

  | 模型 | 能力 | 语言 | 流式 | 指令控制 |
  | --- | --- | --- | --- | --- |
  | `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 按文字描述设计音色 | 中/英/日/韩/德/法/俄/葡/西/意 | ✅ | ✅ |
  | `Qwen3-TTS-12Hz-1.7B-CustomVoice` | 9 个预置音色 + 指令风格控制（性别/年龄/语言/方言） | 同上 | ✅ | ✅ |
  | `Qwen3-TTS-12Hz-1.7B-Base` | 3 秒参考音频快速克隆，可微调 | 同上 | ✅ | — |
  | `Qwen3-TTS-12Hz-0.6B-CustomVoice` | 9 个预置音色 | 同上 | ✅ | — |
  | `Qwen3-TTS-12Hz-0.6B-Base` | 3 秒克隆，可微调 | 同上 | ✅ | — |
  | `Qwen3-TTS-Tokenizer-12Hz` | 语音编解码器（独立权重） | — | — | — |

- 官方安装与调用（已核实 README）：
  - `pip install -U qwen-tts`（建议独立 Python 3.12 环境）；国内可用 ModelScope 下载权重（`modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local_dir ...`）。
  - 克隆：`Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map="cuda:0", dtype=torch.bfloat16)` → `model.generate_voice_clone(text=..., language="Chinese", ref_audio=..., ref_text=...)`；可复用 `create_voice_clone_prompt(...)`；`x_vector_only_mode=True` 时不需要 `ref_text`（质量略降）。
  - 官方推荐 FlashAttention 2 以降低显存；仅 CUDA。
  - 官方也有 DashScope 云端 API（实时/克隆/设计，见 README 表格）：<https://help.aliyun.com/zh/model-studio/qwen-tts-realtime> 等 —— 但本工作台定位本地离线，不调用云 API。
- 第三方 CLI（已核实）：<https://github.com/takashi728/qwen3-tts-cli>（Apache-2.0）——子命令 `speakers / languages / speak / design / clone / encode / decode`，例：`qwen3-tts speak -m custom-0.6b -T "今天天气真好" -s Vivian -i "用开心的语气说"`；`clone -T "..." -l Chinese -r ref.wav -rt "transcript"`。其 README 给出 **SDPA bf16 实测峰值显存**：CustomVoice 0.6B ≈ 2.8 GiB（4GB 卡）、CustomVoice 1.7B ≈ 3.8 GiB（6GB）、VoiceDesign 1.7B ≈ 3.8 GiB、Base 0.6B ≈ 5.6 GiB（8GB）、Base 1.7B ≈ 7.5 GiB（10GB）；FlashAttention2 再省 15–20%；tokenizer 单独 <1 GiB。预设音色含 `Vivian`（中文，明亮微叛逆年轻女声）、`Serena`（中文，温柔年轻女声）等。
- 交叉印证：<https://docs.librewebui.org/qwen3-tts>（0.6B 最低 4GB、1.7B 推荐 8GB+，Apache 2.0）；<https://docs.dragonhound.dev/packages/echo/qwen/>（RTX 4060 8188 MiB 上 0.6B 双模型可放，1.7B 双模型 OOM）；<https://docs.clore.ai/guides/audio-and-voice/qwen3-tts>（2026-08-24，0.6B 4GB / 1.7B 8GB）。
- **结论（8GB 档）**：默认 `0.6B-CustomVoice`（预设音色、最稳）；要声音克隆选 `0.6B-Base`（≈5.6 GiB，需先把 ComfyUI `/free` 并停掉 WanGP）；`1.7B` 系列「未验证，等本机实测」。全部走 `gpu_mutex` 串行：`image → audio` 调 `free_comfy()` 并等空闲显存；`video → audio` 停 WanGP 子进程并等显存；跑完立即 `release("audio")`。

### 1.2 超轻 CPU TTS 备选（已核实）
| 方案 | 体量 / 资源 | 语言 & 中文 | 克隆 | 许可 | 结论 |
| --- | --- | --- | --- | --- | --- |
| **Kokoro-82M**（hexgrad）+ `kokoro-onnx`（thewh1teagle） | 82M 参数；`kokoro-v1.0.onnx` ~300MB（int8 ~110MB）；纯 CPU，内存数百 MB；RTF≈0.12（8 vCPU 云主机 fp32） | 9 语；中文走 `z` 音色 + `misaki[zh]`；v1.1-zh 有 100 个中文音色（`zf_*` 55 女 / `zm_*` 45 男）；常见 `zf_xiaobei / zf_xiaoxiao / zf_xiaoni / zf_xiaoyi / zm_yunjian / zm_yunxi / zm_yunxia / zm_yunyang` | ❌ | 模型 **Apache-2.0**；`kokoro-onnx` 代码 **MIT**；依赖 `espeak-ng`/`phonemizer` 为 GPL-3.0（外部进程用） | ✅ 推荐为「CPU 零显存」默认备选：<https://github.com/thewh1teagle/kokoro-onnx>、<https://huggingface.co/onnx-community/Kokoro-82M-v1.1-zh-ONNX>、<https://github.com/wuxinxi/Kokoro-82M-TTS> |
| **Piper**（OHF-Voice/piper1-gpl） | VITS ONNX，树莓派 4 可实时；RTF≈0.017（同机约为 Kokoro fp32 的 1/7） | 35+ 语言，有 `zh_CN` 语音 | ❌ | **引擎 GPL-3.0-or-later**（旧 `rhasspy/piper` 2025-10-06 归档时是 MIT）；每个语音有各自 MODEL_CARD（有 CC0 / CC-BY / CC-BY-NC-SA / 研究许可） | ⚠ 可选项：作为独立外部命令调用，不链接进本工作台代码；商用前逐语音看 MODEL_CARD |
| **Edge TTS**（`edge-tts`） | 在线接口（微软 Edge 朗读服务），需联网 | 很多中文音色（`zh-CN-XiaoxiaoNeural` 等） | ❌ | 非官方客户端，微软侧无公开授权/无 SLA | ❌ 不集成为本地后端；只允许用户自己在「外部命令」里接 |
| 外部命令（自定义） | 用户自备 CLI：`{text_file}` `{out_wav}` `{lang}` `{voice}` 占位符 | 取决于命令 | — | 取决于用户 | ✅ 通用逃生口 |

来源：<https://openvoiceindex.com/compare/kokoro-vs-piper/>、<https://www.promptquorum.com/zh/power-local-llm/piper-vs-kokoro-tts>（2026-09-11 更新 12-12）、<https://huggingface.co/nrl-ai/edgevox-models>（Kokoro-82M 中文 25 音色 / Apache 2.0；Piper 各语音许可清单）。

### 1.3 ACE-Step 1.5（已核实）
- 官方仓库：<https://github.com/ACE-Music/ACE-Step-1.5>（或 <https://github.com/ace-step/ACE-Step-1.5>），**LICENSE = MIT**；模型卡 <https://huggingface.co/ACE-Music/Ace-Step1.5>（「Runs locally with less than 4GB of VRAM」，License MIT，50+ 语言歌词，含中文）。
- `docs/en/INSTALL.md`（已核实）：Python 3.11–3.12；CUDA 推荐（也支持 MPS/ROCm/XPU/CPU）；**显存 ≥4GB 仅 DiT；≥6GB 带 LLM+DiT**；磁盘 ~10GB。
  - 启动：
    - Gradio：`uv run acestep`（或 `python acestep/acestep_v15_pipeline.py`，默认 <http://localhost:7860>）
    - REST API：`uv run acestep-api`（或 `python acestep/api_server.py`，默认 <http://localhost:8001>）
  - 常用参数：`--config_path acestep-v15-turbo`（DiT 配置）、`--lm_model_path acestep-5Hz-lm-0.6B`、`--init_service true`、`--offload_to_cpu auto`（<20GB 自动开）、`--download-source auto|huggingface|modelscope`、`--enable-api`、`--api-key`、`--batch_size`、`--port`。
- `docs/en/GPU_COMPATIBILITY.md`（已核实）分档：**≤4GB Tier1（2B DiT INT8 + 全 CPU offload，无 LM）**；4–6GB Tier2（无 LM）；**6–8GB Tier3：2B turbo + 0.6B LM，`pt` 后端，INT8 + CPU+DiT offload**；8–12GB Tier4：0.6B LM + `vllm`；12–16GB Tier5：可选 1.7B LM；XL（4B DiT，**2026-04-02 发布**）要 ≥12GB（offload+量化）或 ≥20GB（不 offload）。内置 VRAM Guard（推理前估算显存自动降 batch）、自适应 VAE 解码（GPU tiled → CPU offload → 全 CPU）、超档时长/批大小会被 clamp 并告警。
- Python API（`docs/en/INFERENCE.md`，已核实）：
  ```python
  from acestep.handler import AceStepHandler
  from acestep.llm_inference import LLMHandler
  from acestep.inference import GenerationParams, GenerationConfig, generate_music
  params = GenerationParams(caption="upbeat electronic dance music with heavy bass", bpm=128, duration=30)
  result = generate_music(dit_handler, llm_handler, params, config, save_dir="/path/to/output")
  ```
- Diffusers 管道文档：<https://huggingface.co/docs/diffusers/api/pipelines/ace_step>（「under 4 GB of VRAM when offloaded」）。
- **结论（8GB 档）**：把 ACE-Step 当作「按需起停的外部服务」（默认 `http://127.0.0.1:8001`），每次生成 BGM 前 `gpu_mutex.acquire("audio")`（会先 `/free` ComfyUI、停 WanGP），跑完 `release`，再回到生图/生视频。本工作台**不自动安装 ACE-Step、不自动下载权重**；未配置/连不上就诚实提示并保留「本地 BGM 文件库」混音。

---

## 2. 智能抠图与视频重制（2026 年 ComfyUI 接口、许可、8GB 约束）

### 2.1 抠图
| 方案 | 2026 年接口 | 许可 | 8GB 口径 | 备注 |
| --- | --- | --- | --- | --- |
| **SAM 3 / SAM 3.1**（Meta） | ComfyUI 原生自 **v0.20.0**（PR #13408，kijai，2026-04-23 合并）：`CheckpointLoaderSimple`（`sam3.1_multiplex_fp16.safetensors`，1,745,546,848 B）→ `CLIPTextEncode`（如 `cat:3` / `cake:2, apron`）→ **`SAM3_Detect`**（`threshold=0.5`、`refine_iterations=2`（0–5）、`individual_masks=false`，可选 `bboxes/positive_coords/negative_coords`）；视频：`Run SAM3 Video Track` / `SAM3 Track Preview` / `SAM3 Track to Mask`（`max_objects`、`detect_interval`）。输入统一缩放到 1008×1008。文件放 `models/checkpoints/`，输出 `masks` + `bboxes`。 | **SAM License**（2025-11-19）：可商用、无收入/用户数上限；禁军事/武器/核/间谍、禁逆向工程；Meta 可随时改条款。**非 OSI 开源**。官方 `facebook/sam3`、`facebook/sam3.1` 仓库需审批（gated）。 | 权重 fp16 1.75GB（bf16/fp32 3.4–3.5GB）；官方未给最低显存；单图 + 及时把 mask 移回 CPU，消费卡可行；长视频多目标才吃显存。 | 来源：<https://docs.comfy.org/tutorials/utility/video-segment-sam3>（2026-12-19）、<https://github.com/Comfy-Org/ComfyUI/pull/13408>、<https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_sam3.py>、<https://www.bestfreewebresources.com/sam-3-local-comfyui-guide>（2026-11-22，许可条款细读） |
| **SAM 2 / 2.1**（Meta） | `facebookresearch/sam2`（Apache-2.0）：`sam2.1_hiera_tiny/small/base_plus/large.pt`（38.9M–224.4M）；ComfyUI 侧常用 `ComfyUI-segment-anything-2` 等自定义节点（非原生）。 | **Apache-2.0**（代码+权重）；demo 字体 SIL OFL。 | tiny/small 在 8GB 无压力；无文本提示，只能点/框。 | <https://github.com/facebookresearch/sam2> |
| **rembg** | 代码 MIT，v2.0.98（PyPI，2026-12-24），Python ≥3.12,<3.15；`pip install "rembg[cpu,cli]"`；`rembg i -m u2net in.png out.png`、`rembg p <dir> <out>`、`rembg s --no-ui --host 127.0.0.1 --port 7000`；Python `from rembg import remove, new_session`（**session 复用**，否则每次重载模型）。 | 代码 MIT；**权重不随代码授权**：`u2net`/`u2netp`/`u2net_human_seg`/`silueta` = U-2-Net **Apache-2.0**；`isnet-general-use` = DIS **Apache-2.0**；`u2net_cloth_seg` = MIT；**`bria-rmbg`（2.0.86 起成为默认模型）= BRIA RMBG-2.0，商用需付费协议**；云模型（atlascloud/withoutbg）默认关。 | CPU：u2net 176MB、~1.8s/1000px（2 vCPU）、峰值 RSS ~1.5GB；isnet-general-use 179MB、~5.2s、~1.9GB；BiRefNet-lite 224MB、CPU 35s、**峰值 12GB 内存**。 | ⚠ **必须显式指定 `-m u2net` 或 `-m isnet-general-use`**，绝不依赖默认模型。来源：<https://pypi.org/project/rembg/>、<https://github.com/danielgatis/rembg/issues/837>（2026-08-03 维护者澄清许可）、<https://www.rakibulinux.com/blogs/self-host-background-removal-api-rembg>（2026-11-03）、<https://ppaiagent.com/resources/rembg>（2026-12-01 体积/许可表） |

**工作台落点**：`app/mask_tools.py`
- 纯本地永远可用的「画布蒙版工具」：Pillow + NumPy 实现 羽化（高斯模糊）、反相、扩张（dilate）、腐蚀（erode）、组合两张蒙版、按蒙版抠出透明 PNG（RGBA）——无需任何权重，沙盒真实跑通单测。
- 可选适配器（只做**探测 + 外部命令钩子**，绝不自动下载）：
  - `rembg`：探测 `python -c "import rembg"` / 配置的 `rembg_cmd`；命令行强制带 `-m u2net|isnet-general-use`（写死在命令里），并注明「别用默认模型 bria-rmbg（商用需付费）」；
  - `sam3_comfy`：向 ComfyUI `/object_info/SAM3_Detect` 探测是否原生支持；未装节点/权重 → 诚实返回「未检测到 SAM 3 原生节点（ComfyUI ≥ v0.20）或权重，已降级为画布蒙版」；模型卡注明 SAM License（非 OSI 开源）。

### 2.2 视频重制
| 方案 | 2026 年接口 | 许可 | 8GB 口径 |
| --- | --- | --- | --- |
| **SeedVR2**（ByteDance Seed，一步扩散视频修复/放大） | ComfyUI 原生自 **v0.28.0**（PR #14424，2026-07-10）：`Pre-Process SeedVR2 Input`（补齐到 16px 与 4n+1 帧）、`Apply SeedVR2 Conditioning`、`Split SeedVR2 Latent`（`auto` 按空闲显存分块）、`Merge SeedVR2 Latents`（重叠交叉淡化）、`Post-Process SeedVR2 Output`（对齐+色彩校正）；模板视频至少 5 帧。旧 `numz/ComfyUI-SeedVR2_VideoUpscaler`（v2.5.24，2025-12-24）**已停止维护**，仅保旧工作流。模型（`Comfy-Org/SeedVR2`，放 `diffusion_models/` + `vae/`）：3B fp16 6.8GB / fp8 3.4GB / **int8_convrot 3.5GB（模板默认）** / **nvfp4 2.0GB**；7B 4.8–16.5GB；`seedvr2_ema_vae_fp16.safetensors` 0.5GB。 | **Apache-2.0**（模型卡、Comfy-Org 重打包、numz 节点 2.5.9 起回到 Apache-2.0） | 官方/模板无明确最低显存。第三方档位：≤8GB 用 GGUF Q4_K_M + blocks_to_swap + VAE tiling（那是旧 numz 节点的能力）；原生节点只有 tiled VAE + auto chunk。单例报告：32GB RTX 5090 原生模板 25s 视频跑到 75% OOM（ComfyUI #15422，2026-08，v0.38 前）；12GB RX 6700 XT 1328→2656 OOM（numz #483）。**8GB 原生能否跑：未验证，等本机实测。** |
| **RIFE / FILM 补帧** | ComfyUI 核心自 **v0.20.1**（PR #13258，kijai，2026-04-22 合并）：**`FrameInterpolationModelLoader`**（`model_name`，读 `models/frame_interpolation/`）→ **`FrameInterpolate`**（`interp_model`、`images`、`multiplier` 2–16 默认 2）；OOM 时自动把批内插帧数减半重试；仅接受 5 个 flow block 的 RIFE（≥4.25）。文件（`Comfy-Org/Frame-Interpolation`，tag `mit-and-apache-2.0`）：`rife_v4.26.safetensors` 22.7MB（**MIT**，hzwer/Practical-RIFE）、`film_net_fp16.safetensors` 68.9MB（**Apache-2.0**，Google Research）、以及 rife_v4.25 / heavy / lite。旧自定义节点 `ComfyUI-Frame-Interpolation`（Fannovel16，MIT）只用于更老的 ComfyUI 或它的额外方法（GMFSS/FLAVR/IFRNet…）。 | RIFE MIT / FILM Apache-2.0；重打包 tag `mit-and-apache-2.0`；GIMM-VFI 为 S-Lab 非商用（未集成）。 | 22MB 级模型，8GB 毫无压力；建议 multiplier=2；编码要把 fps 设为 `源fps×multiplier`，否则变慢动作。 |
| ffmpeg 内置 | `minterpolate`（运动补偿插帧，慢、会有果冻伪影）、`tblend`（混合，最简单）、`loudnorm`（EBU R128；推荐 `I=-16:TP=-1.5:LRA=11` 或先 `print_format=json` 两遍）、`drawtext`（水印）、`overlay`（图片水印）、`scale`/`pad`、`gif` 调色板。 | ffmpeg 自身 LGPL/GPL（取决于构建），独立命令行调用 | CPU 可用；沙盒 ffmpeg 9.0 已亲测 `minterpolate`、`loudnorm`、`drawtext`、`overlay`、`subtitles`、`xfade`、`amix` 均存在。 |

**工作台落点**：`app/video_post.py` 的「插帧」操作支持两种引擎：`ffmpeg minterpolate`（默认真跑）与 `rife`（检查 ComfyUI 是否在线且 `/object_info/FrameInterpolate` 存在；不可用就诚实标注「未检测到 RIFE 原生节点（ComfyUI ≥ v0.20.1）→ 已降级为 minterpolate」，绝不假报）。SeedVR2 不自动调用，在界面/文档给出节点名、文件清单与 8GB 未验证提示。

---

## 3. FLUX.2 klein 4B GGUF 与 Z-Image Turbo NVFP4 对齐官方规范

### 3.1 ComfyUI-GGUF（已核实源码）
- 仓库：<https://github.com/city96/ComfyUI-GGUF>（Apache-2.0）。
- 节点（`nodes.py` 的 `NODE_CLASS_MAPPINGS`）：`UnetLoaderGGUF`、`CLIPLoaderGGUF`、`DualCLIPLoaderGGUF`、`TripleCLIPLoaderGGUF`、`QuadrupleCLIPLoaderGGUF`、`UnetLoaderGGUFAdvanced`。
  - `UnetLoaderGGUF` 输入：`unet_name`（下拉，`folder_paths.get_filename_list("unet_gguf")`，目录映射 `["diffusion_models", "unet"]`），输出 `MODEL`；可选参数 `dequant_dtype` / `patch_dtype` / `patch_on_device`（仅 `UnetLoaderGGUFAdvanced` 暴露）。
  - `CLIPLoaderGGUF` 输入：`clip_name`（`clip` + `clip_gguf` 两个目录的 `.gguf`/`.safetensors`/`.ckpt` 都列）+ `type`（直接复用核心 `CLIPLoader.INPUT_TYPES()` 的 type 枚举，因此含 `flux2`），输出 `CLIP`；注意：**不能把 scaled FP8 与 GGUF 混着加载**（源码抛 `Mixing scaled FP8 with GGUF is not supported! Use regular CLIP loader`）。
  - 安装：`git clone https://github.com/city96/ComfyUI-GGUF` 到 `custom_nodes`，`pip install -r requirements.txt`（依赖 `gguf`）；便携版：`.\\python_embeded\\python.exe -s -m pip install -r .\\ComfyUI\\custom_nodes\\ComfyUI-GGUF\\requirements.txt`，重启 ComfyUI。
- FLUX.2 klein 4B GGUF 工作流（与 v2.0.0 的 FLUX.2 klein 节点结构一致，仅替换加载器）：
  `UnetLoaderGGUF(unet_name="flux-2-klein-4b-Q4_K_M.gguf")` →（可选 `LoraLoaderModelOnly` 链）→ `KSampler`；
  `CLIPLoaderGGUF(clip_name="qwen_3_4b.safetensors", type="flux2")`（或 `CLIPLoader(clip_name, type="flux2", device="default")` 回退）；
  `CLIPTextEncode` → `ConditioningZeroOut` 为负向；`EmptyFlux2LatentImage`；`KSampler(euler, simple, cfg=1.0, steps=4)`；`VAEDecode`（`flux2-vae.safetensors`）；`SaveImage`。
  文件位置：`.gguf` 放 `models/unet/`（或 `models/diffusion_models/`），文本编码器 `models/text_encoders/`（或 `clip/`），VAE `models/vae/`。
- 来源：<https://github.com/city96/ComfyUI-GGUF/blob/main/nodes.py>、<https://deepwiki.com/city96/ComfyUI-GGUF/3.1-custom-nodes>、<https://civitai.com/models/2677844/...>（2026-06-05，GGUF workflow 节点组合）、<https://arkaiacorp.com/blog/comfyui-flux-guia-2026>（2026-08-23，GGUF 放错 `checkpoints` 是最常见错误）。
- 已知坑（已核实为 issue）：`city96/ComfyUI-GGUF` Issue #367「Feature request: FLUX.2 support (transformer + encoder)」——旧版插件对 FLUX.2 文本编码器支持滞后；因此工作台默认对 `.safetensors` 文本编码器走核心 `CLIPLoader`，只有 `.gguf` 才用 `CLIPLoaderGGUF`，并在提交前用 `/object_info/UnetLoaderGGUF` 检测节点是否安装。

### 3.2 Z-Image Turbo NVFP4（已核实）
- 官方文档：<https://docs.comfy.org/tutorials/image/z-image/z-image-turbo>（页面日期 2026-12-24）；模型重打包 <https://huggingface.co/Comfy-Org/Z-Image-Turbo/raw/main/README.md>（`license: apache-2.0`）；原模型 <https://huggingface.co/Tongyi-MAI/Z-Image-Turbo>、<https://github.com/Tongyi-MAI/Z-Image>（Apache-2.0）。
- 目录：`models/diffusion_models/z_image_turbo_nvfp4.safetensors`（4,509,509,600 B ≈ 4.51GB；另有 `bf16` 12.3GB、`int8_convrot` 6.2GB）；`models/text_encoders/qwen_3_4b.safetensors`（8.04GB；可换 `qwen_3_4b_fp8_mixed.safetensors` 5.63GB / `qwen_3_4b_fp4_mixed.safetensors` 3.48GB）；`models/vae/ae.safetensors`（335MB，Flux 1 VAE）；可选 LoRA `z_image_turbo_distill_patch_lora_bf16.safetensors`。
- 节点与参数（官方模板 + 源码/文档交叉核实）：
  - `UNETLoader(unet_name="z_image_turbo_nvfp4.safetensors", weight_dtype="default")`
  - **`ModelSamplingAuraFlow(model, shift=3.0)`** —— 漏了它采样不收敛
  - `CLIPLoader(clip_name="qwen_3_4b.safetensors", type="lumina2", device="default")` —— **type 必须是 `lumina2`**（没有 `z_image` 类型）
  - `VAELoader(vae_name="ae.safetensors")`
  - `CLIPTextEncode(text, clip)` → `ConditioningZeroOut(conditioning)` 作负向
  - **`EmptySD3LatentImage(width, height, batch_size=1)`**（不是 `EmptyFlux2LatentImage`）
  - `KSampler(model, positive, negative, latent_image, seed, steps=8, cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=1.0)`
  - `VAEDecode` → `SaveImage`
- 硬件：**NVFP4 是 NVIDIA Blackwell（RTX 50 系，sm_120）专属 4-bit 格式**；官方对 bf16 版说「16GB 消费级显卡可跑」，对 8GB + NVFP4 **没有官方确认 → 未验证，等本机实测**。许可证 Apache-2.0（可商用）。
- 来源：<https://igorls.github.io/comfyui-node/docs/agent-workflow-guide.html>（完整 JSON 模板）、<https://ai-muninn.com/en/blog/dgx-spark-zimage-turbo-nvfp4-bench>（2026-05-04，六套配置与陷阱）、<https://www.3dart.it/en/first-comfyui-workflow-z-image-turbo/>（2026-11-19）、<https://gaodong.ai/en/comfyui/2-models/01-z-image-turbo>（2026-12-03）、<https://huggingface.co/datasets/E-Labs-AI/z-image-comfyui-files>（文件大小表）。

---

## 4. Windows 免环境打包与 GitHub Actions 发行规范

### 4.1 PyInstaller（FastAPI + pywebview，已核实）
- **onedir 优先**：onefile 每次启动解压到 `%TEMP%`，慢且易被 AV 误报（<https://github.com/matthewhand/open-swarm/blob/main/docs/adr/003-desktop-packaging.md>，2026-09-04）。
- 必须收集的隐藏导入/数据（多个 2026 年 spec 文件一致）：
  - `uvicorn`：`collect_submodules('uvicorn')`、`collect_data_files('uvicorn')`，隐藏导入 `uvicorn.logging`、`uvicorn.loops(.auto)`、`uvicorn.protocols.http(.auto)`、`uvicorn.protocols.websockets(.auto)`、`uvicorn.lifespan(.on/.off)`；
  - `fastapi/starlette/pydantic/anyio`（`anyio._backends._asyncio`）、`websockets`、`httptools`；
  - `webview`：`collect_all('webview')`；Windows 后端还需要 `pythonnet` + `clr_loader`（`collect_all` 两者，隐藏导入 `clr`、`clr_loader.netfx`、`clr_loader.ffi`），否则报 `Failed to resolve Python.Runtime.Loader.Initialize` / `Could not load file or assembly 'Python.Runtime'`（<https://github.com/0pen-Sourcer/Hearth/blob/main/Hearth.spec>）；
  - 本工作台自己的 `app/static/*` 作为 datas 加入；`app.desktop` 作为入口，`uvicorn.run(app)` 程序化启动，单 worker、只听 127.0.0.1（不要 `localhost`，避免 IPv6 解析坑）。
  - `requirements.txt` 的 `pywebview>=5.0; sys_platform == "win32"` → 构建 job 用 `windows-latest` runner。
- 安全提示：PyInstaller onefile 包常被杀软当「未知自解压程序」；发行时提供 PyInstaller onedir zip + 可选的解压版 Python（见 4.2）；在 README 写明 SHA256 校验方法。

### 4.2 Windows embeddable Python（已核实）
- 官方文档：`pythonXY._pth` 默认 `#import site` 被注释，必须取消注释并加 `Lib\site-packages`，再 `python.exe get-pip.py`；**不含 venv / ensurepip**；官方明说「不支持用 pip 管理 embedded 发行版依赖，第三方包应视为应用一部分（vendoring）」（<https://github.com/pypa/pip/issues/12495>，pfmoore 2024-01-28 回复；<https://vast-cow.github.io/en/posts/20260212-using-pip-with-windows-python-embeddable/>，2026-02-12）。
- 结论：本工作台继续沿用现有 `installer/install_core.py`（系统 Python + 独立 venv 放 E 盘），**不切到 embedded Python**；PyInstaller onedir 作为「免装 Python 的便携包」可选项。

### 4.3 Nuitka（已核实）
- 2026-11-07 pywebview 作者报 Nuitka 插件漏打包 `webview.platforms.webview2core` / `winui3` / `WebView2Loader.dll` 位置错误（Issue #4161），2026-11-26 在 Nuitka 4.4 修复；2026-07 PR #3979 修 `win32` 平台模块。
- Nuitka 编译 FastAPI 必须程序化 `uvicorn.run(app)`，**不能用多 worker**（编译后子进程重新导入模块会崩）（<https://blog.thoughtparameters.com/post/nuitka_packaging_for_web_frameworks/>）。
- 结论：**v3.0.0 不采用 Nuitka**（需要 C 编译器、构建慢、pywebview 插件刚修复不稳定）；CI 里只保留 PyInstaller onedir 可选项。

### 4.4 GitHub Actions 发行规范（已核实）
- 校验和：`SHA256SUMS`（`sha256sum <files> > SHA256SUMS`）覆盖所有产物；**先打包再生成校验和，确认后不再改**；校验和与产物同源只能证明完整性、不能证明发布者身份（<https://weg.gavv.in/adr/0018-attest-release-checksums/>）。
- 来源证明 / 签名：`actions/attest-build-provenance`（需权限 `id-token: write`、`attestations: write`、`contents: write`）→ `gh attestation verify <file> --repo <owner>/<repo>`；或 keyless cosign 签 `SHA256SUMS`（`cosign verify-blob ... --certificate-identity-regexp ...`）。失败时不能在发布后再改 `SHA256SUMS`（否则证明失效）（多个 2026 仓库 runbook：<https://github.com/zeroclaw-labs/zeroclaw/blob/master/docs/maintainers/release-attestation-runbook.md>、<https://github.com/IronSecCo/ironclaw/blob/main/docs/release-runbook.md>、<https://github.com/netresearch/skill-repo-skill/blob/main/.github/workflows/release.yml>）。
- 矩阵构建用 `fail-fast: false`，但 `release` job `needs: [build]`，**任一平台失败则不发布**，不留半套资产。
- 本仓库落地（不依赖第三方托管，fork 也能直接用）：
  - `.github/workflows/ci.yml`：push / PR → Ubuntu Python 3.12 跑全套 `pytest`、`node --check app/static/app.js`、`.bat/.ps1` 编码换行与零删除检查、干净发行包构建 + 解压复跑测试 + 校验 `SHA256SUMS.txt`。
  - `.github/workflows/release.yml`：推送 `v*` tag（或 `workflow_dispatch`）→ 跑测试 → `python scripts/package_release.py` 产出 `lowvram-ai-studio-<ver>.zip` 与 `SHA256SUMS.txt` → `gh release create`（`GITHUB_TOKEN`，权限 `contents: write`）→ 可选 attestation（`id-token: write`/`attestations: write`）；`windows-package` job 仅在 `workflow_dispatch` 勾选 `build_windows` 时跑 PyInstaller onedir（`packaging/lowvram_studio.spec`，**未在 Windows runner 验证，等实际跑一次**）。
  - 打包脚本确定性：按路径排序写入、固定时间戳（`ZipInfo(date_time=(2026,1,1,0,0,0))`）、UTF-8 文件名、排除 `.git/__pycache__/.pytest_cache/config.local.json/*.zip/*.pyc`，包内 `SHA256SUMS.txt` 列出每个文件的 SHA-256。

---

## 5. 本轮没做成 / 必须留到本机实测的边界
1. Qwen3-TTS / Kokoro-ONNX / ACE-Step 1.5 / rembg 的**真实权重推理**未跑（沙盒无权重、无 GPU）；只验证了注册表、显存互斥接口、外部命令子进程、ffprobe 实测时长、SRT 对齐、ffmpeg 合成 + loudnorm（真跑）、未安装时的诚实降级与中文安装指引。
2. SAM 3 原生节点、RIFE 核心节点、SeedVR2 原生节点：只做 `/object_info` 探测与提示，**未在 ComfyUI 里真实提交**。
3. FLUX.2 klein 4B GGUF 与 Z-Image Turbo NVFP4 工作流 JSON 已按官方节点名/参数名构造并通过结构校验，**未在真实 ComfyUI（含 ComfyUI-GGUF）上执行**；Z-Image NVFP4 在 8GB 上是否可跑未知。
4. GitHub Actions 的 YAML 在本沙盒只做语法/结构静态检查（未真正在 GitHub 上跑过）；Windows PyInstaller 构建脚本未在 Windows runner 验证。
5. Qwen3-TTS 1.7B 系列在 8GB 卡上的实际显存（社区 3.8–7.5 GiB 是第三方测量，非官方）；ACE-Step 在 6–8GB 档的真实速度未验证。
