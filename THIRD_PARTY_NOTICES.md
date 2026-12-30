# 第三方组件与许可证说明（THIRD_PARTY_NOTICES）

本仓库只包含「低显存 AI 工作台」原创代码（MIT）。**不打包、不再分发** ComfyUI、WanGP 或任何模型权重；下列组件由你在本机独立安装/下载，各自遵循其许可证。

> 许可证核对时间：2026-12-30（v4.0.0）。以官方最新文本为准。

> v4.0.0 开发/测试依赖补充：**PyYAML**（MIT，仅测试里真实解析 `.github/workflows/*.yml`，不参与运行、不打包）。

## 1. 被调用的程序（不打包）

| 组件 | 来源 | 许可证 | 关键条款 / 我们需要做的事 |
| --- | --- | --- | --- |
| ComfyUI | https://github.com/comfyanonymous/ComfyUI | GPL-3.0 | 仅通过官方 HTTP/WebSocket API 调用，不复制其代码，不打包分发 |
| WanGP (Wan2GP) | https://github.com/deepbeepmeep/WanGP | **WanGP Community License 2.0**（LICENSE.txt） | 免费使用/修改/免费集成允许；**必须在界面与文档明确声明使用了 WanGP**（已在 `README.md`、`/api/about`、工作台界面声明）；**不能出售 WanGP 本身、不能做付费 SaaS/API/白标/嵌入式商业产品**；直接出售用 WanGP 生成的成品时需致谢 WanGP |

WanGP 接入依据（已实际查阅）：
- `docs/CLI.md`：headless 模式 `python wgp.py --process <queue.zip|settings.json> --output-dir <dir>`，**不接受裸 prompt 参数**；`--dry-run`、`--verbose 0-2`、退出码 0/1/130。低显存参数 `--profile 4/4.5/5`、`--quantize-transformer`、`--preload`、`--attention sdpa|flash|sage|sage2`、`--fp16`、`--perc-reserved-mem-max`、`--max-vram`、`--max-ram`。
- `docs/API.md`：`shared.api.init(root=..., config_path=..., output_dir=..., callbacks=..., cli_args=[...])` → `WanGPSession.submit_task(settings)` / `job.events.iter()` / `job.result()`；同样受 WanGP 条款约束并需要声明使用 WanGP。
- `docs/SETTINGS.md`：`model_type`、`prompt`、`resolution`、`num_inference_steps`、`video_length`、`force_fps`、`image_prompt_type`("S")、`image_start` 等字段。

## 2. 模型权重（不打包、不预下载）

| 模型 | 来源 | 许可证 | 8GB 适配 | 备注 |
| --- | --- | --- | --- | --- |
| FLUX.2 [klein] 4B（FP8 蒸馏） | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B ；文件说明 https://docs.comfy.org/tutorials/flux/flux-2-klein | **Apache-2.0** | 适合（FP8 约 4GB；官方标注 ~8.4GB VRAM，8GB 笔记本建议开低显存 / 文本编码器换 GGUF Q4） | 4B 蒸馏：4 步、CFG 1；文本编码器必须是 `qwen_3_4b`（不是 9B 的 qwen_3_8b） |
| FLUX.2 [klein] 9B | https://huggingface.co/black-forest-labs/FLUX.2-klein-9B | **FLUX Non-Commercial License**（非商用） | 8GB 偏紧 | 不推荐 8GB |
| FLUX 3 Image Klein（5.6B） | BFL 官方 | 非商用/需授权（以模型卡为准） | 不适合（官方参考实现未优化需 25–31GB 显存） | 不推荐 8GB |
| Qwen3-4B 文本编码器（`qwen_3_4b.safetensors`） | Comfy-Org `vae-text-encorder-for-flux-klein-4b` | Apache-2.0（Qwen3 系列） | 需要（FP8 约 5.6GB；可换 GGUF Q4） | 仓库名以 Comfy-Org 官方页为准 |
| FLUX.2 VAE（`flux2-vae.safetensors`） | 同上 | Apache-2.0 | 需要（约 0.3GB） | |
| SDXL Base 1.0 | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML OpenRAIL++-M | 适合（~1MP：1024×1024、832×1216 等；batch=1；不开 Refiner） | dpmpp_2m + karras，20–30 步，CFG 5–8 |
| Animagine XL 4.0（可选） | https://huggingface.co/cagliostrolab/animagine-xl-4.0 | Fair AI Public License 1.0-SD（以模型卡为准） | 适合 | SDXL 二次元底模 |
| MiniMax H3 FL2VA Pruned 20B（WanGP 管理） | https://huggingface.co/DeepBeepMeep/MiniMax-H3 | **MiniMax H3 Community License Agreement** | 5 秒（124 帧）约 5–6GB；15 秒 832×480 约 8–9GB（8GB 卡偏紧） | ⚠️ LICENSE 的 Excluded Territories（欧盟/英国/韩国/美国）与 `docs/QA-about-License.md` 的地域条款存在不一致，商用前自行核对 |

## 3. 放大模型

| 模型 | 来源 | 许可证 | 说明 |
| --- | --- | --- | --- |
| RealESRGAN_x4plus.pth（默认） | https://github.com/xinntao/Real-ESRGAN | **BSD-3-Clause** | 可商用；约 63.9MB；.pth 属 pickle，下载需二次确认；HF 上 `lllyasviel/Annotators` 有字节一致的副本（以 SHA256 为准） |
| 4x-UltraSharp | https://huggingface.co/Kim2091/UltraSharp | **CC BY-NC-SA 4.0（非商用）** | 约 63.9MB(.pth) / 66.9MB(.safetensors)；**不设为默认**，界面标红提示非商用 |

## 4. 下载源说明

- Hugging Face：默认走国内镜像 `https://hf-mirror.com`，可在设置里切回官方 `https://huggingface.co`。**使用镜像域名时绝不发送用户 HF Token**（代码 `auth_headers()` 只对 `huggingface.co` 域名附带 `Authorization`）。
- pip：默认清华源 `https://pypi.tuna.tsinghua.edu.cn/simple`，可改成阿里源或官方源。
- Civitai：**没有可靠的官方国内镜像**（社区曾出现 `civitai.com` / `civitai.green` 之分，可用替代站如 LiblibAI、ModelScope、TusiArt，但均非官方镜像）。工作台只支持自填代理 + 自填 API Key（只存本机 `config.local.json`，已被 `.gitignore` 排除），不使用不明第三方镜像。
- `huggingface_hub` 2.x 起官方命令行是 `hf`（旧 `huggingface-cli` 已弃用）。

## 5. 本工作台使用的 Python 库

fastapi（MIT）、uvicorn（BSD-3）、httpx（BSD-3）、psutil（BSD-3）、pillow（MIT-CMU）、qrcode（BSD）、websockets（BSD-3）、pywebview（BSD-3，可选）、**onnxruntime（MIT，可选：离线反推）**、transformers（Apache-2.0，可选：Florence-2 反推）、optimum（Apache-2.0，可选）、pytest（MIT，仅开发）。

## 6. v2.0.0 新增：离线反推模型（不打包、不预下载）

| 模型 | 来源 | 许可证 | 体积 / 说明 |
| --- | --- | --- | --- |
| WD14 Tagger v3 · ViT（`model.onnx` + `selected_tags.csv`） | https://huggingface.co/SmilingWolf/wd-vit-tagger-v3 | **Apache-2.0**（训练数据为 Danbooru 标签，见模型卡） | `model.onnx` 379MB（SHA256 `35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6`）；标签 10,861 个；必须由用户自己下载，工作台只列清单 |
| Florence-2-base-ft ONNX（INT8） | https://huggingface.co/onnx-community/Florence-2-base-ft | **MIT** | 四图合计约 270MB（vision/encoder/decoder_merged/embed_tokens）；需 onnxruntime + transformers + optimum；未验证，等本机实测 |
| Moondream2（仅文档提及，未集成） | https://huggingface.co/vikhyatk/moondream2 | Apache-2.0 | 2B，int8 运行约 2.6GB；本工作台未集成 |
| Moondream 3 Preview（仅文档提及，不推荐） | https://huggingface.co/moondream/moondream3-preview | **Business Source License 1.1**（非开源商用；托管需授权） | 9B MoE；本工作台不集成、不推荐 8GB 使用 |

> 本地音视频配音/音乐模型（Qwen3-TTS，Apache-2.0；ACE-Step 1.5，MIT）**未集成、未打包**；仅在成片页给出互斥提示与说明。

## 7. 其他被调用工具（不打包）

| 工具 | 许可证 | 说明 |
| --- | --- | --- |
| ffmpeg（系统可选） | LGPL/GPL（取决于构建） | 成片合成以独立命令行调用，本仓库不打包也不分发 ffmpeg 二进制；系统没有时自动降级为输出可复制命令 + `.m3u` 播放列表 + `.srt` 字幕 |
| AgentDeck（本机桥接对象） | Apache-2.0 | 本仓库未修改或分发 AgentDeck；桥接只是本机 HTTP 接口 |

## 8. v3.0.0 新增：配音 / 配乐（不打包、不预下载）

| 模型 / 工具 | 来源 | 许可证 | 体积 / 显存口径 | 说明 |
| --- | --- | --- | --- | --- |
| **Qwen3-TTS**（0.6B / 1.7B，CustomVoice / VoiceDesign / Base） | https://github.com/QwenLM/Qwen3-TTS ；https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice | **Apache-2.0** | 社区实测 bf16+SDPA：CustomVoice 0.6B ≈ 2.8GB、1.7B ≈ 3.8GB；Base 克隆 0.6B ≈ 5.6GB、1.7B ≈ 7.5GB（开 FlashAttention2 再省 15–20%） | 需另建 Python 3.12 环境 `pip install -U qwen-tts`；工作台只在**你配置了该环境的 python.exe** 后才调用，且与 ComfyUI/WanGP 串行；不打包权重、不自动下载 |
| **Kokoro-82M**（含 v1.1-zh） | https://huggingface.co/hexgrad/Kokoro-82M ；https://huggingface.co/onnx-community/Kokoro-82M-v1.1-zh-ONNX | **Apache-2.0**（模型） | fp32 ~300MB / int8 ~110MB，纯 CPU | 中文需 `misaki[zh]`；`kokoro-onnx` 代码 MIT；依赖 `espeak-ng`/`phonemizer` 为 GPL-3.0（作为外部进程使用） |
| `kokoro-onnx` | https://github.com/thewh1teagle/kokoro-onnx | **MIT**（代码） | 同上 | 可选后端 |
| **Piper**（仅文档提及，未集成） | https://github.com/OHF-Voice/piper1-gpl | **GPL-3.0-or-later**（引擎，旧 `rhasspy/piper` 归档时为 MIT）；各语音另有 MODEL_CARD | ONNX，树莓派 4 可实时 | 想用请自行在「外部命令 TTS」里接；商用前逐语音核对许可 |
| **Edge TTS**（仅说明，不集成） | `edge-tts` 第三方客户端 | 微软 Edge 朗读服务的**非官方**接口，无公开授权/SLA | 在线 | 不接入本地后端 |
| **ACE-Step 1.5**（含 XL 4B） | https://github.com/ACE-Music/ACE-Step-1.5 ；https://huggingface.co/ACE-Music/Ace-Step1.5 | **MIT**（代码与权重） | ≥4GB 仅 DiT；6–8GB 档 = 2B turbo + INT8 + CPU offload；XL(4B) ≥12GB（offload）；核心模型约 10GB 磁盘 | 需另建环境（Python 3.11–3.12，`uv sync`）；工作台通过 `scripts/music_acestep.py` 调官方 `generate_music` API，并走显存互斥 |

> 工作台**不打包、不预下载**以上任何权重；未安装时音频功能明确降级（纯视频 / 本地 BGM / `.srt`），绝不生成假音频。

## 9. v3.0.0 新增：抠图 / 蒙版（不打包、不预下载）

| 方案 | 来源 | 许可证 | 说明 |
| --- | --- | --- | --- |
| 画布蒙版（本工作台实现） | `app/mask_tools.py` | 本工作台 **MIT** | 羽化/反相/扩张/腐蚀/阈值/合并/抠透明 PNG，纯 Pillow+NumPy，永远可用 |
| **rembg** | https://pypi.org/project/rembg/ | 代码 **MIT**；权重各自独立 | ⚠ **2.0.86 起默认模型为 `bria-rmbg`（BRIA RMBG-2.0，商用需付费协议）**；本工具**强制显式 `u2net` / `isnet-general-use` / `u2netp` / `isnet-anime`**（`u2net`、`u2net_human_seg`、`silueta` 源自 U-2-Net **Apache-2.0**；`isnet-general-use` 源自 DIS **Apache-2.0**；`u2net_cloth_seg` MIT）。权重由你首次运行时自行下载 |
| **SAM 3 / 3.1** | https://github.com/facebookresearch/sam3 ；https://huggingface.co/Comfy-Org/sam3.1 ；文档 https://docs.comfy.org/tutorials/utility/video-segment-sam3 | **SAM License**（2025-11-19，**非 OSI 开源**）：允许商用、无收入/用户上限；禁军事/武器/核/间谍/逆向工程；Meta 可即时修改条款 | ComfyUI 原生 ≥ v0.20.0（`SAM3_Detect`）；`sam3.1_multiplex_fp16.safetensors` 1.75GB 放 `models/checkpoints/`；本工作台只做节点探测与使用说明，不下载权重 |
| **SAM 2 / 2.1**（备选说明） | https://github.com/facebookresearch/sam2 | **Apache-2.0**（代码与权重） | `sam2.1_hiera_tiny/small/base_plus/large`，无文本提示；本工作台未集成，仅文档提及 |

## 10. v3.0.0 新增：视频重制（不打包、不预下载）

| 方案 | 来源 | 许可证 | 说明 |
| --- | --- | --- | --- |
| **SeedVR2**（原生节点） | https://docs.comfy.org/tutorials/utility/seedvr2 ；https://huggingface.co/Comfy-Org/SeedVR2 | **Apache-2.0** | ComfyUI ≥ v0.28.0 原生（PR #14424）；3B nvfp4 2.0GB / int8 3.5GB / fp8 3.4GB / fp16 6.8GB，7B 4.8–16.5GB，VAE 0.5GB；8GB 可行性官方未给，**未验证**。本工作台只做节点探测与提示 |
| **RIFE / FILM**（核心补帧） | https://huggingface.co/Comfy-Org/Frame-Interpolation | tag **mit-and-apache-2.0**：RIFE（Practical-RIFE）**MIT**，FILM（Google Research）**Apache-2.0** | `rife_v4.26.safetensors` 22.7MB / `film_net_fp16.safetensors` 68.9MB，放 `models/frame_interpolation/`；节点 `FrameInterpolationModelLoader` + `FrameInterpolate`（ComfyUI ≥ v0.20.1）。工作台在队列里默认用 ffmpeg `minterpolate`，检测到节点只做提示 |
| ffmpeg `minterpolate` / `loudnorm` / `drawtext` / `overlay` / `gif` | https://ffmpeg.org/ffmpeg-filters.html | ffmpeg 自身 LGPL/GPL（取决于构建） | 以独立命令行调用，不打包 ffmpeg 二进制 |
| **ComfyUI-GGUF** | https://github.com/city96/ComfyUI-GGUF | **Apache-2.0** | 需 `pip install gguf`；节点 `UnetLoaderGGUF` / `CLIPLoaderGGUF`；本工作台只构造工作流并预检节点，不打包该插件 |
| **FLUX.2 klein 4B GGUF Q4_K_M** | https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF | **Apache-2.0** | 2.60GB，放 `models/unet/`；需 ComfyUI-GGUF |
| **Z-Image Turbo**（NVFP4 / int8 / bf16） | https://docs.comfy.org/tutorials/image/z-image/z-image-turbo ；https://huggingface.co/Comfy-Org/Z-Image-Turbo ；https://huggingface.co/Tongyi-MAI/Z-Image-Turbo | **Apache-2.0** | nvfp4 4.51GB（Blackwell RTX 50 系专属）/ int8 6.2GB / bf16 12.3GB；文本编码器 `qwen_3_4b*`（8.04/5.63/3.48GB）、VAE `ae.safetensors` 335MB；8 步 CFG 1 `res_multistep`+`simple`、`ModelSamplingAuraFlow shift=3`、`CLIPLoader type=lumina2`。8GB 可行性**未验证** |

## 11. v3.0.0 新增：打包与发行工具

| 工具 | 许可证 | 说明 |
| --- | --- | --- |
| PyInstaller（可选，仅 `packaging/lowvram_studio.spec` 使用） | GPL-2.0 with exception（允许打包专有程序） | 产物是 onedir 文件夹；本仓库不分发 PyInstaller 自身 |
| GitHub Actions 官方 actions（checkout / setup-python / setup-node / upload-artifact / download-artifact / attest-build-provenance） | 各自 MIT | 只在 CI/Release 里引用 |
| `pythonnet` + `clr_loader`（pywebview Windows 后端依赖） | MIT | 仅 PyInstaller 构建时需要 |
