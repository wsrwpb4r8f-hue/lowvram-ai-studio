# 低显存 AI 工作台 v2.0.0 — 第三轮深度调研报告（RESEARCH_V2）

> 调研日期：2026-12-30（Asia/Shanghai）。所有链接均为本轮实际访问过的公开页面；标注「已核实」的是本轮在官方仓库/文档/模型卡里直接读到的原文；标注「未验证」的是没有本机 RTX 5070 8GB / ComfyUI / WanGP 实机可复现，需要本机实测确认。
> 目标机：Windows · RTX 5070 笔记本 8GB（Blackwell sm_120）· 32GB 内存 · ComfyUI（SDXL / FLUX.2 klein）+ WanGP（MiniMax H3）· 模型在 E 盘。

---

## 0. 一页结论（先看这里）

| 议题 | 本轮结论 | 落到 v2.0.0 的哪里 |
| --- | --- | --- |
| 一句话→分镜→成片 | WanGP 的 MiniMax H3 **FL2VA**（首帧/尾帧锚定）与 **Ref2VA**（参考图/视频/音频保角色）分工明确；跨镜头一致性的关键不是「提示词更狠」，而是 **角色图/角色卡 + 固定种子策略 + Ref2VA 六段式提示词**。WanGP 自己已有 Showrunner/Deepy（本地 LLM 驱动），但需要大模型与额外显存，8GB 互斥场景下工作台的**轻量规则拆镜 + 逐镜 ComfyUI→WanGP→ffmpeg** 更稳。 | `app/storyboard.py`、前端「🎞️ 成片」页签 |
| ffmpeg 合成 | `xfade`（转场）沿链式偏移拼接、`amix` 混 BGM、`subtitles` 烧 `.srt` 均为官方滤镜；缺 ffmpeg 时给出可复制命令 + 播放列表 + `.srt`（降级不失败）。 | `app/storyboard.py` 的 `FFmpegAssembler` |
| 本地配音/音效 | **Qwen3-TTS**（Apache-2.0，0.6B≈1.8GB/1.7B≈3.9GB+0.68GB tokenizer，8GB 卡可跑但**与生图/生视频互斥**，只能分批串行）与 **ACE-Step 1.5**（MIT，官方称 <4GB VRAM，仓库口径 6GB–24GB+）都可用，但都不在 v2.0.0 内自动调用，只在成片页给出建议与互斥提示。 | 文档 + 成片页提示 |
| 轻量离线反推 | **WD14 v3（SmilingWolf ViT v3，Apache-2.0，`model.onnx` 379MB）** 最省（CPU ONNX 数 MB~几百 MB 内存，标签模式），**Florence-2-base-ft ONNX（MIT，INT8 约 270MB）** 适合自然语言一句描述，**Moondream2（Apache-2.0，2B，int8 约 2.6GB）** 质量更好但更重；**Moondream 3（9B MoE，BSL 1.1 非商用）** 8GB 不划算。=> 默认推荐 **WD14 ViT v3 ONNX（CPUExecutionProvider 强制）**，Florence-2 为可选第二后端。**一律不预下载权重**。 | `app/reverse_prompt.py` |
| LoRA 视觉卡片 | `.safetensors` 头 = 8 字节小端 u64 头长 + JSON（含 `__metadata__`）；触发词优先读 `<file>.civitai.info` 的 `trainedWords`，其次 `ss_activation_tags`、`ss_tag_frequency`（取高频且排除通用词）、`modelspec.tags`；底模架构看 `ss_base_model_version` / `modelspec.architecture` / 张量键名。缩略图约定 `<name>.preview.png|jpg|webp` 与 `<name>.png|jpg|webp`（`.png` 预览优先于 `.preview.*`）。 | `app/lora_library.py` |
| Multi-LoRA | SDXL 用 `LoraLoader`（MODEL+CLIP），FLUX 系一般用 `LoraLoaderModelOnly`；**SDXL LoRA 套 FLUX 不生效（大量 `lora key not loaded`）甚至形状不匹配报错**，FLUX.2 klein 4B/9B LoRA 在 diffusers 里也曾因 block 数不一致加载失败（PR #13030/#13119 修复）。=> 工作台在选 LoRA 时按架构**标红拦截**。 | `lora_library.validate_stack()` + `workflows.add_loras()` |
| WanGP 版本口径 | 本轮核实：**v20.00 发布于 2026-11-17**（Smart Inputs Chunker、VAE Tiling Auto、`WGPKernels 1.5.1`）；**v21.21（2026-10-22 后）** 前还有 **v18.00（2026-10-11）H3 Veda Sparse**、**v18.19（2026-10-18）H3 LightVAE（BF16/INT8 ConvRot）**；**截至 2026-12-27 最新为 v24.10**（引入 **H3/Wan2.2 的 LiveVAE INT8 ConvRot**）；`--profile 0` 从 **v18.21（2026-10-21）** 起可用。任务书里「WanGP v20.00 + LiveVAE INT8」是合并口径，**LiveVAE INT8 实际要 v24.10+**，工作台按功能分别标注最低版本并做优雅降级。 | `wangp_client.py`、`app/wangp_features.py` |
| ComfyUI 内存参数 | 官方启动参数表（2026-11-18 更新）：`--async-offload [NUM_STREAMS]` **NVIDIA/AMD 默认已开（2 路）**，关闭用 `--disable-async-offload`；`--lowvram` 开启动态显存时无效；**`--normalvram` 已被移除（PR #13922，2026-05-16 合并）**，继续传会直接启动报错；`--fast-disk` 在模型盘被识别为快盘（NVMe）时自动启用。 | `doctor.py` 新增检查项 |
| ComfyUI 版本 | 截至 2026-12-23 最新 **v0.50.0**（v0.18.0 = 2026-03-21 引入 `--enable-dynamic-vram`、`--fp16-intermediates`）。 | `doctor.py` |
| 新模型卡片 | **FLUX.2 klein 4B GGUF Q4_K_M 2.6GB**（`unsloth/FLUX.2-klein-4B-GGUF`，Apache-2.0，需 `ComfyUI-GGUF` 的 `UnetLoaderGGUF`，放 `models/unet`）；**Z-Image Turbo NVFP4 4.51GB**（`Comfy-Org/z_image_turbo`，Apache-2.0，**NVFP4 需 RTX 50 系 Blackwell**，配 `qwen_3_4b` + `ae.safetensors(Flux1 VAE)`，ComfyUI 原生模板）。 | `model_center.py` 清单 |
| AgentDeck 桥接 | 只读检查 `/workspace/agentdeck@0.3.0`：生图通道 `openai-images` 走 `POST <base>/v1/images/generations`（Bearer，`{model,prompt,n,size}` → `data[].b64_json|url`）；视频通道 `custom-rest` 走 `POST <submitPath>` → 返回 `task_id` 或 `data[0].url`，再按 `statusPath` 轮询。=> 桥接同时提供 **OpenAI 兼容生图端** + **AgentDeck custom-rest 视频端**。 | `app/agentdeck_bridge.py` |

---

## 1. 一句话→分镜→成片：一致性与音画合成

### 1.1 官方事实（已核实）
- **WanGP README / docs/MODELS.md**：MiniMax H3 分 **FL2VA**（文/首帧/尾帧/注入帧，适合「帧本身是约束」）与 **Ref2VA**（参考图/参考视频/参考音频，适合「不同属性来自不同参考」）；Ref2VA 最多 **3 段参考视频、3 段参考音频**，各 15 秒预算；**Veda Sparse** 同时支持 FL2VA 33B/Pruned 20B 与 Ref2VA 33B/Pruned 20B，需要 Triton 且 compute capability ≥ 8.0（RTX 5070 满足）。
  - <https://github.com/deepbeepmeep/WanGP/blob/main/docs/MODELS.md>
  - <https://github.com/deepbeepmeep/WanGP/blob/main/README.md>
- **Ref2VA 提示词结构（六段，WanGP `models/minimax_h3/prompt_enhancer.py` 原文）**：
  `subject_definitions:` → `summary:`（以 `[reference generation]` 等任务类型开头）→ `retention_analysis:`（`fully_preserved` / `partially_preserved` / `attribute_transfer` / `weak_reference`）→ `detailed_description:`（`[Shot 1]` 无时间戳，后续 `[Shot N] At MM:SS.mmm, ...`；参考生成建议 `detailed_description` 约 **350–500 英文词**）→ `overall_soundscape:` → `non_diegetic_music:`；对白写在 `<d>[Language] ...</d>`。
  - <https://github.com/deepbeepmeep/Wan2GP/blob/7e45fe7e/models/minimax_h3/prompt_enhancer.py>
- **FL2VA 提示词**：同样三段式音画提示词；首帧写 `<Picture 1> belongs to [Shot 1] at 0.00 seconds.`；首+尾帧时 `<Picture 1>` 锚 0.00、`<Picture 2>` 锚结尾；单连续镜头通常优于硬切。
  - <https://github.com/deepbeepmeep/Wan2GP/blob/7e45fe7e/models/minimax_h3/minimax_h3_handler.py>
- **社区实战（已核实，非受控基准）**：Ref2VA 用**角色设定图（character sheet）**比单张头像跨角度一致性好很多；`Rescale Internally Image Ref` 提到 400% 更还原但更慢；Ref2VA 常见代价是锐度/颗粒感略差于 FL2VA。
  - <https://note.com/mattariyukkuri/n/ne11fe421c814?hl=en>（2026-08-28）
  - <https://www.virse.ai/blog/minimax-h3-reference-guide>（2026-08-20）
- **WanGP 自带 Showrunner/Deepy**（v18.19 起 Deepy 能「一分钟 brief 拆镜、保持一致、卡点剪辑、修黑帧/静音/错字」）——但它是本地 LLM 驱动的重型工作流；8GB 笔记本上 LLM 与生成模型互斥，工作台 v2.0.0 改为**规则引擎拆镜 + 可选外部 LLM（OpenAI 兼容端点）**，默认纯离线。
  - <https://github.com/deepbeepmeep/WanGP/blob/main/README.md>
- **WanGP settings 字段（已核实）**：`image_prompt_type`（`S` 首帧/`E` 尾帧…）、`image_start`、`image_end`、`image_refs`、`video_prompt_type`（`I` 参考图、`K`/`KI` 背景+参考、`F` 注入帧…）、`image_refs_relative_size`。
  - <https://github.com/deepbeepmeep/WanGP/blob/main/docs/SETTINGS.md>
  - <https://github.com/deepbeepmeep/wan2gp/blob/main/wangp-agent/SKILL.md>

### 1.2 ffmpeg 合成（已核实）
- `xfade=transition=fade:duration=2:offset=5`（视频交叉淡化）；`acrossfade=d=`（音频交叉淡化）；`amix=inputs=2:duration=first:dropout_transition=2` + `-stream_loop -1` 让 BGM 循环并混音；`subtitles=subs.srt:force_style='FontName=...,FontSize=24,...'` 烧字幕（需 libass）；`concat=n=3:v=1:a=1` 做同规格硬切拼接。素材分辨率/像素格式不一致时先 `scale=...,pad=...,setsar=1,fps=...,format=yuv420p` 归一化。
  - <https://www.ffmpeg.org/ffmpeg-filters.html>（xfade / acrossfade / amix / subtitles / concat 章节）
  - <https://stackoverflow.com/questions/61811125/ffmpeg-combine-audio-mix-code-into-complex-concate-script>

### 1.3 轻量本地配音/音效（已核实，不自动调用）
- **Qwen3-TTS**（Apache-2.0，2026-01 发布，0.6B/1.7B）：0.6B 模型 1.8GB、1.7B 3.9GB，另需 0.68GB tokenizer；官方仅 CUDA，第三方估算 1.7B 需 ~6–8GB 空闲显存、0.6B ~3–4GB。**在 8GB 卡上必须与生图/生视频错峰**。
  - <https://github.com/QwenLM/Qwen3-TTS>
  - <https://localaimaster.com/blog/qwen3-tts-local-setup>（2026-08-16）
  - <https://techno-witch.com/local-text-to-speech/>（2026-12-02）
- **ACE-Step 1.5**（MIT，音乐/音效）：模型卡称 <4GB VRAM 可本地跑，仓库分档 6GB（2B turbo+INT8+CPU offload）到 24GB+，全量下载约 10GB。
  - 同上 techno-witch 汇总（2026-12-02 核对）
- 结论：v2.0.0 **不内置 TTS/音乐生成**，成片页支持「自备 BGM 文件路径混音」，并在 UI 写明互斥提示（先出片、后配音；不要与 WanGP 同时开）。

---

## 2. 轻量离线反推提示词（CPU/ONNX，不抢 8GB 显存）

| 方案 | 体量（官方/实测口径） | 许可证 | 输出形态 | 8GB 互斥成本 | 结论 |
| --- | --- | --- | --- | --- | --- |
| **WD14 Tagger v3 · ViT**（`SmilingWolf/wd-vit-tagger-v3`） | `model.onnx` **379MB**（SHA256 `35f23693…065b6`），`selected_tags.csv` 10,861 词（Danbooru 到 2024-02） | **Apache-2.0** | 标签（sigmoid 多标签，常 448×448 BGR） | **CPU 推理，0 显存** | ✅ 默认推荐 |
| WD14 v3 · EVA02-Large | 约 1.2GB | Apache-2.0 | 标签 | CPU 可跑；GPU 约 1GB 显存 | 备选，较慢 |
| **Florence-2-base-ft ONNX** | 四图 INT8 总计约 **270MB**（vision 93.7MB / encoder 43.7MB / decoder_merged 98.2MB / embed ~30MB）；fp16 约 520MB | **MIT** | 自然语言一句话（`<MORE_DETAILED_CAPTION>`） | CPU 可跑，需 `onnxruntime` + tokenizer | ✅ 可选第二后端 |
| Florence-2 PromptGen v2.0（ONNX） | 同上结构，专门写 SD 提示词（`<GENERATE_TAGS>` / `<MIXED_CAPTION>` / `<MORE_DETAILED_CAPTION>`） | MIT | SD 风格提示词 | 同上 | 可选（同一加载器） |
| **Moondream2**（vikhyatk/moondream2，2025-06-21 版） | 2B 稠密，BF16 约 3.9GB；int8 运行约 2.6GB、int4 约 2.0GB | Apache-2.0 | 自然语言 caption/query | CPU 很慢；GPU int4 约 2GB | 备选，非默认 |
| Moondream 3 Preview | 9B MoE（2B 激活），32K ctx | **Business Source License 1.1**（非开源商用，托管需授权） | caption + 结构化 | 显存大 | ❌ 不推荐 8GB / 非商用许可 |

- 来源：<https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/blob/main/model.onnx>、<https://huggingface.co/deepghs/wd14_tagger_with_embeddings/blob/main/README.md>、<https://huggingface.co/Heliosoph/florence-2-base-ft-quantized-onnx>、<https://huggingface.co/onnx-community/Florence-2-base-ft/tree/9f4d15b733061a43d1dfec78b30dc9817e9cfe6a/onnx>、<https://huggingface.co/AbrahamPJ/florence2-promptgen-onnx>、<https://huggingface.co/vikhyatk/moondream2>、<https://docs.moondream.ai/>（BSL 1.1 说明）。
- 实现口径：`onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` **写死 CPU**，避免与 ComfyUI/WanGP 抢 8GB；权重放 `数据目录/models/wd14_vit_v3/`（非 C 盘），**不预下载**，未安装时明确返回「未安装本地反推模型，已降级到图片元数据读取 / 近似反推」，并原样附上元数据解析结果，绝不编造标签。

---

## 3. LoRA 视觉卡片与自动触发词

### 3.1 safetensors 头部（已核实）
- 结构：前 8 字节小端 `u64` = JSON 头长度，随后是 UTF-8 JSON；`__metadata__` 键存训练器写入的字符串字典（Kohya `ss_*`、Stability `modelspec.*`、部分 Civitai 侧车工具 `ssmd_*`）。读取只需打开文件前几十 KB，**无需加载权重、无需 torch**。
  - <https://civitai.com/articles/7405/meta-data-key-words>（关键词清单：`modelspec.architecture`、`modelspec.tags`、`modelspec.title`、`ss_base_model_version`、`ss_tag_frequency`、`ss_activation_tags`、`ss_sd_model_name`、`ss_output_name` 等 100+）
  - <https://civitai.com/articles/6441/how-to-extract-safetensor-training-captions-on-the-command-line-using-bash-linux-macos>
- 触发词优先级（社区共识 + `sai_model_spec_tools` 实现）：
  1. `<file>.civitai.info` 的 `trainedWords`（Civitai Helper 生成，最准）
  2. `<file>.json`（A1111 内置 LoRA 编辑器的 `activation text` / `preferred weight`）
  3. `__metadata__.ss_activation_tags`（逗号分隔）
  4. `__metadata__.ss_tag_frequency`（Kohya：`{folder: {tag: count}}`，取最高频且排除 `1girl/solo/…` 通用词）
  5. `modelspec.tags` / `ssmd_keywords`
  - <https://github.com/FNGarvin/sai_model_spec_tools/blob/main/query-lora-metadata.py>
- 架构判定：`ss_base_model_version` / `modelspec.architecture` / `ss_sd_model_name` / `modelspec.title` / 文件名 关键词（`sdxl/sd_xl/il/pony`→SDXL；`flux.2/flux2/klein`→FLUX.2 klein；`zimage/z-image`→Z-Image）；都没有再看张量键名；仍无法判定就诚实地写「未知（需在 Civitai 页面核对底模）」。
- 侧车文件约定（已核实）：
  - `<model>.civitai.info`（Civitai API JSON：`id`(versionId)、`modelId`、`name`、`baseModel`、`trainedWords[]`、`description`、`images[]`、`stats`）
  - `<model>.json`（A1111 LoRA 元数据：`description` `sd version` `activation text` `preferred weight` `notes`）
  - `.sha256`（常见为纯十六进制文本；不把哈希当权重加载）
  - 预览：`<name>.preview.png` / `.preview.jpg` / `.preview.webp`，以及 `<name>.png|jpg|webp`（WebUI 优先 `<name>.png`，其次 `.preview.*`）
  - 来源：<https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper>、<https://github.com/Hakaki/ComfyUI-Civitai-LoRA-Rack>、<https://deepwiki.com/butaixianran/Stable-Diffusion-Webui-Civitai-Helper/4.4-data-management>

### 3.2 Multi-LoRA 兼容性坑（已核实）
- 同家族叠放：`LoraLoader`（MODEL+CLIP）链式串联即可；FLUX/视频类 LoRA 多为 model-only（`LoraLoaderModelOnly`），CLIP 侧打印 `lora key not loaded` 属正常。
- **架构不匹配 = 无效或报错**：SDXL LoRA 套 FLUX 会满屏 `lora key not loaded`（形状不匹配时直接 `Expected size for first two dimensions…`）；diffusers 侧曾有 FLUX.2 klein 4B/9B LoRA block 数不匹配失败（2026-01/02 PR #13030、#13119 修复），说明 **FLUX.2 klein LoRA 也要标清 4B / 9B**。
- 叠放强度建议：总和控制在 1.0–1.5 左右，不要每个都拉满 1.0。
  - <https://modeltrends.ai/apps/comfyui/nodes/load-lora>、<https://github.com/huggingface/diffusers/issues/9822>、<https://github.com/huggingface/diffusers/pull/13030>、<https://github.com/huggingface/diffusers/pull/13119>、<https://modelchief.com/blog/what-is-a-lora/>（2026-09-25）

---

## 4. WanGP（v20.00 → v24.10）+ RTX 5070 8GB 实战口径

- **时间线（已核实，官方 README「Latest Updates」）**：
  - **v17.17（2026-10-07）**：MMGP v4 并入 WanGP 主仓库；Profile 4 最多快 25%、省 50% 显存；Profile 5 快 50%；15s H3@1080p 从 25GB 降到 11GB；新增 `H3 VAE Upsampler x2`、`LTX 2.5 Detail Refiner x2`。
  - **v18.00（2026-10-11）**：**H3 Veda Sparse**（33B/Pruned 20B 的 FL2VA/Ref2VA，高分辨率/长视频最高 2× 加速，需 Triton、CC≥8.0）；RTX 50 系 **WanGP Compute Cache**（避免每次启动重编 PTX 写 SSD）；CUDA Graph 加速。
  - **v18.19（2026-10-18）**：**H3 LightVAE**（12 层视频解码器，BF16 与 **INT8 ConvRot**，FL2VA/Ref2VA 的 Video VAE 选择器；保留原 H3 编码器）；Flux 3 Klein 5.6B；Fish Audio Drama 3；WGPKernels。
  - **v18.21（2026-10-21）**：**Profile 0**（全自动：Reserved RAM 与空闲显存跟着当前模型走，切换大模型对低内存 PC 友好，实验性）。
  - **v20.00（2026-11-17）**：**Smart Inputs Chunker**（取代 Attention Head Splitter，选 Auto 仅在显存不够时切片；官方称 **15s H3@1080p 仅 8GB VRAM**，最坏情况多 1–2% 时间）；**VAE Tiling Auto**（同预算更大 tile，LTX-2.x VAE 额外 10–20% 加速）；需装 `WGPKernels 1.5.1`。
  - **v20.12（2026-11-22）**：Extreme Chunker（Auto 在支持模型上自动降级；峰值再降，速度可能 -10~30%）；pi-H3 DWD。
  - **v20.21（2026-11-26）**：启动翻倍加速；LoRA 常驻 RAM；异步存盘；NVIDIA 硬件编码。
  - **v21.01–v21.30 / v22.00 / v24.00 / v24.10**：Vidu S3、Soulmancer、ACE Music V1 Flash；**v24.10（2026-12-27）** 新增 **LiveVAE INT8 ConvRot**（H3 与 Wan 2.2 5B 等；H3 上更快编解码，细节/运动可能和原 VAE 有差异）、SparseGP/KSol3（取代 SpargeAttn，**SpargeAttn→SparseGP 需先卸载旧包**）。
  - <https://github.com/deepbeepmeep/WanGP/blob/main/README.md>、<https://note.com/mattariyukkuri/n/n00cb79467542>（2026-12-04）、<https://aifilmhq.com/entry/wangp-v21-30-real-time-vidu-s3-edits-avatars-ace-music-flash-low-vram/>（2026-12-14）
- **CLI 参数（已核实，docs/CLI.md）**：`--profile 0-5`（或 `3.5`、`4.5`，默认 4）；`--quantize-transformer BOOL`；`--attention sdpa|flash|sage|sage2`；`--preload MB`；`--fp16`；`--compile`；`--perc-reserved-mem-max FLOAT`；`--max-vram/--max-ram`。Profile 4（推荐）、4.5（一次一块，省 ~1GB 稍慢）、5（保险丝，极低 Reserved RAM）、0（自动，实验性）。
  - <https://github.com/deepbeepmeep/WanGP/blob/main/docs/CLI.md>、<https://github.com/deepbeepmeep/wangp/blob/main/mmgp/README.md>
- **重要诚实说明**：`Smart Inputs Chunker`、`VAE Tiling`、`LiveVAE INT8`、`H3 Veda Sparse` 是 **WanGP 界面/配置项或模型变体选择**，CLI 文档没有给出对应开关。工作台 v2.0.0 的做法：
  1. 把这些选项如实写成「**WanGP 配置建议卡**」附在任务记录与界面（指向清楚：Configuration > Performance > Smart Inputs Chunker = Auto 等）；
  2. 只把 **已核实在 CLI 里的参数**（`--profile 0/4/4.5/5`、`--attention` 等）真正传给 `wgp.py`；
  3. 通过读取用户 WanGP 目录的 `README.md`/git tag 粗略识别版本，**版本不够时自动回退旧版参数并在界面写明「需 WanGP vX+，已降级」**；
  4. 任何涉及这些新特性的效果一律标「未验证，等本机实测」。
- **RTX 5070 8GB 建议档位**：5s(124 帧)@832×480 → Profile 4 起步；爆显存 → 4.5 → 5；想要 1080p/15s → 先升级 WanGP 到 ≥ v20.00 并开 Smart Inputs Chunker Auto（官方口径 8GB 可跑，本机未验证）。模型盘请用 NVMe（MMGP v4 会把 SSD 读速、PCIe 带宽、空闲 CPU 核都用上）。

---

## 5. ComfyUI 内存/存储参数（已核实）
- 官方启动参数表（docs.comfy.org，页面日期 2026-11-18）：
  - `--async-offload [NUM_STREAMS]`：**NVIDIA/AMD 默认启用（2 路）**；`--disable-async-offload` 关闭；`--async-offload N` 强制 N 路。**官方文档未提「需要 32GB 内存」**——32GB 内存对 `--async-offload` 是舒适区而非硬门槛，工作台在 `<32GB` 时提示可试 `--disable-async-offload` 排除传输相关崩溃（社区 PR #10953 有此建议）。
  - `--fast-disk`：强制磁盘后备动态加载/卸载；不显式设置时，**若所有模型文件都在被识别为快盘（NVMe）的存储上会自动启用** → 模型盘是 SATA SSD/HDD 时这条红利吃不到。
  - `--lowvram`：开启动态显存时**无效**；`--highvram/--novram/--gpu-only/--cpu` 与动态显存互斥。
  - `--vram-headroom GB`、`--reserve-vram GB`、`--disable-pinned-memory`、`--disable-mmap` 等。
  - **`--normalvram` 已移除**（PR #13922，2026-05-16 合并）：v0.16+ 传它会被 argparse 拒绝。
  - 版本：v0.18.0（2026-03-21，`--enable-dynamic-vram`、`--fp16-intermediates`）→ 最新 **v0.50.0（2026-12-23）**。
  - <https://docs.comfy.org/development/comfyui-server/startup-flags>
  - <https://github.com/Comfy-Org/ComfyUI/pull/13922>、<https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.18.0>、<https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.50.0>
  - <https://github.com/comfyanonymous/ComfyUI/pull/10953>、<https://blog.kingsclaw.org/comfyui-async-offload-fast-disk-memory-transfer-flags-explained/>（2026-12-12）

---

## 6. 新模型卡片（均不预下载）

### 6.1 FLUX.2 [klein] 4B GGUF Q4_K_M（2.6GB）
- 仓库：<https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF>（Unsloth Dynamic 2.0，基于 city96 的 ComfyUI-GGUF 工具链）
- 文件：`flux-2-klein-4b-Q4_K_M.gguf` **2.60GB**；Q8_0 4.3GB、Q5_K_M 3.07GB、Q6_K 3.41GB、BF16 7.75GB。
- 许可证：**Apache-2.0**（FLUX.2 klein 4B 模型家族 4B 全系 Apache-2.0；9B 为 FLUX Non-Commercial License）。
- 放置与节点：`ComfyUI/models/unet/`（GGUF 放 unet 目录），需自定义节点 **ComfyUI-GGUF**（city96）的 `UnetLoaderGGUF`；文本编码器可配 Qwen3-4B GGUF Q4_K_M（2.5GB，`CLIPLoaderGGUF`）或原有 `qwen_3_4b.safetensors`；VAE 仍为 `flux2-vae.safetensors`（0.34GB）。
- 8GB 口径（第三方算术估算，非基准）：Q4_K_M 权重 2.6GB + 约 1GB 工作内存 + 0.8GB 系统预留 ≈ 需 4.4GB（vramready.com 口径）；质量「good，细节/文字略有损失」。
- 来源：<https://vramready.com/models/flux-2-klein-4b/>、<https://synccomputers.co.uk/run-flux-locally-budget-gpu-guide/>（2026-10-07）、<https://github.com/black-forest-labs/flux2>、<https://docs.comfy.org/tutorials/flux/flux-2-klein>

### 6.2 Z-Image Turbo NVFP4（4.51GB）
- 官方：<https://docs.comfy.org/tutorials/image/z-image/z-image-turbo>（2026-12-24 页面）；模型卡 <https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/raw/main/README.md>（**Apache-2.0**，6B，8 步，S3-DiT，中英文字渲染强，官方称 16GB 消费卡特舒适）。
- 量化档（Comfy-Org/z_image_turbo）：`z_image_turbo_bf16.safetensors` 12.3GB；`z_image_turbo_int8_convrot.safetensors` 6.2GB；**`z_image_turbo_nvfp4.safetensors` 4.51GB**；GGUF Q4_0 3.68GB / Q8_0 6.58GB。
- 其余文件：`qwen_3_4b.safetensors`（8.04GB，可换 `qwen_3_4b_fp8_mixed` 5.63GB / `qwen_3_4b_fp4_mixed` 3.48GB）+ `ae.safetensors`（335MB，Flux 1 VAE）。
- 硬件：**NVFP4 是 Blackwell（RTX 50 系）专属 4-bit 格式**（RTX 5070 支持）；ComfyUI 原生模板（更新到带 Z-Image 模板的版本，约 v0.36+ / 文档口径 2026-12 最新 v0.50）。8GB 卡建议：NVFP4 4.51GB 主干 + FP4/FP8 文本编码器 + 自动卸载；第三方估算「8GB 以上 Blackwell 可用」，**未验证，等本机实测**。
- 来源：<https://bestllmfor.com/guide/z-image-turbo-local-installation-vram/>（2026-11-28 更新）、<https://iimagined.ai/blog/z-image-turbo-tutorial-2026>（2026-05-08）、<https://github.com/Tongyi-MAI/Z-Image>

---

## 7. AgentDeck ↔ lowvram-ai-studio 本机桥接（只读检查 `/workspace/agentdeck` @0.3.0，未改动）

### 7.1 AgentDeck 现有接口（代码位置）
- 生图：`src/core/image.ts` —— `openai-images` 通道：`normalizeImagesEndpoint(baseUrl)`：base 以 `/vN`、`/openai`、`/api/vN` 结尾则拼 `/images/generations`，否则拼 `/v1/images/generations`；请求头 `Authorization: Bearer <key>`；body `{model, prompt, n, size:"WxH"}`（仅 DALL·E 类模型加 `response_format:"b64_json"`）；响应读 `data[].b64_json` 或 `data[].url`。
- 视频：`src/core/video.ts` —— `custom-rest` 预设：`POST {baseUrl}{submitPath}`，body `{prompt, model?, image?, reference_images?}`，Bearer 鉴权；响应里先找视频 URL（`videoUrlPath`，如 `data[0].url`），没有就找 `task_id` 再 `GET {baseUrl}{statusPath}`（`{taskId}` 占位）；状态字段 `status/state`，`failed/error/cancelled/canceled/rejected` 视为失败；渲染层 `<video src={scene.videoUrl}>` **不带鉴权头** → 视频/图片文件 URL 必须用**签名 URL**（短期 token 查询参数）而不是 Bearer。
- 服务器：`src/server/server.ts` 仅 `/api/action`、`/api/events` 与静态文件；通道配置由用户在前端「视频通道 / 图像通道」里填 baseUrl / apiKey / path / 字段路径。

### 7.2 工作台提供的桥接契约（`app/agentdeck_bridge.py`）
- 默认**关闭**；仅接受 **loopback（127.0.0.1/::1）** 访问（即便主服务因手机遥控监听 0.0.0.0，桥接路由对非回环来源一律 403）；共享 **Bearer Token**（`secrets.token_urlsafe(32)`，仅存 `config.local.json`，`/api/config` 与诊断包里被打码/排除，日志不打印）；限流 `rate_limit_per_min`（默认 20，超限 429 + Retry-After）；队列上限 `max_queue`（默认 8）。
- 公开端点（均需 `Authorization: Bearer <token>`，常量时间比较）：
  - `GET /api/v2/bridge/health`
  - `GET /api/v2/bridge/capabilities`
  - `POST /api/v2/bridge/images` —— 异步提交 `{prompt, negative?, width?, height?, template_id?, model?, seed?, count?, loras?}` → `202 {task_id, status, poll}`
  - **`POST /api/v2/bridge/v1/images/generations`** —— OpenAI 兼容同步端（给 AgentDeck `openai-images` 通道直接填 Base URL `http://127.0.0.1:8765/api/v2/bridge`）；`model` 可填模板 id（`realistic`/`anime`/`guofeng`/`ecommerce`/`cinematic`）或 `flux2-klein`/`sdxl`；`size:"WxH"` → 宽高；返回 `{created, data:[{b64_json, url}]}`。
  - **`POST /api/v2/bridge/videos`** —— AgentDeck `custom-rest` 视频提交：`{prompt, model?, image?, reference_images?, resolution?, frames?, steps?, seed?, mode?}` → `202 {task_id, status:"queued", data:[]}`；`image` 可为 data URL（首帧 i2v）。
  - **`GET /api/v2/bridge/videos/{task_id}`** —— 状态轮询：`{task_id, status: queued|running|done|error, data:[{url:"http://127.0.0.1:8765/api/v2/bridge/files/{job_id}.mp4?exp=…&sig=…"}], error}`（`statusPath=/api/v2/bridge/videos/{taskId}`，`taskIdPath=task_id`，`videoUrlPath=data[0].url`）。
  - `GET /api/v2/bridge/jobs/{job_id}` —— 通用任务详情（含 `events`、`items`）。
  - `POST /api/v2/bridge/jobs/{job_id}/cancel`
  - `GET /api/v2/bridge/files/{job_id}` —— 用 HMAC-SHA256 签名（key=Bridge Token）的短时 URL 取成品（默认 6 小时），供 `<video>`/`<img>` 直接加载。
- 管理端点（仅回环、不需要 Bridge Token，给本机 UI 用）：`GET/POST /api/v2/bridge/config`（开关/限流/端口/打码 token）、`POST /api/v2/bridge/token`（轮换）、`GET /api/v2/bridge/setup-card`（「可直接复制给 AgentDeck 的接入说明卡」）。
- 接入说明卡对应 AgentDeck 侧填写：
  - 图像通道：类型 `openai-images`，Base URL `http://127.0.0.1:8765/api/v2/bridge`，API Key = Bridge Token，模型 = `realistic`（或 `anime`/`guofeng`/`ecommerce`/`cinematic`）。
  - 视频通道：预设 `custom-rest`，Base URL `http://127.0.0.1:8765`，API Key = Bridge Token，Submit `/api/v2/bridge/videos`，Status `/api/v2/bridge/videos/{taskId}`，taskIdPath `task_id`，videoUrlPath `data[0].url`，模型名可留空或 `minimax_h3_fl2va_pruned`。

---

## 8. 本轮没做成/必须留到本机实测的边界
1. 所有 ComfyUI / WanGP 真机路径（出图、生视频、Ref2VA/FL2VA 提示词效果、Smart Inputs Chunker、Veda Sparse、LiveVAE、Z-Image NVFP4、FLUX.2 GGUF 节点）**未在 RTX 5070 8GB 上实测**。
2. 离线反推：沙盒无权重，WD14/Florence-2 的 ONNX 推理只验证了注册表、预处理、未装权重降级与 CPU Provider 约束，**未跑真实权重**。
3. 配音/音效（Qwen3-TTS / ACE-Step）未集成，只提供说明。
4. AgentDeck 侧未改动任何代码；接入说明卡按 0.3.0 的代码契约编写，**未在两端联合实测**。
5. WanGP 版本检测是读取其目录 README/git 的近似判断，可能误判；误判时一律按「版本未知 → 不启用需新版的功能」处理。
