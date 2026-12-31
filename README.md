# 低显存 AI 工作台（LowVRAM AI Studio）v4.3.2

> 面向 8GB 显存笔记本（RTX 5070 Laptop 8GB / Blackwell sm_120）的「本地 AI 生图生视频统一工作台」。
> 全程中文、说人话：**选风格 → 写提示词 → 选画幅 → 出图/出视频/成片 → 配音配乐 → 后处理**，不用碰任何节点。
> 桌面只多一个快捷方式「低显存AI工作台」，ComfyUI 和 WanGP 在后台各自独立运行，**不占 C 盘、不删旧文件**。
> v4.3.2（2026-12-31 正式发布）：修复「🧰 创作工具 → 提示词库与收藏」在全新安装下为空的问题——32 张内置提示词卡片（生图 8 / 运镜 10［填入生视频提示词框］/ 漫剧 7 / 声音对白 5 / 秘籍 2）真正内置进「提示词库与收藏」、打开工具页签即加载，新增卡片收藏持久化（`library.json` 的 `card_favorites`，不复制不删除内置卡）；其余同 v4.3.1。
> v4.3.1（2026-12-31 正式发布）：修复首次向导 / 体检把已装好的外部 Kokoro 独立环境（`E:\muse\kokoro-venv`）误报为「配音后端未检测到」的问题——自动探测外部 Kokoro venv 与模型目录，如实分开报告配音 / 配乐后端状态，`synthesize()` 复用探测到的 python；真机体检 `ok=9, warn=0, fail=0`；其余同 v4.3.0。
> v4.3.0（2026-12-31 正式发布）：彻底移除 SDXL 默认引用、内置 32 张全链路提示词卡片、接入 Qwen-Image-Edit-2511 改图 / SeedVR2 3B 原生放大 / RIFE v4.26 补帧 / Qwen3-TTS 1.7B-CustomVoice 严格串行；2026-12-30 晚（#105）与 2026-12-31（#209 / #226 / #229 / #241）RTX 5070 8GB 真机实测已回填（`verified_real_device`）：FastH3-Omni 步数、LoRA 权重、Qwen-Image-Edit-2511、Kokoro v1.1-zh、flux3 步数、SeedVR2 3B 放大、RIFE v4.26 补帧均已定版；仅 Qwen3-TTS 真机推理未回传，诚实保留 `pending_real_device_test`（#238 口径：Kokoro 已是正式中文配音路线，不阻塞 v4.3.0）。
> v4.2.0 新增 **⚡ 一键模板**：**首帧抄运镜**（8 张运镜卡 → `minimax_h3_fasth3_omni` Ref2VA 一键出片）与 **漫剧分镜**（4 张 9:16 竖屏卡片 → 现有 `storyboard.py` 工程一键展开）。

## 🆕 v4.3.2 修复（提示词库内置 32 张卡 + 收藏持久化）

- **根因**：32 张提示词卡片区原先放在「⚡ 一键模板」页、只在打开该页签时加载；而「🧰 创作工具 → 提示词库与收藏」只读 `library.json` 里用户手动保存的提示词，全新安装为空。
- **卡片搬进「创作工具 → 提示词库与收藏」**：`app/static/index.html` 把卡片网格（`#pcCatTabs` / `#pcQuery` / `#pcCount` / `#pcGrid`）移到创作工具页顶部，打开工具页签即加载；「⚡ 一键模板」页保留跳转按钮 `#btnOpenPromptLib`。32 张卡口径不变：**生图 8 / 运镜 10（填入生视频提示词框）/ 漫剧 7 / 声音对白 5 / 秘籍 2**。
- **新接口（内置卡 + 收藏）**：`GET /api/library/cards`（支持 `cat` / `q` / `favorite` 筛选，全新空数据目录也立刻返回 32 张）、`GET /api/library/cards/{id}`、`POST /api/library/cards/{id}/favorite`（收藏 / 取消收藏）。卡片本体只读，来自 `app/prompt_cards.py`；收藏只把卡片 id 存进 `library.json` 的 `card_favorites`，**不复制、不删除内置卡**，坏 JSON / 失效 id 自动兜底，重启后收藏仍在，用户手动保存的提示词不受影响。
- **前端**：新增「⭐ 收藏」筛选项与每张卡的「☆ 收藏 / ⭐ 已收藏」按钮；声音分类标签改为「声音对白」；空提示词库文案改为引导使用上方 32 张内置卡；卡片可一键填入生图 / 生视频 / 成片剧本 / 配音语气 / BGM 提示词框。
- **测试**：新增 pytest —— 空数据目录启动即 32 张、字段与 `fill_target` 齐全、收藏 / 取消收藏持久化、坏 JSON 兜底、LAN 外部访问 401、前端接线。
- **未变**：`QWEN3_TTS_17B_CUSTOMVOICE: pending_real_device_test` 诚实标注保留；未改 `.github/workflows/`。

## 🆕 v4.3.1 修复（外部 Kokoro venv 自动识别）

- **自动探测外部 Kokoro 独立环境**：`app/audio_pipeline.py` 新增只读 `detect_kokoro_environment(config)`（不 import torch / kokoro）：优先级 **环境变量**（`LOWVRAM_KOKORO_PYTHON` / `KOKORO_PYTHON`、`LOWVRAM_KOKORO_VENV` / `KOKORO_VENV`）→ **显式配置** `audio.kokoro.python` / `audio.kokoro.venv` → `app/v43_presets.py` 记录的 `E:\muse\kokoro-venv` → 工作台主 venv；先看 site-packages 里有没有 kokoro 包（不执行代码），再用 `importlib.util.find_spec` 轻量探测（5s 超时）；返回 `source`（`external_venv` / `main_venv`）、`python`、`venv_path`、`kokoro_model_dir`。
- **模型目录自动探测**：环境变量 `LOWVRAM_KOKORO_MODEL_DIR` / `KOKORO_MODEL_DIR` → 配置 `audio.kokoro.model_dir` → 预设 `E:\muse\kokoro-model` → venv 同级 `kokoro-model`。
- **向导 / 体检如实区分配音与配乐**：`app/setup_wizard.py` 配音与配乐分开报告（如「配音后端 Kokoro 已检测到（独立环境：…；模型目录：…）；配乐后端未检测到」），不再因为只有 Kokoro 就误报「一个都没装」；`/api/v2/setup/check` 同步传入 `music_status`。
- **`synthesize()` 复用探测到的 python**：Kokoro 合成直接用探测结果里的 python（回退 `audio.kokoro.python`）。
- **新配置项与前端**：`config.DEFAULT_CONFIG.audio.kokoro` 新增 `venv`、`model_dir`；前端语音设置新增对应两行；`app/v43_presets.py` 导出 `KOKORO_V1_1_ZH_VENV` / `KOKORO_V1_1_ZH_MODEL_DIR`。
- **仍保留** `QWEN3_TTS_17B_CUSTOMVOICE: pending_real_device_test`（诚实标注，未变）。

## 🆕 v4.3.0 新能力

- **SDXL 默认引用清零**：二次元 / 国风模板改用 FLUX.2/3 Klein；默认模板与模型中心推荐清单不再出现 SDXL（`MODEL_FACTS["sdxl_base"]` / `sdxl_checkpoint` 保留旧配置兼容读取）。
- **32 张全链路提示词卡片**：`app/prompt_cards.py`（生图 8 / 运镜 10 / 漫剧 7 / 声音对白 5 / 秘籍 2，原文来自 `ai-prompt-deck`）；只读 API `GET /api/v2/prompt-cards`、`GET /api/v2/prompt-cards/{id}`；v4.3.2 起内置进「🧰 创作工具 → 提示词库与收藏」：`GET /api/library/cards`（支持 `cat` / `q` / `favorite` 筛选，全新空数据目录也立刻返回 32 张）、`GET /api/library/cards/{id}`、`POST /api/library/cards/{id}/favorite`（收藏 id 存在 `library.json` 的 `card_favorites`，不复制/不删除内置卡），支持分类筛选、搜索、收藏与一键填入生图/生视频/成片剧本/配音语气/BGM 提示词框。
- **Qwen-Image-Edit-2511 改图模板**：`build_qwen_image_edit_2511`（UnetLoaderGGUF → ModelSamplingAuraFlow shift=3.1 → CFGNorm=1；CLIPLoader type=qwen_image；ImageScaleToTotalPixels lanczos 1MP；正/负 TextEncodeQwenImageEditPlus 都过 FluxKontextMultiReferenceLatentMethod index_timestep_zero；原版 20–40 步 / CFG 3~4 / euler+simple，默认 20 步 / CFG 4.0）。**2026-12-31 真机跑通（`verified_real_device`，#226）**：1024×1024、20 步、CFG 4、euler/simple、shift=3.1、CFGNorm=1、seed 42、lowvram，正常 **GPU VAE decode** 无崩溃，`Prompt executed in 313.74s`（约 5 分钟）、`status: success`、显存峰值约 7.6GB，输出 `E:\成品\qwen_edit_pagefile_test_00001_.png`（1,551,334 B，雪山黄昏背景替换且保持人物主体）。⚠️ **单张约 5 分钟、显存峰值约 7.6GB，运行时避免同开 WanGP / 游戏**（API `runtime_warning` 同步标注）。此前 `VAEDecode` 崩溃根因是 D 盘 16GB pagefile 未生效（注册表 `PagefileOnOsVolume=1`）；改为 `0` 重启生效后（总虚拟内存 48.4GB）即跑通，失败历史保留在 `real_device_history`。
- **SeedVR2 3B 原生放大 + RIFE v4.26**：`build_seedvr2_upscale`（1 步 / CFG=1、tiled 512/128、Split auto、手动帧数 4n+1 校验、`color_correction_method` 强制默认 `lab`、不得 `none`）；RIFE v4.26 24,636,301 bytes + SHA-256 `45c7f741…f53f` 已真机完整核验；SeedVR2 3B 下载路径去掉 `split_files/` 前缀（旧路径真机 404）：主模 3,458,259,704 bytes（前缀 `c3dec8bc…a157`）→ `diffusion_models/`、VAE 501,324,814 bytes（前缀 `20678548…2ca1`）→ `vae/`，完整哈希待补核。**2026-12-31 真机转正（`verified_real_device`，#241）**：**SeedVR2 3B 放大**——ComfyUI 原生节点（SeedVR2Preprocess / Conditioning / PostProcessing + VAEEncodeTiled/DecodeTiled 512/128 + KSampler 1 步 / cfg=1 / euler+simple / denoise=1 / seed=42），模型 `seedvr2_3b_int8_convrot` + `seedvr2_ema_vae_fp16`，`--lowvram`；`test_combat_w06.mp4` 第 50 帧 832×480（lanczos 预放大 x2）→ **1664×960**（`E:\成品\seedvr2_test_2x.png`，2,280,908 B），冷跑（含模型加载）**12.1s**、稳态 **3.1s/帧**（107 帧约 5.5 分钟）、显存峰值 **5876 MiB**；比 lanczos x2 明显锐利（头发/衣纹/边缘细节回来，背景呈绘画笔触），**轻微红边过锐伪影**（如实标注）；运行时别与 WanGP / 游戏同跑。**RIFE v4.26 补帧**——新装 `ComfyUI-Frame-Interpolation` 到 `custom_nodes`（精简 `__init__.py` 只导入 RIFE，原备份 `__init__.py.orig`，未新装 pip 包）；`rife4.26.pkl` 转 `ckpts/rife/rife426.pth`（去 `module.` 前缀 + 去 `teacher`/`caltime` 训练键，198→158 键，原文件未动）；`test_combat_w06.mp4` 832×480 24fps 107 帧，multiplier=2 / fast_mode / ensemble / scale=1.0 / float32 → **48fps 213 帧 832×480**（`E:\成品\rife_test_48fps.mp4`，2,183,351 B），耗时 **12.2s**、显存峰值 **2036 MiB**；抽插帧对比手臂位置居中、无明显拖影/变形。
- **Qwen3-TTS 1.7B-CustomVoice / Kokoro v1.1-zh 严格串行**：默认 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`，固定 `bfloat16 + sdpa`（免编译 flash-attn）、5 位原生中文音色（Vivian/Serena/Uncle_Fu/Dylan/Eric），只有 1.7B 支持 instruct；24kHz 单声道混音统一升 48kHz + `loudnorm -16 LUFS`，走现有 `GpuMutex(audio)` 与生图/生视频严格串行。**Kokoro v1.1-zh 已真机转正（`verified_real_device`，#209）**：`E:\muse\kokoro-venv`（Python 3.11）装好 `kokoro 0.9.4 + misaki[zh]` + 真 `jieba 0.42.1`（19,214,172 B，SHA-256 与 PyPI 一致）及模型 312.1MB；中文样音 `E:\成品\kokoro_sample_20261231.wav`（音色 `zf_001`，4.9s，235,244 B，CUDA 总耗时 29.5s）。Qwen3-TTS 真机推理仍待实测（#238 口径：Kokoro v1.1-zh 已是正式中文配音路线，不阻塞 v4.3.0，Release 说明里如实写清未实测）。
- **flux3 步数真机对照定版（`verified_real_device`，#229）**：`build_flux2_txt2img` + `flux3-image-klein-int8-convrot` + `qwen3vl_4b_int8`（CLIP type=flux3）+ `flux2-vae`，1024×1024、seed 42、8/16/24 步各 2 轮：稳态 **8 步 4.2s / 16 步 8.1s / 24 步 12.1s**（约 0.5s/步线性），同参数双轮 sha256 严格一致、三组哈希互不相同 → 步数真生效；8 步构图已干净完整，16 步花瓣/水面细节略收敛，24 步无可见增益（8–16 步饱和）。**默认保持 16 步（约 8s，质量优先），8 步作快速档，不推荐 24 步作默认**；默认生图模板 `preset_status` 同步转为 `verified_real_device`。
- **真机实测回填（2026-12-30 晚 `#105`，RTX 5070 Laptop 8GB，`seed=42` / `832×480` / 5s，`verified_real_device`）**：
  - **`FastH3-Omni pruned` 步数写死 `8`**：16 步实测 denoising 仍为 `8/8`、中间帧与 8 步逐字节相同（固定 8 步蒸馏，步数参数被忽略）→ 一键模板 / 成片页不再暴露假步数选项（`ocSteps` 移除，选 `minimax_h3_fasth3_omni` 时 `sbSteps` 锁定为 8），后端 `build_settings` / `jobs._run_video` / `oneclick_templates` 全部强制 8 并写明中文原因；OOM 降参梯子也不再降步数。
  - **`BUNNY Pure 2D Anime` 默认权重 `0.6`**（237.1s vs 0 权重 261.5s，更干净平涂、线条更稳）；**`Combat` 默认权重 `0.6`**（340.0s vs 0 权重 422.1s，动作接触更实、更动态）。`v43_presets.VIDEO_LORA_DEFAULTS` / `default_video_lora_weight()` 写入定稿值。
  - **WanGP 视频 LoRA 路径与字段名修正**：`minimax_h3` / `fasth3_omni` 默认目录指向 **`loras/minimax_h3/`**（放 `loras/` 根目录真机报 missing），settings 字段名用 **`activated_loras`** + `loras_multipliers`（不是 `loras`）；`jobs._run_video`、`storyboard`、`build_settings` 全链路对齐。
  - **缓存路径强制纯英文加强**：`TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH` 等统一兜底到 `E:\lowvram-studio\cache\...`（启动脚本 + 安装器 + `subprocess_env` + 环境医生新增 `cache_env_ascii` 检查）；真机：中文路径会在 SSH 会话编码下导致 WanGP 崩溃，`E:\muse\triton-cache` 实测正常。
- **2026-12-31 真机回填后仍未完成项（仍标 `pending_real_device_test`）**：仅剩 Qwen3-TTS 1.7B-CustomVoice 真机权重推理与串行切换时序仍待实测（#238 口径：Kokoro 已是正式中文配音路线，不阻塞 v4.3.0，Release 说明里如实写清未实测）。~~Qwen-Image-Edit-2511~~（已跑通）、~~Kokoro v1.1-zh~~（已出样音）、~~flux3 默认步数~~（已定版）、~~SeedVR2 3B 放大~~（已出图）、~~RIFE v4.26 补帧~~（已出片）均已转正 `verified_real_device`。
> v4.1.0 已按 Windows RTX 5070 8GB 真机实测结果修复 8 项问题（安装器配置深度合并/备份、Python 严格校验、`flux3` CLIPLoader、FastH3 Omni `image_refs`、`video.profile`、纯英文缓存路径、WanGP 版本探测、错误日志 40 行 traceback）。

**状态说明**：本仓库在无 Windows / 无 GPU 的云端沙盒中开发，后端核心逻辑用 pytest（Mock ComfyUI HTTP/WS、真实子进程假 WanGP CLI、**真实 ffmpeg 9.0 音视频合成 / 视频后处理 / loudnorm** 等）实测通过；**所有涉及本机 Windows / GPU / ComfyUI / WanGP / 真实音频模型权重的运行路径均未实测，界面与文档统一标注「未验证，等本机实测」**。

## 🆕 v4.2.0 新增（⚡ 一键模板，严格增量：不改现有核心逻辑与 v4.1.0 八项真机修复）

- 🎥 **首帧抄运镜（`app/oneclick_templates.py` + 前端「⚡ 一键模板」页）**：8 张精选运镜卡——**缓慢推近 / 电影拉远 / 左右摇移 / 360° 环绕 / 俯拍升起 / 一镜到底跟拍 / 希区柯克变焦 / 微手持呼吸感**。每张卡带 `id`、`name`、`description`、`motion_prompt_en`、`motion_prompt_zh`、`recommended_duration_s`、`recommended_steps=8`、`recommended_resolution=832x480`、`default_intensity` 与三档强度修饰（`subtle` / `medium` / `strong`，中英文都有）。选一张首帧图（上传，或填成品/数据/临时目录内的路径——经现有安全目录校验，拒绝 `..` 穿越与越界符号链接）+ 一张卡 → 组装 **Ref2VA 六段式**提示词 → 走**现有** `jobs.submit_video`（`minimax_h3_fasth3_omni` + `image_refs` + `video_prompt_type="I"` + `profile 4`；GpuMutex 显存互斥、`is_ref2va` 判定、OOM 重试全部保留）。
- 🎞️ **漫剧分镜（9:16 竖屏一键工程）**：4 张起步卡——**都市反转**（打脸逆袭）、**国风仙侠**（氛围感开场）、**校园甜宠**（日常互动）、**悬疑惊悚**（夜色伏笔），各 3–4 镜。填一句梗概 + 角色描述 → 一键展开成现有 `storyboard.py` 工程：每镜都锁角色 / 风格一致性前缀，带台词节拍、景别、与运镜卡配对的 `camera_preset`（引用上面 8 张运镜卡）、推荐 BGM 情绪与字幕样式建议；默认只生成工程，只有明确传 `start=true` / 勾选「生成后立即开始逐镜跑」才启动现有成片 pipeline。
- 🧭 **新增 API（沿现有 `/api/...` LAN 鉴权，非回环未带令牌一律 401）**：`GET /api/v2/oneclick/camera-presets`、`GET /api/v2/oneclick/comic-presets`、`POST /api/v2/oneclick/camera-move/build`、`POST /api/v2/oneclick/camera-move/launch`、`POST /api/v2/oneclick/comic-storyboard/build`、`POST /api/v2/oneclick/comic-storyboard/launch`。
- 🧩 **小修补（增量、向后兼容）**：`storyboard.build_video_prompt` 也识别 `fasth3_omni` / `omni` 为 Ref2VA 六段式，并支持镜头上新的英文运镜描述 `camera_motion_en`；成片页视频模型下拉补上 `minimax_h3_fasth3_omni`。
- 🧾 **诚实说明**：运镜模板通过结构化提示词 + `image_refs` 在 FastH3-Omni 上引导镜头运动；真正的骨架/光流级视频到视频（V2V）动作迁移需要额外的 V2V 权重，本仓库不打包也不下载。新增测试 `tests/test_v4_2_oneclick.py`（preset schema、强度修饰、路径穿越拒绝、FastH3-Omni payload 契约、漫剧一致性锁与运镜配对、LAN 鉴权）。

## 🆕 v4.1.0 修复（Windows RTX 5070 8GB 真机实测 8 项 bug，全部配回归测试）

- 🛠 **安装器深度合并 + 自动备份**：已有 `config.local.json` 不再被覆盖——先备份到 `备份/config.local.json.<时间>.bak` 和同目录 `config.local.json.bak`，再以默认配置为底深度合并（只补缺失键，保留 `comfyui.python` / `wangp.python` / `model_files` / `video` / `paths.models_root` / `paths.ffmpeg` / `paths.ffprobe` 等用户值）；全新安装时 `paths.models_root` 优先探测 `<ComfyUI>/models`。
- 🔍 **`_resolve_python` 严格报错**：显式配置的 `comfyui.python` / `wangp.python` 不存在、不是 python.exe、或缺少必需模块（ComfyUI 需 `yaml`，WanGP 需 `torch`）时直接报错并点名具体路径与缺失模块，**不再静默回退到工作台 venv**；同时补上便携版 `../python_embeded` 与 `env_venv` 探测。
- 🎨 **`CLIPLoader.type` 跟着模型家族走**：`flux3` / `flux3-image-klein` / `qwen3vl` → `type="flux3"`（真机 1024×1024 / 16 步 / 41 秒出图），老 `flux2` / `klein` 4B → `type="flux2"`；`flux3` Klein 推荐默认 `steps=16`（用户手动改的步数/偏好仍然优先）。
- 🎬 **`is_ref2va` 识别 `fasth3_omni` / `fasth3` / `omni`**：图生视频首帧自动同时写 `image_refs` + `video_prompt_type="I"`（真机 FastH3-Omni 832×480 / 124 帧 / 8 步 / profile 4 约 3 分 15 秒）。
- ⚙️ **`video.profile` 生效**：`resolve_video_feature_plan` 未收到请求 profile 时读 `config.video.profile`，仍未设置则默认 `4`（8GB 显存推荐），WanGP 稳定收到 `--profile 4`。
- 🧊 **缓存/临时目录强制纯 ASCII**：`subprocess_env` 与安装器、启动脚本发现缓存/临时目录含中文时自动派生成 `E:\lowvram-studio\cache\triton` / `...\torchinductor` 等纯英文路径，修复 triton `knobs.py` 因中文 `TRITON_CACHE_DIR` 经 GBK 传递抛 `UnicodeDecodeError` 的 19 分钟崩溃。
- 🏷 **WanGP 版本探测修正**：优先读 `wgp.py` 的 `WanGP_version` 常量，其次扫 README 全文（不再只看前 4000 字后落回过时的 `docs/CHANGELOG.md`），真机 v24.00 不再被认成 v18.19。
- 🧾 **job error 保留最后 40 行日志**：WanGP 失败时附带真实 traceback 最后 40 行（≤4000 字符），过滤 `nanobind` refleaks 页脚噪音，不再只剩最后一行噪音。

## 🆕 v4.0.0 新增（审计报告与第五轮调研见 `AUDIT_V4.md`）

- 🗂 **多项目工作区（`app/projects.py` + 顶栏项目下拉 + 「📁 项目」页）**：每个项目各自保存参考图路径、角色卡引用、提示词模板、项目通配符/变量、成片工程引用、画廊标签/星级/备注；支持新建 / 切换 / 归档（归档当前项目自动切走）/ 删除元数据 / 导出项目摘要 JSON。**纯元数据索引，不移动不删除你原有的 `E:\成品` 文件**。
- 🔮 **提示词通配符 & 动态组合引擎（`app/wildcards.py`）**：`{a|b|c}` 随机（显式种子可复现）/ 顺序 / 笛卡尔展开（带硬上限，超了明确报错不截断）；本地 `.txt` 词库（数据目录 `wildcards/` 或设置 `wildcards.dir`，如 `光影.txt`、`景别.txt`，提示词里写 `{光影}`）；变量 `{角色}` `{风格}`（成片里自动取角色卡名/风格）；未知 `{标记}` 原样保留并列清单；生图、生视频、参数矩阵、成片脚本四个入口全部打通，每张图的 .json 记录里留 `wildcard`（mode/seed/结果）可复现。
- 🖼 **画廊升级 + 前后对比滑块**：自定义标签、1–5 星评分、备注；关键词 / 模型 / 模板 / 日期范围 / 收藏 / 仅图或仅视频 / 标签 / 最低星级组合筛选 + 排序 + 分页（24/48/96 每页）；纯 CSS/JS 零外链 **Before/After 分割滑块**（`clip-path` + `range`，可拖动或键盘 ←→），用于 A/B 两组出图对比、画廊任选两图对比、放大/后处理图「↔ 对比原图」。
- ⌨️ **全局 `Ctrl+K` / `⌘K` 命令面板**：跳页签、切新手/进阶、切换项目、查显存、释放显存 `/free`、打开原版 ComfyUI、运行环境医生、创建脱敏备份、用模板生图、搜画廊/LoRA；支持 `/free` `/vram` `/comfy` `/mode` `/project` `/gallery` `/lora` `/template` 斜杠命令，↑↓ 选择 / Enter 执行 / Esc 关闭，不往文本框打字符、不抢文本框 Esc。
- 💾 **配置与工程备份 / 恢复中心（`app/backup_center.py`）**：一键打包配置（**默认脱敏**，清空 HF Token / Civitai Key / 桥接 Token / 局域网密码哈希并列 `redacted_keys`；含密钥备份必须二次确认并标注仅限本机保存）、角色卡/提示词库、LoRA 收藏备注、通配符词库、成片工程、项目索引 → 带 `manifest.json` + 逐文件 SHA-256 的 zip；恢复前完整性校验 + 路径穿越/符号链接/白名单/zip 炸弹拦截 + 自动创建回滚点；脱敏备份恢复时密钥沿用当前值。
- 🩺 **审计修复 26 项真问题 + 1 项 CI YAML 语法 bug**（详见 `AUDIT_V4.md`）：取消生视频被标 failed、显存互斥无引用计数与提前失败误释放、配音时间轴错位、源无音轨混音必挂、医生回滚路径穿越、`git pull` 缺 cwd、进程重复拉起、画廊 seed 文件名注入、矩阵 LoRA 轴被字符串化、post/audio/mask 多个接口路径越界写/读、LoRA 强度非数字 500、HF 仓库名/下载 URL 校验、ComfyUI v0.50 `/api` 前缀弃用警告、前端未捕获 Promise 与「保存成片重复新建工程」、spec hiddenimports 不全、workflow YAML 未真解析等；每条修复配回归测试。
- 🔢 版本号 `4.0.0`；旧 298 条测试全部保留通过，v4 新增审计回归 + 新功能测试 71 条（共 **369 passed**）；`node --check`、前端↔后端路由对齐、YAML 解析、`.bat/.ps1` 检查全过。

## 🆕 v3.0.0 新增（第四轮调研见 `RESEARCH_V3.md`）

- 🔊 **有声成片引擎**（`app/audio_pipeline.py`，无缝接进 `app/storyboard.py`）：
  - **可插拔 TTS 注册表**：**Qwen3-TTS**（Apache-2.0，0.6B/1.7B，GPU，走 `gpu_mutex` 串行；预设 9 音色 + 3 秒声音克隆）、**Kokoro-82M**（Apache-2.0 模型 + MIT 代码，纯 CPU、零显存、中文音色）、**外部命令**（你自己的 CLI，占位符 `{text_file} {out} {voice} {lang}`）。
  - **BGM 适配器**：**ACE-Step 1.5**（MIT，GPU，6–8GB 档用 2B turbo + INT8 + CPU offload，同样串行互斥）+ **本地音频库**（现成 BGM 直接混音）。
  - **严格串行释放显存**：音频任务开始前 `gpu_mutex.acquire("audio")`（先 `/free` ComfyUI、停掉 WanGP 子进程并等空闲显存），跑完立刻 `release`；`GpuMutex` 新增第三类任务 `audio`（原 image/video 行为不变）。
  - **没装模型就诚实降级**：`ok=False, degraded=True` + 中文原因 + 三步安装指引，**绝不生成假音频、绝不把静音当配音**；同时仍按镜头时长写出 `.srt`。
  - **时长一律 ffprobe 实测**：每段配音实测 → `adelay` 精确放到镜头起点（与 xfade 转场口径一致）→ `.srt` 用实测时长；台词超过镜头会**明确警告**并裁剪（或选「允许压到下一镜」）。
  - **ffmpeg 真合成 + `loudnorm`**：`loudnorm=I=-16:TP=-1.5:LRA=11` + `alimiter`；沙盒用真实 ffmpeg 9.0 端到端跑通（含静音检测验证对齐、ebur128 验证响度）。
- 🔬 **Grid 参数矩阵批量对比器**（`app/grid_matrix.py` + 前端「🔬 参数矩阵」页）：底模 × LoRA × 步数 × CFG × 种子自由勾选笛卡尔积；**安全上限**（默认 60，硬上限 400，单维度最多 8 个值，超了直接报错而不是悄悄截断）；**断点续跑**（跳过已完成）+ **失败跳过**（记录原因继续）；自动生成**独立、零外链、离线可双击打开**的对比页（图片 base64 内嵌、按维度筛选、点击放大、展开看参数与耗时 JSON）。
- 🎛 **视频后处理队列**（`app/video_post.py` + 前端「🎛 视频后处理」页）：裁剪 / 改分辨率与竖横屏（pad/crop/stretch）/ 改帧率 / 插帧（`minterpolate`，RIFE 仅提示）/ `loudnorm` / 文字或图片水印 / 抽首尾帧 / 导出 GIF；全部用系统 ffmpeg 真跑并 ffprobe 校验；**输出必须在成品目录内、绝不覆盖源文件、拒绝 `..` 穿越**；独立队列支持断点续跑与失败跳过。
- 🧩 **FLUX.2 klein 4B GGUF + Z-Image Turbo NVFP4 工作流**（`app/workflows.py`）：`build_flux2_gguf_txt2img`（`UnetLoaderGGUF`，按文件类型自动选 `CLIPLoaderGGUF` 或核心 `CLIPLoader(type="flux2")`）、`build_zimage_turbo_txt2img`（`ModelSamplingAuraFlow shift=3` / `CLIPLoader type="lumina2"` / `EmptySD3LatentImage` / 8 步 CFG 1 `res_multistep`）。`jobs.py` 提交前用 `/object_info` **预检节点**：缺 ComfyUI-GGUF 或 ComfyUI 太旧时给**中文安装步骤并停止提交**，绝不盲提交报错。
- ✂️ **抠图 / 蒙版工具**（`app/mask_tools.py`）：**纯 Pillow+NumPy** 的羽化 / 反相 / 扩张 / 腐蚀 / 阈值 / 合并 / 按蒙版抠透明 PNG（永远可用，不下载权重）；可选 `rembg`（代码 MIT，**强制显式 `u2net`/`isnet-general-use`，避开默认的 bria-rmbg 付费模型**）与 **SAM 3 原生节点探测**（SAM License，非 OSI 开源，允许商用但禁军事/核/间谍/逆向）。
- 🧭 **新手 / 进阶双模式 + 首次启动向导 + 本机性能历史**：右上角一键切换（持久化到 `ui.mode`；新手隐藏采样器/CFG/引擎等 `<details>` 高级区）；向导**只读体检 → 你确认后写配置**（ComfyUI/WanGP 路径、`E:\成品`、模型盘类型、ffmpeg/ffprobe、桥接与实验室开关、配音后端），**写前自动备份 `config.local.json`**；统计面板只统计本机真跑过的耗时/显存峰值/成功与 OOM 次数，**没数据就写「暂无实测记录，不估算」**。
- 🚀 **GitHub Actions CI/Release**：`.github/workflows/ci.yml`（pytest + `node --check` + `.bat/.ps1` 编码/换行/零删除 + 干净打包 + 解压复跑 + `sha256sum -c`）、`.github/workflows/release.yml`（tag → 测试 → 打包 → `SHA256SUMS.txt` → Release；可选 attestation；Windows PyInstaller onedir 手动可选，**未在 Windows runner 验证**）。`scripts/package_release.py` 确定性打包（排序 + 固定时间戳，两次打包哈希一致，包内自带 `SHA256SUMS.txt`）。
- 🔢 版本号 `3.0.0`；旧 210 条测试全部保留通过，v3 新增 88 条（共 **298 passed**）。

## 🆕 v2.0.0 新增（第三轮调研见 `RESEARCH_V2.md`）

- 🎞️ **成片（一句话 → 分镜 → 成片）**：写一句创意或整段脚本 → 规则引擎拆镜（纯离线）→ 绑定角色卡 + 固定种子策略 → 逐镜 ComfyUI 出首帧图 → 逐镜 WanGP 图生视频（FL2VA 首帧锚定 / Ref2VA 六段式保角色提示词）→ `ffmpeg` 自动拼接（`xfade` 淡入淡出或硬切）、可选 BGM 混音、`.srt` 字幕烧录；支持单镜重抽、↑↓ 调序、断点续跑、导出 `.mp4` + 工程 `.json`。**系统没有 ffmpeg 时优雅降级**为可复制的合成命令 + `.m3u` 播放列表 + `.srt` 字幕（沙盒里用真实 ffmpeg 跑过）。
- 🔍 **真·离线反推**：可插拔注册表 —— **WD14 Tagger v3 ONNX（Apache-2.0，标签模式，推荐默认）** / **Florence-2-base-ft ONNX（MIT，自然语言）** / 外部自定义命令；**强制 CPUExecutionProvider**，不抢 8GB 显存；只列模型清单、**不预下载**；未装权重时明确提示「未安装本地反推模型，已降级到图片元数据读取 / 近似反推」，并附上真实的 PNG 元数据解析结果，绝不伪造标签。另含离线「提示词润色」。
- 🧩 **LoRA 视觉卡片库**：**只读**扫描 LoRA 目录的 `.safetensors`（不移动/改名/删除/写入用户文件），解析头部 `ss_tag_frequency` / `modelspec.*` / `ss_base_model_version` 提取触发词与底模架构（SDXL / FLUX.2 klein / FLUX.1 / Z-Image / SD 1.5 / 未知），读取 `.civitai.info`、`.json`、`.sha256`、`.preview.png|jpg|webp` / 同名图缩略图；支持收藏、分类、推荐权重滑块（只写工作台数据目录）。**Multi-LoRA 叠加**注入 SDXL（`LoraLoader` 链）与 FLUX.2 klein（`LoraLoaderModelOnly` 链）工作流，**架构不匹配直接标红拦住**（如 SDXL LoRA 套 FLUX）。
- 🔌 **AgentDeck 本机桥接（默认关闭）**：仅 `127.0.0.1` + 共享 Bearer Token（`secrets.token_urlsafe(32)`，只存 `config.local.json`，`/api/config` 打码、日志/诊断包绝不含）+ 限流 + 队列上限。提供 OpenAI 兼容 `POST /api/v2/bridge/v1/images/generations`（给 AgentDeck `openai-images` 通道）与 AgentDeck `custom-rest` 视频流程 `POST /api/v2/bridge/videos` → `GET /api/v2/bridge/videos/{task_id}`，文件按 HMAC 签名短时 URL 下发；设置页可一键生成/复制「接入说明卡」。
- ⚙️ **WanGP v20+ 参数升级**：生视频支持 `--profile 0/4/4.5/5`（已核实 CLI 参数）、`Smart Inputs Chunker (Auto)`、`H3 Veda Sparse`、`H3 LightVAE INT8`、`LiveVAE INT8 ConvRot` 选项、草稿快速预览 → 2× 细化；**按本机 WanGP 版本（读 README/CHANGELOG 粗略识别）优雅降级**并标「需 WanGP vX+，等本机实测」；界面配置项以「配置建议卡」形式写入任务记录（不编造 CLI 开关）。OOM 重试时 profile 自动 4 → 4.5 → 5 升级。
- 🩺 **环境医生 v2**：新增模型盘存储类型（NVMe / SATA SSD / HDD；Windows 走 PowerShell，Linux 走 sysfs，识别不了就标未知）、ComfyUI 启动参数体检（**移除已废弃的 `--normalvram` 一键修复**，PR #13922）、`--async-offload` / `--fast-disk` 与内存建议、WanGP 版本与特性可用性；**更新前自动快照 `pip freeze`**（重点盯 numpy/torch）并在更新后给出差异告警与回滚命令。
- 📦 **模型下载与清单**：大文件下载前**磁盘预分配**（Linux `fallocate KEEP_SIZE` / Windows `FileAllocationInfo`，不破坏续传）；**装完自动冒烟测试**（safetensors 完整性 / GGUF 魔数 / LoRA 架构回报）；模型库新增 **FLUX.2 klein 4B GGUF Q4_K_M（2.6GB，Apache-2.0，需 ComfyUI-GGUF `UnetLoaderGGUF`）** 与 **Z-Image Turbo NVFP4（4.5GB，Apache-2.0，RTX 50 系 Blackwell 专用）** 卡片（仍不预下载）。
- 🧪 **实验性开关区**（默认全关、标风险）：Nunchaku FP4、CacheDiT、SageAttention2 —— 仅做配置记录与说明，不自动安装、不改工作流。
- 🔢 版本号 `2.0.0`，旧 138 条测试全部保留通过，v2.0 新增 72 条测试（共 210 passed）。

## ✨ 功能

- 🚀 **工作台 / 启动器**：一键启停 ComfyUI（WanGP 按需以独立 CLI 子进程运行，不嵌入其网页）、状态灯（未启动/启动中/就绪/出错）、实时显存条（nvidia-smi/pynvml，无 GPU 优雅降级）、日志面板把常见英文报错自动翻成中文原因 + 建议、可一键打开 ComfyUI 原版界面（应急用高级节点）。
- 🧠 **显存互斥 + 爆显存自动重试**：生图/生视频切换前自动 `/free` 卸载或停掉对方子进程并确认显存释放；OOM 最多自动重试 3 次：① 低显存策略（新版 ComfyUI 动态显存用 `--reserve-vram`，旧版回退 `--lowvram`；WanGP 用 `--profile 4.5 --quantize-transformer true --attention sdpa`）→ ② 降分辨率 → ③ 减帧数/步数；每次改动在界面和 `.json` 里写明。
- 🖼️ **生图**：文生图、图生图、放大修复（RealESRGAN，可商用）、局部重绘（上传 + 简易涂抹遮罩画布）。
- 🎬 **生视频**：文生视频 / 图生视频（首帧），进度、预览、取消；WanGP CLI headless（`wgp.py --process 设置.json --output-dir ...`），MiniMax H3 Pruned 20B，默认 5 秒 832×480。
- 🎨 **5 大风格模板**（已按 8GB 调好底模/采样器/步数/CFG/分辨率）：写实人像、二次元、电商产品、国风、电影感。
- 🧪 **自动调教**：出图可自动放大修复；A/B 两组参数对比，点选更喜欢的一组后记住偏好；提示词自动补质量标签；中文→英文（本地词典优先，联网翻译默认关闭）。
- 🔧 **自动调整**：按显卡档位推荐参数，`SDXL Lightning/Turbo` 蒸馏底模自动降到 ≤8 步；模型库逐个标注「8GB 是否适合」。
- 📦 **模型中心**：搜 Hugging Face（默认 `hf-mirror.com` 可切官方）与 Civitai（自填代理 + API Key，无可靠官方国内镜像，纯本机保存）；**镜像域名绝不发送 HF Token**；断点续传（HTTP Range）、SHA256 校验、下载前检查磁盘空间、自动放对目录、优先 `.safetensors`、**拦截 `.ckpt/.pt/.pth` 等 pickle 风险文件（需二次确认）**。
- 🔍 **拖图复刻**：读取 ComfyUI PNG `prompt`/`workflow`、A1111 `parameters`、Civitai 元数据一键回填；缺失模型列清单；预留本地小模型反推提示词接口（明确标注「近似反推，非原始提示词」）。
- 🧰 **创作工具**：提示词库与收藏、角色卡、成品画廊（筛选/收藏/对比/看参数/「再抽一张」）、本地历史耗时显示、夜间队列（失败跳过、断点续跑、完成报告、跑完关机默认关闭）。
- 🔊 **配音配乐 / 参数矩阵 / 视频后处理**：三个新页签（详见上文 v3.0.0 说明）；成片页一键跳到配音，配音整轨会自动写进工程并在「合成成片」时一起混入（含 loudnorm）。
- 🧭 **首次向导与双模式**：设置页或右上角随时重跑向导（只读体检 → 备份 → 写配置）。
- 📈 **本机性能历史**：生图/生视频/音频的耗时、P90、显存峰值、成功与 OOM 次数——只统计真跑过的。
- 📱 **手机遥控**：局域网扫码访问，**默认关闭**、强密码鉴权、不做任何公网映射/内网穿透。
- 🩺 **环境医生**：Python、NVIDIA 驱动、PyTorch/CUDA（**检查 `sm_120` 内核**）、依赖、模型完整性与重复模型 SHA-256 扫描（只读）、端口、磁盘、**虚拟内存/页面文件**、路径规范、`LongPathsEnabled`；一键修复先列改动 + 自动备份 + 可回滚；更新前记录 git commit 回滚点；导出脱敏诊断包。
- 📦 **两个双击脚本**：`安装_低显存AI工作台.bat` 与 `检测_环境与模型.bat`。

## 💻 硬件与软件要求（目标机）

| 项 | 要求 |
| --- | --- |
| 系统 | Windows 10/11，**非 C 盘 ≥ 40GB 空闲**（建议 E 盘） |
| 显卡 | NVIDIA RTX 5070 Laptop **8GB**（Blackwell，`sm_120`） |
| 内存 | 32GB（建议把虚拟内存也设在 E 盘，16–32GB） |
| PyTorch | **≥ 2.7.0 + CUDA 12.8 (cu128)**；官方现推荐 **cu130（需驱动 ≥ 580）**。`cu124/cu126` 不含 `sm_120` 内核，会报 `sm_120 is not compatible` / `no kernel image is available`。WanGP 推荐 Python 3.11 + PyTorch 2.10 + CUDA 13/13.1 |
| Python | 3.10+（工作台自身）；ComfyUI 便携版用其 `python_embeded\python.exe` |
| 已安装 | ComfyUI（含 SDXL / FLUX.2 klein 所需模型）与 WanGP（MiniMax H3），安装脚本会自动探测，找不到会弹窗让你选文件夹 |

## 🚀 安装步骤（Windows）

1. 把本仓库解压到任意文件夹（不要放 `C:\Program Files`，不要放桌面 / OneDrive）。
2. 双击根目录的 **`安装_低显存AI工作台.bat`**（`installer\` 里有同名备份与 PowerShell 版 `.ps1`）：
   - 自动选择 **E 盘** 作为工作目录（`E:\低显存AI工作台`），程序、venv、缓存、临时文件全部放这里；
   - 自动设置 `HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR`、`UV_LINK_MODE=copy`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`GRADIO_TEMP_DIR`、`TEMP`、`TMP`、`npm_config_cache` 全部指向 E 盘；
   - 自动探测 ComfyUI（含 `main.py`）与 WanGP（含 `wgp.py`），找不到会弹窗让你选文件夹；
   - **不删除、不移动、不覆盖任何旧文件/旧快捷方式**，改配置前先自动备份；只在桌面新增一个快捷方式「低显存AI工作台」。
3. 双击根目录的 **`检测_环境与模型.bat`**，把生成的 TXT 报告发回来（只读、已脱敏、不含任何密钥）。
4. 双击桌面「**低显存AI工作台**」打开中文界面。

> 批处理编码说明：`.bat` 为 **UTF-8（无 BOM）+ CRLF**，开头 `chcp 65001 >nul`，Win10/11 下中文正常显示；`.ps1` 为 **UTF-8 with BOM + CRLF**（Windows PowerShell 5.1 才能读中文）。

## 📁 工作目录结构

```
E:\低显存AI工作台\
├── config.local.json      # 本机配置 + 密钥（被 .gitignore 排除，绝不入库）
├── venv\                  # 工作台自己的 Python 虚拟环境（不合并 ComfyUI/WanGP 依赖）
├── 程序\                  # 本工作台代码副本 + 启动_低显存AI工作台.bat
├── 缓存\                  # HF_HOME / PIP_CACHE_DIR / TORCH_HOME / UV_CACHE_DIR ...
├── 临时\                  # TEMP / TMP / GRADIO_TEMP_DIR
├── 备份\                  # 改配置/修复/更新前的自动备份（可回滚）
├── 数据\                  # 偏好记忆、画廊索引、夜间队列、提示词库
├── 日志\                  # ComfyUI/WanGP 子进程日志
└── 检测报告\              # 检测_环境与模型 生成的 TXT + JSON 诊断包

E:\成品\YYYY-MM-DD\image|video\   # 成品 + 同名 .json 参数记录（可配置）
```

## 🔐 密钥与仓库安全

- API Key（HF token、Civitai Key）只存本机 `config.local.json`（已被 `.gitignore` 排除），不进代码、日志、仓库；日志会统一脱敏。
- 使用 `hf-mirror.com` 时**不会发送 HF Token**（`auth_headers()` 只对 `huggingface.co` 官方域名附带 `Authorization`）。
- 本仓库**不打包 ComfyUI、WanGP、任何模型权重**，也**不预下载大模型**；模型清单见 `REPORT.md` 和界面「模型中心 → 模型下载清单」。
- 本地 Git 仓库仅用于版本管理，**未公开推送**。

## 🧩 架构

- **后端**：Python **FastAPI**（`app/server.py`），静态前端零构建（`app/static/`，原生 HTML/CSS/JS）。
- **窗口壳**：**pywebview**（`app/desktop.py`），没装时自动回退系统浏览器。关闭窗口时只回收工作台自己拉起的子进程。
- **ComfyUI**：作为独立子进程启动，通过官方 HTTP/WebSocket API 调度（`/prompt`、`/history/{id}`、`/view`、`/upload/image`、`/free`、`/interrupt`、`/queue`、`/system_stats`、`/object_info`、`/ws`）。
- **WanGP**：作为独立 CLI 子进程按任务运行（`wgp.py --process settings.json --output-dir <dir>`），不嵌入其网页。

```
app/
├── config.py / security.py       配置（本机密钥打码）+ 密钥脱敏/密码/令牌
├── error_translator.py           英文报错 → 中文原因+建议
├── vram.py / processes.py        GPU 查询 + 子进程管理/日志/状态灯
├── comfy_client.py / wangp_client.py  两个工具的客户端
├── gpu_mutex.py / oom_retry.py  显存互斥 + OOM 3 级降参重试
├── templates.py / workflows.py  5 大模板 + ComfyUI 工作流构造
├── jobs.py                      任务编排（生图/生视频）
├── prompt_tools.py / metadata.py  提示词/提示词库/角色卡 + 拖图复刻
├── downloader.py / model_center.py  下载器（续传/校验/拦截 pickle）+ 模型中心
├── preferences.py / gallery.py  偏好记忆 + 成品画廊
├── night_queue.py / lan_remote.py  夜间队列 + 局域网手机遥控
├── doctor.py                    环境医生（仅标准库）
├── media_tools.py               ffmpeg/ffprobe 探测与媒体信息解析（v3）
├── audio_pipeline.py            有声成片：TTS 注册表 / BGM 适配器 / 精对齐字幕 / loudnorm 合成（v3）
├── grid_matrix.py               参数矩阵：笛卡尔积 / 上限 / 断点续跑 / 离线对比页（v3）
├── video_post.py                视频后处理：9 种 ffmpeg 操作 + 独立队列（v3）
├── mask_tools.py                画布蒙版（Pillow/NumPy）+ rembg / SAM3 探测（v3）
├── setup_wizard.py              首次启动向导（体检 → 备份 → 写配置，v3）
├── server.py / desktop.py       FastAPI + 桌面窗口
└── static/                      前端（index.html / style.css / app.js）
scripts/
├── tts_qwen3.py                 Qwen3-TTS 子进程助手（在 qwen-tts 环境里跑，v3）
├── tts_kokoro.py                Kokoro-82M CPU 配音助手（v3）
├── music_acestep.py             ACE-Step 1.5 配乐助手（v3）
├── package_release.py           确定性打包 + SHA256SUMS（v3）
└── run_dev.py                   开发入口
packaging/                       PyInstaller onedir 免环境包（未在 Windows 实测，v3）
.github/workflows/               ci.yml + release.yml（v3）
installer/
├── install_core.py              安装核心（仅标准库）
├── detect_env.py                检测报告生成
├── 安装_低显存AI工作台.bat / .ps1
└── 检测_环境与模型.bat / .ps1
```

## 🧪 开发与测试

```bash
pip install -r requirements.txt
pytest
python scripts/run_dev.py --port 8765     # 开发模式（浏览器打开 http://127.0.0.1:8765/）
```

测试覆盖：Mock ComfyUI HTTP/WS、假 WanGP CLI（真子进程）、OOM 3 次重试、显存互斥（含第三类 `audio` 任务）、PNG/A1111/Civitai 元数据解析、pickle 拦截、断点续传/空间检查/SHA256、夜间队列续跑、偏好记忆、API Key 脱敏、局域网鉴权、环境医生、前端 JS 语法（`node --check`）、bat/ps1 编码与换行检查；**v3 新增**：真实 ffmpeg 9.0 的有声成片（配音对齐/静音检测/SRT/loudnorm/ebur128）、9 种后处理操作、参数矩阵（上限/续跑/失败跳过/离线对比页零外链）、画布蒙版与 rembg 命令约束、GGUF/Z-Image 工作流结构、节点预检与中文安装指引、新接口、首次向导备份、CI/打包（确定性哈希 + 包内 SHA256SUMS）。

## ❓ 常见问题（FAQ）

- **启动报 `sm_120 is not compatible` / `no kernel image is available`**：ComfyUI 的 PyTorch 太旧。升级到 ≥2.7.0 + cu128（或 cu130 + 驱动 ≥580）。用 `检测_环境与模型.bat` 看 `arch_list` 是否包含 `sm_120`。
- **爆显存怎么办？** 工作台会自动重试 3 次并写明每次改了什么；仍失败就再降分辨率/时长，或换更小的量化模型。
- **ComfyUI 是我自己开的，工作台会关掉它吗？** 不会。工作台只回收自己拉起的子进程；外部 ComfyUI 只会被调用 `/free` 释放显存。
- **为什么 `--lowvram` 没效果？** ComfyUI v0.16+ 开启动态显存（NVIDIA + PyTorch ≥2.8 + comfy-aimdo）时 `--lowvram` 是空操作，`--novram/--highvram/--gpu-only/--cpu` 还会悄悄关掉动态显存导致更易 OOM。工作台改用 `--reserve-vram` 预留显存（旧版才回退 `--lowvram`）。
- **手机上怎么用？** 设置 → 手机遥控 → 开启，会生成强密码与局域网地址/二维码；只在家里的 Wi-Fi 有效，不做公网映射。
- **Civitai 搜不到？** 国内无可靠官方镜像：在设置里填自己的代理和 API Key（只存本机）。替代站：LiblibAI / ModelScope / TusiArt。
- **升级 ComfyUI / WanGP 安全吗？** 工作台不自动更新；在环境医生里点「更新」前会记录当前 git commit 作为回滚点并备份配置文件。

## 🙏 致谢与第三方许可

- **WanGP (Wan2GP)** — https://github.com/deepbeepmeep/WanGP ，遵循 **WanGP Community License 2.0**。本工作台在界面与文档中明确声明使用了 WanGP；不打包、不嵌入其网页，也不出售 WanGP 本身或提供付费 WanGP SaaS/API。
- **ComfyUI** — https://github.com/comfyanonymous/ComfyUI ，GPL-3.0（仅通过官方 API 调用，不打包）。
- **FLUX.2 [klein] 4B** — Black Forest Labs，Apache-2.0（9B 为非商用 FLUX NCL）。
- **Stable Diffusion XL / Animagine XL 4.0** — CreativeML OpenRAIL++-M / Fair AI Public License 1.0-SD。
- **RealESRGAN** — BSD-3-Clause；**4x-UltraSharp** — CC BY-NC-SA 4.0（非商用，不设为默认）。
- **MiniMax H3** — MiniMax H3 Community License Agreement（注意地域条款差异）。

完整清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 📸 截图

> 截图占位（本机首次运行后补充）：
> - `docs/screenshot-image.png` 生图页
> - `docs/screenshot-video.png` 生视频页
> - `docs/screenshot-launcher.png` 工作台 / 日志翻译
> - `docs/screenshot-doctor.png` 环境医生

## 📄 License

本工作台原创代码采用 [MIT License](LICENSE)。

---

## English Overview

**LowVRAM AI Studio** is a Chinese-first, local AI image/video generation workbench for 8 GB VRAM Windows laptops (RTX 5070 Laptop, Blackwell sm_120). It orchestrates your existing **ComfyUI** (HTTP/WebSocket API) and **WanGP** (headless CLI subprocess, never embedding its web UI) as separate processes, with a FastAPI backend, a zero-build HTML/JS frontend and a pywebview shell.

Highlights: 5 low-VRAM style presets, OOM auto-retry (3-step parameter ladder with visible change log), VRAM mutual exclusion between image and video jobs, 8 GB model rating, resumable model downloads with SHA-256 verification and pickle-file interception, metadata-based prompt/style replication, prompt library, gallery, night queue, LAN-only phone remote (off by default), and an environment doctor that checks the `sm_120` PyTorch kernel, pagefile, long paths, path hygiene and more.

**Not included**: ComfyUI, WanGP, or any model weights. **Status**: backend logic is unit-tested against mocks; real Windows/GPU/ComfyUI/WanGP paths are **unverified until tested on your machine** (all marked「未验证，等本机实测」). This project uses **WanGP** (WanGP Community License 2.0) and discloses it in both the UI and documentation. License: MIT.
