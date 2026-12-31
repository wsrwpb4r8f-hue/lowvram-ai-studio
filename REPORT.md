# 低显存 AI 工作台（lowvram-ai-studio）— 交付报告（v4.3.2）

> 版本：**v4.3.2 正式发布（2026-12-31，tag `v4.3.2`）** ← 基线 v4.3.1
> 本版：修复「🧰 创作工具 → 提示词库与收藏」在全新安装下为空的问题——32 张内置提示词卡片（生图 8 / 运镜 10［填入生视频提示词框］/ 漫剧 7 / 声音对白 5 / 秘籍 2）真正内置进「提示词库与收藏」并随工具页签打开即加载，新增卡片收藏持久化（`library.json` 的 `card_favorites`，不复制不删除内置卡）；其余同 v4.3.1，仍保留 `QWEN3_TTS_17B_CUSTOMVOICE: pending_real_device_test`。
> 发行包：由 Release 工作流构建 `lowvram-ai-studio-v4.3.2.zip` + `SHA256SUMS.txt`（不改旧 v4.3.1 等 zip）

---

## v4.3.2 摘要（本次）

1. **根因**：32 张提示词卡片区原先放在「⚡ 一键模板」页、只在打开该页签时加载；「🧰 创作工具 → 提示词库与收藏」只读 `library.json` 里用户手动保存的提示词，全新安装为空。
2. **卡片搬进「创作工具 → 提示词库与收藏」**：`app/static/index.html` 把 `#pcCatTabs` / `#pcQuery` / `#pcCount` / `#pcGrid` 移到创作工具页顶部，打开工具页签即加载；「⚡ 一键模板」页保留跳转按钮 `#btnOpenPromptLib`。分类口径不变：生图 8 / 运镜 10（填入生视频提示词框 `vidPrompt`）/ 漫剧 7 / 声音对白 5 / 秘籍 2。
3. **后端新接口**：`app/prompt_tools.py` 的 `LibraryStore` 新增 `card_favorites` / `is_card_favorite` / `toggle_card_favorite` / `list_builtin_cards`；`app/server.py` 新增 `GET /api/library/cards`（`cat` / `q` / `favorite` 筛选，空数据目录也返回 32 张）、`GET /api/library/cards/{card_id}`、`POST /api/library/cards/{card_id}/favorite`（收藏 / 取消收藏）。卡片本体永远来自只读 `app/prompt_cards.py`；`library.json` 只存收藏 id，加载时去重、过滤已失效 id，坏 JSON 不崩；沿用现有 LAN 鉴权。
4. **前端**：`app/static/app.js` 新增 `⭐ 收藏` 筛选（`PC_FAV_CAT`）、每张卡的「☆ 收藏 / ⭐ 已收藏」按钮与 `togglePcFavorite()`；`loadPromptCards()` 优先读 `/api/library/cards`（失败回退 `/api/v2/prompt-cards`）；空提示词库文案改为引导使用上方 32 张内置卡。
5. **分类标签**：`app/prompt_cards.py` 的 `audio` 标签改为「声音对白」。
6. **测试**：`tests/test_v4_3_skeleton.py` 新增 3 个 pytest（空数据目录 32 张 + 字段 / `fill_target` 齐全 + 分类 / 搜索 / 只看收藏 + LAN 401；收藏 / 取消收藏持久化且不丢内置卡、不动用户提示词；残缺 / 坏 JSON 兜底）+ 前端接线断言；版本断言升 4.3.2。
7. **保留未变**：`QWEN3_TTS_17B_CUSTOMVOICE: pending_real_device_test` 诚实标注保留；未改 `.github/workflows/`。
8. **测试**：`python -m pytest -q` 本地 **437 passed**；`node --check app/static/app.js` 通过；`scripts/package_release.py --verify-only` ok（version 4.3.2）。

---

## v4.3.1 摘要（存档）

1. **外部 Kokoro 独立 venv 自动探测**：`app/audio_pipeline.py` 新增只读 `detect_kokoro_environment(config)`（绝不 import torch / kokoro）：优先级 **环境变量**（`LOWVRAM_KOKORO_PYTHON`/`KOKORO_PYTHON`、`LOWVRAM_KOKORO_VENV`/`KOKORO_VENV`）→ **显式配置** `audio.kokoro.python` / `audio.kokoro.venv` → `app/v43_presets.py` 记录的 `E:\muse\kokoro-venv` → 工作台主 venv；先看 site-packages 里是否有 kokoro 包（不执行代码），再用 `importlib.util.find_spec` 轻量探测（5s 超时）；返回 `source`（`external_venv` / `main_venv`）、`python`、`venv_path`、`kokoro_model_dir`、`origin`。
2. **模型目录自动探测**：`_detect_kokoro_model_dir`：环境变量 `LOWVRAM_KOKORO_MODEL_DIR`/`KOKORO_MODEL_DIR` → 配置 `audio.kokoro.model_dir` → 预设 `E:\muse\kokoro-model` → venv 同级 `kokoro-model`。
3. **向导 / 体检如实区分配音与配乐**：`app/setup_wizard.py` 配音与配乐分开报告（如「配音后端 Kokoro 已检测到（独立环境：…；模型目录：…）；配乐后端未检测到」），不再因为只有 Kokoro 就误报「一个都没装」；`app/server.py` `/api/v2/setup/check` 同步传入 `music_status`。
4. **`synthesize()` 复用探测到的 python**：Kokoro 合成直接用探测结果里的 python（回退 `audio.kokoro.python`）。
5. **配置与前端**：`config.DEFAULT_CONFIG.audio.kokoro` 新增 `venv`、`model_dir` 字段；前端语音设置新增对应两行；`app/v43_presets.py` 导出 `KOKORO_V1_1_ZH_VENV` / `KOKORO_V1_1_ZH_MODEL_DIR` 常量。
6. **真机验证**：2026-12-31 在 RTX 5070 Laptop 8GB 真机环境跑体检 → `ok=9, warn=0, fail=0`，正确识别独立环境 `E:\muse\kokoro-venv`。
7. **保留未变**：`QWEN3_TTS_17B_CUSTOMVOICE: pending_real_device_test` 诚实标注保留。
8. **测试**：`python -m pytest -q` 本地 **434 passed**；`node --check app/static/app.js` 通过；`scripts/package_release.py --verify-only` ok（version 4.3.1）；未改 `.github/workflows/*.yml`。

---

## v4.3.0 摘要（存档）

1. **清除 SDXL 默认引用**：`app/templates.py` 的二次元 / 国风模板改用 FLUX.2/3 Klein（`flux2_klein_4b`）、所有默认模板 `fallback_model_keys` 清空；`app/model_center.py` 默认下载推荐清单移除 `sdxl_base` / `animagine_xl_4`；前端生图引擎下拉移除 SDXL。`MODEL_FACTS["sdxl_base"]` / `animagine_xl_4` / `sdxl_checkpoint` 保留 `legacy_compat` 兼容读取，不报错但不再默认推荐。
2. **32 张全链路提示词卡片**：新增只读模块 `app/prompt_cards.py`（生图 8 / 运镜 10 / 漫剧 7 / 声音 5 / 秘籍 2，原文照搬 `mini-apps/ai-prompt-deck/index.html`），每张带 `fill_target`；新增只读路由 `GET /api/v2/prompt-cards`（支持 `cat` / `q`）与 `GET /api/v2/prompt-cards/{card_id}`，沿用现有 LAN 鉴权；前端「⚡ 一键模板」页新增卡片区，可一键填入生图 / 生视频 / 成片剧本 / 配音语气 / BGM 提示词框。
3. **Qwen-Image-Edit-2511 改图模板**：新增 `app/v43_presets.py` 预设与 `workflows.build_qwen_image_edit_2511`。文件口径：`ComfyUI/models/unet/qwen-image-edit-2511-Q4_K_M.gguf`（12.84GB，UnetLoaderGGUF）+ `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors`（9.38GB，可换 nvfp4 6.11GB）+ `vae/qwen_image_vae.safetensors`（0.25GB）。节点链：`ModelSamplingAuraFlow(shift=3.1)` → `CFGNorm(strength=1)`；`CLIPLoader(type="qwen_image")`；`ImageScaleToTotalPixels(lanczos, 1MP)`；正/负 `TextEncodeQwenImageEditPlus`（最多 image1/2/3）都过 `FluxKontextMultiReferenceLatentMethod(index_timestep_zero)`；原版 20–40 步（默认 20，标 `verified_real_device`）/ CFG 3~4（默认 4.0，越界抛错）/ euler+simple。**2026-12-31 真机跑通（#226，`verified_real_device`）**：1024×1024、20 步、CFG 4、euler/simple、shift=3.1、CFGNorm=1、seed 42、lowvram，正常 GPU VAE decode 无崩溃，`Prompt executed in 313.74s`、显存峰值约 7.6GB，输出 1,551,334 B；⚠️ 单张约 5 分钟、显存峰值约 7.6GB，运行时避免同开 WanGP / 游戏。
4. **SeedVR2 3B 原生放大 + RIFE v4.26**：`workflows.build_seedvr2_upscale`（ComfyUI ≥ v0.28 原生节点 SeedVR2Preprocess / SeedVR2Conditioning / SeedVR2TemporalChunk / SeedVR2TemporalMerge / SeedVR2PostProcessing）：主模 `seedvr2_3b_int8_convrot.safetensors`（真机 3,458,259,704 bytes，备选 nvfp4 2.00GB）+ `seedvr2_ema_vae_fp16.safetensors`（真机 501,324,814 bytes）；KSampler 1 步 / CFG=1；VAE Encode/Decode (Tiled) tile_size=512、overlap=128；Split auto，手动 `frames_per_chunk` 校验 4n+1；`color_correction_method` 强制默认 `lab`（可选 wavelet，传 none 直接报错）。`RIFE_V4_26` 记录 `rife4.26.pkl`（24,636,301 bytes）与 SHA-256 `45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f`（真机完整核验），提供只读 `verify_rife_file()` / `verify_seedvr2_file()`。**2026-12-31 真机转正（`verified_real_device`，#241）**：SeedVR2 3B 2× 放大输入 `test_combat_w06.mp4` 第 50 帧 832×480（lanczos 预放大 x2）→ 1664×960（`E:\成品\seedvr2_test_2x.png`，2,280,908 B），冷跑（含模型加载）12.1s / 稳态 3.1s/帧（107 帧约 5.5 分钟）/ 显存峰值 5876 MiB，`--lowvram`、seed=42；比 lanczos x2 明显锐利、背景呈绘画笔触，轻微红边过锐伪影；RIFE 24→48fps（832×480，107→213 帧，`E:\成品\rife_test_48fps.mp4`，2,183,351 B）耗时 12.2s / 显存峰值 2036 MiB；部署：`ComfyUI-Frame-Interpolation` 精简 `__init__.py` 只导入 RIFE（原备份 `__init__.py.orig`，未新装 pip 包）+ `rife4.26.pkl` 转 `ckpts/rife/rife426.pth`（去 `module.` 前缀、去 `teacher`/`caltime` 训练键，198→158 键，原文件未动）。
5. **Qwen3-TTS 1.7B-CustomVoice / Kokoro v1.1-zh 严格串行**：`app/config.py` 默认模型改 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`、`attn=sdpa`（`dtype=bfloat16`，免 Windows 编译 flash-attn）；`app/audio_pipeline.py` 内置 5 位原生中文音色（Vivian / Serena / Uncle_Fu / Dylan / Eric），标注只有 1.7B 支持 `instruct`（0.6B 忽略）；24kHz 单声道混音统一 `aresample=48000` + `loudnorm=I=-16:TP=-1.5:LRA=11`；语音任务走现有 `GpuMutex(audio)` 与生图/生视频严格串行。
6. **2026-12-30 真机实测回填（#105，`verified_real_device`）**：
   - **FastH3-Omni pruned 步数写死 8**：16 步实测 denoising 仍 `8/8`、中间帧与 8 步逐字节相同（固定 8 步蒸馏）→ 一键模板移除 `ocSteps` 输入（改为锁定提示 `ocStepsLocked`），成片页选中 `minimax_h3_fasth3_omni` 时 `sbSteps` 锁定 8，主生视频页同样锁定；后端 `build_settings` / `jobs._run_video` / `oneclick_templates` / `storyboard` 强制 8 并给出中文原因；OOM 降参梯子不再降步数（`steps_locked`）。
   - **BUNNY Pure 2D Anime 默认权重 0.6**（237.1s vs 0 权重 261.5s），**Combat 默认权重 0.6**（340.0s vs 0 权重 422.1s）；`v43_presets.VIDEO_LORA_DEFAULTS` / `default_video_lora_weight()` 写入定稿值。
   - **WanGP LoRA**：`minimax_h3` / `fasth3_omni` 默认目录 `loras/minimax_h3/`（放根目录真机报 missing），settings 字段名 `activated_loras` + `loras_multipliers`（不是 `loras`）；`jobs._run_video`、`storyboard`、`build_settings` 全链路对齐。
   - **纯英文缓存路径加强**：`TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH` 等统一兜底 `E:\lowvram-studio\cache\...`（启动脚本 + 安装器 + `subprocess_env` + 医生检查 `cache_env_ascii`）；真机：中文路径在 SSH 会话编码下让 WanGP 崩溃，`E:\muse\triton-cache` 正常。
   - **下载校验**：SeedVR2 3B 去 `split_files/` 前缀（旧路径 404），主模 3,458,259,704 bytes / 前缀 `c3dec8bc…a157`、VAE 501,324,814 bytes / 前缀 `20678548…2ca1`（完整哈希待补核）；RIFE v4.26 24,636,301 bytes / SHA-256 完全一致；模型中心清单新增 SeedVR2 3B 主模 + VAE 条目。
   - **2026-12-31 真机回填（#209 / #226 / #229，`verified_real_device`）**：
     - **Qwen-Image-Edit-2511 转正**：此前 `VAEDecode` 崩溃根因是 D 盘 16GB pagefile 未生效（注册表 `PagefileOnOsVolume=1`）；改为 `0` 重启生效（总虚拟内存 48.4GB）后正常 GPU VAE decode 跑通：1024×1024 / 20 步 / CFG 4 / euler+simple / shift=3.1 / CFGNorm=1 / seed 42 / lowvram，`Prompt executed in 313.74s`（约 5 分钟）、`status: success`、显存峰值约 7.6GB、`E:\成品\qwen_edit_pagefile_test_00001_.png`（1,551,334 B，雪山黄昏背景替换且保持人物主体）；默认步数改 20、默认 CFG 改 4.0；`runtime_warning` / gotchas 醒目提示：单张约 5 分钟、显存峰值 ~7.6GB，运行时避免同开 WanGP / 游戏；失败历史保留在 `real_device_history`。
     - **Kokoro v1.1-zh 转正**：`E:\muse\kokoro-venv`（Python 3.11）已装 `kokoro 0.9.4 + misaki[zh]` + 真 `jieba 0.42.1`（19,214,172 B，SHA-256 与 PyPI 一致）及模型 312.1MB；中文样音 `E:\成品\kokoro_sample_20261231.wav`（音色 `zf_001`，4.9s，235,244 B，CUDA 总耗时 29.5s）；`installed=true` / `tested=true`。
     - **flux3 步数定版**：`build_flux2_txt2img`（flux3-image-klein-int8-convrot + qwen3vl_4b_int8 CLIP type=flux3 + flux2-vae，1024×1024，seed 42）8/16/24 步各 2 轮：稳态 4.2s / 8.1s / 12.1s（约 0.5s/步线性），双轮 sha256 一致、三组哈希互不相同 → 步数真生效；8 步已干净完整、16 步细节略收敛、24 步无可见增益（8–16 步饱和）→ 默认保持 16 步（约 8s）、8 步作快速档（约 4s）、不推荐 24 步作默认；`PENDING_PRESETS` 清空，`FLUX3_STEPS_REAL_DEVICE` 进 `VERIFIED_PRESETS`，默认生图模板 `preset_status` 转 `verified_real_device`。
   - **仅剩 `pending_real_device_test`**（诚实保留，不写假数据）：Qwen3-TTS 1.7B-CustomVoice 真机权重推理与串行切换时序（#238 口径：Kokoro v1.1-zh 已是正式中文配音路线，不阻塞 v4.3.0，Release 说明里如实写清未实测）。~~SeedVR2 3B 放大~~、~~RIFE v4.26 24→48 补帧~~ 已于 #241 转正 `verified_real_device`。
7. **新路由**：`GET /api/v2/prompt-cards`、`GET /api/v2/prompt-cards/{card_id}`、`GET /api/v2/v43/presets`；`POST /api/v2/workflows/preview` 新增 `qwen_image_edit_2511` / `seedvr2_3b` 引擎。
8. **测试**：`tests/test_v4_3_skeleton.py`（原 17 条 + 真机回填回归：下载常量/哈希前缀、Qwen/Kokoro/flux3 真机转正、纯英文缓存环境、WanGP LoRA 子目录与 `activated_loras`、视频任务锁 8 步 + LoRA 传参）；完整 pytest **429 passed** 与 `node --check app/static/app.js` 通过；版本 4.3.0，未改 `.github/workflows/*.yml`，未动任何旧版 zip 与 `/workspace/agentdeck`。

---

## v4.2.0 新增摘要（存档）

1. **新模块 `app/oneclick_templates.py`**：
   - 运镜模板 8 个（缓慢推近 / 电影拉远 / 左右摇移 / 360° 环绕 / 俯拍升起 / 一镜到底跟拍 / 希区柯克变焦 / 微手持呼吸感）：每个含 `id` / `name` / `description` / `motion_prompt_en` / `motion_prompt_zh` / `recommended_duration_s` / `recommended_steps=8` / `recommended_resolution=832x480` / `default_intensity` / `intensity_modifiers`（subtle / medium / strong，中英文）。
   - 首帧图安全校验：上传 base64（magic 校验 + 25MB 上限）或目录内路径（解析符号链接后必须落在成品/数据/临时目录内，拒绝 `..` 穿越与越界路径 → HTTP 403）。
   - `build_camera_move_payload()` 组装现有生视频任务 payload：`mode=i2v`、`model_type=minimax_h3_fasth3_omni`、`video_prompt_type="I"`、`profile="4"`、`steps=8`、`resolution=832x480`、`settings_preview`（由 `wangp_client.build_settings` 生成，含 `image_refs`）与 Ref2VA 六段式提示词；交给现有 `jobs.submit_video`（不绕过 GpuMutex / is_ref2va / OOM 重试）。
   - 漫剧模板 4 个（都市反转 / 国风仙侠 / 校园甜宠 / 悬疑惊悚，3–4 镜，9:16）：风格锁 + 角色锁前缀、镜头景别与动作、台词节拍、每镜运镜卡配对（引用上面 preset id）、推荐 BGM 情绪与字幕样式建议；`expand_comic_preset()` 展开成现有 `storyboard.py` 工程结构。
2. **`app/server.py` 新路由**：`GET /api/v2/oneclick/camera-presets`、`GET /api/v2/oneclick/comic-presets`、`POST /api/v2/oneclick/camera-move/build`、`POST /api/v2/oneclick/camera-move/launch`、`POST /api/v2/oneclick/comic-storyboard/build`、`POST /api/v2/oneclick/comic-storyboard/launch`（只有 `start=true` 才启动现有成片 pipeline；非回环未带令牌一律 401）。
3. **`app/static/`**：新增「⚡ 一键模板」页（8 张运镜卡 + 首帧上传/路径 + 强度/时长/分辨率/步数/种子 + 「👀 只看参数与提示词」/「🎬 一键出片」；4 张漫剧卡 + 梗概/角色/镜头数 + 「🎞️ 一键生成漫剧分镜」/「📂 在成片里打开」+ 明确勾选框才立即开跑）。
4. **小修补**：`storyboard.build_video_prompt` 用 `is_ref2va_model()` 识别 `fasth3_omni`，并优先用镜头上的 `camera_motion_en`；StoryboardRunner 的 Ref2VA 角色参考图判定同步用 `is_ref2va_model()`；成片页视频模型下拉补上 `minimax_h3_fasth3_omni`。
5. **测试**：新增 `tests/test_v4_2_oneclick.py`；全套 pytest + `node --check app/static/app.js` 通过；版本号 4.2.0（`__init__.py` / `config.py` / `index.html` / spec / README / REPORT）。
6. **诚实说明**：运镜模板靠结构化提示词 + `image_refs` 引导镜头运动；真正的骨架/光流 V2V 动作迁移需要额外 V2V 权重，本仓库不打包不下载；真实 GPU 路径未在沙盒实测。

---

## v4.1.0 真机修复摘要（存档）

1. **安装器深度合并 & `.bak`**：已有 `config.local.json` 不覆盖，先备份（`备份/config.local.json.<ts>.bak` + `config.local.json.bak`），默认配置为底深度合并只补缺失键；保留 `comfyui.python`/`wangp.python`/`model_files`/`video`/`paths.*`；新装 `models_root` 优先探测 `<ComfyUI>/models`。
2. **`_resolve_python` 严格失败**：显式 `comfyui.python`/`wangp.python` 缺失或缺 `yaml`(ComfyUI)/`torch`(WanGP) 时直接报错点名路径与模块，不再静默回退工作台 venv；补全 `../python_embeded`、`env_venv` 探测。
3. **`CLIPLoader.type` 跟模型家族**：`flux3`/`qwen3vl` → `flux3`，`flux2`/klein 4B → `flux2`；`flux3` Klein 默认 `steps=16`（可手动改/偏好优先）。
4. **`is_ref2va`**：匹配 `ref2va`/`fasth3_omni`/`fasth3`/`omni`（大小写不敏感），首帧/参考图写 `image_refs` + `video_prompt_type="I"`。
5. **`video.profile` 生效**：`resolve_video_feature_plan` 回退读 `config.video.profile`，未设置默认 `4`。
6. **纯 ASCII 缓存/临时路径**：`subprocess_env`、安装器 `build_env_map`/`write_config`、启动脚本把中文缓存路径派生成 `E:\\lowvram-studio\\cache` / `temp`，修复 triton `UnicodeDecodeError`。
7. **WanGP 版本探测**：优先 `wgp.py` 的 `WanGP_version` 常量，其次 README 全文取最高版本（不截前 4000 字、不回退过时 CHANGELOG）。
8. **job error 日志尾巴**：保留最后 40 行（≤4000 字符）真实 traceback，过滤 nanobind refleaks 页脚噪音。

---

## v4.0.0 交付摘要（存档）

用户原话：「行，再检查检查，再深入，看看还有什么新想法，可以的话就加上，另外再检查再完善跑个4.0」，并再次叮嘱「记住质量」「不是半成品，不半成品，要高质」。

### 一、审计修复的真实 Bug（26 条 + CI YAML 语法 bug 1 条，详见 `AUDIT_V4.md`，每条配回归测试）
取消生视频被标成 failed、显存互斥无引用计数 + 提前失败任务误释放别人的锁、`make_scene` 景别优先级、非法 id 500/假成功、配音时间轴错位、无音轨源视频混音必挂、显式 BGM 路径越界、doctor 回滚路径穿越与 `git pull` 缺 cwd、`--disable-api-nodes` 弃用新口径、诊断包 POSIX 路径未脱敏、ComfyUI 子进程重复拉起、画廊 seed 文件名注入与 gif 口径不一致、矩阵 LoRA 轴被字符串化与断点残留、后处理队列默认输出越界/参数异常 500、post/audio/produce/mask 多个接口路径越界、HF 仓库名/下载 URL 校验、LoRA 强度非数字 500、导出头注入、ComfyClient `/api` 前缀（v0.50.0）自动回退、前端未捕获 Promise + 成片保存重复新建工程、spec hiddenimports 不全、workflow YAML 未真解析。

### 二、v4.0.0 新功能（全部真实现 + 测试）
| 模块 | 作用 |
| --- | --- |
| `app/projects.py`（新） | 多项目工作区：按项目隔离参考图路径 / 角色卡 / 提示词模板 / 通配符变量 / 成片工程引用 / 画廊标签·星级·备注；新建/切换/归档/删元数据/导出摘要；不动用户原有成品文件 |
| `app/wildcards.py`（新） | 通配符 & 动态组合引擎：`{a|b|c}` 随机（种子可复现）/顺序/笛卡尔（硬上限）、`.txt` 本地词库、变量 `{角色}`/`{风格}`、未知标记保留；打通生图/生视频/矩阵/成片 |
| `app/gallery.py`（升级） | 标签 / 1–5 星 / 备注；关键词·模型·模板·日期·收藏·仅图/仅视频·标签·最低星级组合检索 + 排序 + 分页；**前后对比滑块**（纯 CSS/JS，拖动或键盘 ←→）用于 A/B、任选两图、原图↔放大图 |
| `app/backup_center.py`（新） | 备份/恢复中心：默认脱敏（密钥清空并列出）、含密钥需二次确认、manifest + 逐文件 SHA-256、恢复前校验 + 路径穿越/符号链接/白名单/zip 炸弹拦截 + 自动回滚点、脱敏备份恢复不清空当前密钥 |
| `app/static/*` | 顶栏项目下拉 + 命令面板（Ctrl+K/⌘K，/free /vram /comfy /mode /project /gallery /lora /template）；「📁 项目」页；画廊多维筛选+分页+标注编辑+对比滑块；生图/视频/成片/矩阵通配符模式与预览；创作工具词库管理；设置页备份中心卡片 |
| `app/server.py` | v4 新路由（projects / wildcards / backup）+ 画廊检索与标注 + 统一媒体路径白名单 `_require_media_path` |
| `tests/test_v4_*.py`（新 6 个文件） | 审计回归 23 条 + 通配符 17 + 项目 6 + 画廊 8 + 备份 8 + 前端/CI/静态 9 = 71 条 |

### 三、测试结果（本次沙盒）
- `python3 -m pytest -q` → **369 passed**（旧 298 条全部保留通过 + v4 新增 71 条）。
- `node --check app/static/app.js` 通过；前端↔后端 `/api` 路由对齐检查通过（60+ 字面量全部存在）。
- `.github/workflows/*.yml` 真实 `yaml.safe_load` 通过；`.bat` 无 BOM/UTF-8/全 CRLF/`chcp 65001`/零删除；`.ps1` 带 BOM/全 CRLF/零删除。
- 确定性打包双次 SHA-256 一致；解压到全新空目录复跑全套 pytest 全绿 + `sha256sum -c SHA256SUMS.txt` 全 OK。

### 四、未验证边界
所有 Windows / RTX 5070 8GB / 真实 ComfyUI / WanGP / TTS / ACE-Step 权重 / PyInstaller 路径未实测；ComfyUI v0.50.0 `/api` 前缀行为来自官方 changelog + Mock 传输层测试，不等同真机联调。

---

## v3.0.0 交付摘要（存档）

用户原话：「行，再深入再出个 3.0」，并两次强调「记住质量」「不是半成品，不半成品，要高质」。本轮按 `plan.md` 全量落地：**有声成片**、**参数矩阵**、**视频后处理**、**GGUF/Z-Image 工作流 + 抠图**、**双模式 + 向导 + 本地性能统计 + CI/Release**。

### 新增/改动文件
| 文件 | 作用 |
| --- | --- |
| `RESEARCH_V3.md`（新） | 第四轮调研：Qwen3-TTS 模型表/显存/CLI、Kokoro/Piper/Edge 对比、ACE-Step 1.5 分档与 API、SAM3/SAM2/rembg 许可与接口、SeedVR2/RIFE 原生节点、ComfyUI-GGUF 节点源码、Z-Image Turbo 官方模板参数、PyInstaller/Nuitka/embedded Python 坑、GitHub Release 校验与 attestation 规范 |
| `app/audio_pipeline.py`（新） | `AudioRegistry`（Qwen3-TTS / Kokoro / 外部命令 + ACE-Step / 本地库，全部独立子进程）+ `AudioPipeline`（逐镜配音 → ffprobe 实测 → `adelay` 对齐整轨 → 实测时长 SRT → `loudnorm` 混音 → 一站式 produce）；严格 `gpu_mutex.acquire("audio")`；未装后端诚实降级 |
| `app/media_tools.py`（新） | ffmpeg/ffprobe 查找、`probe_media`（时长/音轨/分辨率/帧率/静态图）、`measure_loudness`（ebur128 解析） |
| `app/grid_matrix.py`（新） | 笛卡尔积 + 单维/总量双重上限（超限明确报错）+ 断点续跑 + 失败跳过 + 确定性离线对比页（图片内嵌、维度筛选、点击放大、参数 JSON） |
| `app/video_post.py`（新） | 9 种 ffmpeg 操作（trim/scale/fps/interpolate/loudnorm/watermark_text/watermark_image/extract_frame/gif）+ `VideoPostQueue`（续跑/失败跳过/停止/清理）+ 输出根目录约束 |
| `app/mask_tools.py`（新） | 纯 Pillow+NumPy 蒙版操作与抠图；rembg 强制 `u2net`/`isnet-general-use`；SAM3 原生节点探测与许可说明 |
| `app/setup_wizard.py`（新） | 首次启动向导：9 项只读体检、写配置前自动备份、只改提交字段 |
| `app/workflows.py` | 新增 `build_flux2_gguf_txt2img`（`UnetLoaderGGUF` + `CLIPLoaderGGUF`/`CLIPLoader`）、`build_zimage_turbo_txt2img`（AuraFlow shift / lumina2 / EmptySD3 / 8步 CFG1 res_multistep）；`workflow_model_refs` 支持 GGUF |
| `app/jobs.py` | 支持 `engine_override`（flux2_klein / flux2_gguf / zimage_turbo / sdxl）；`ComfyFacade.has_node`/`capabilities`；缺节点时**中文安装步骤 + 停止提交**；GGUF/Z-Image 模型文件解析与蒸馏参数夹取 |
| `app/gpu_mutex.py` | 新增第三类任务 `audio`：image/video ↔ audio 双向释放（`/free` ComfyUI、停 WanGP）并等空闲显存；原 image/video 逻辑与提示文案不变 |
| `app/storyboard.py` | `build_concat_command`/`assemble` 支持 `voice_path` + `loudnorm`（BGM/配音/原声三路 amix）；工程 `output.voice_path` 自动带入 |
| `app/preferences.py` | `record_run` 增 `success/oom/vram_peak_mb`；新增 `stats_overview()`（无数据写「暂无实测记录，不估算」） |
| `app/config.py` | 版本 3.0.0；新增 `audio`/`matting`/`grid`/`post`/`ui`/`setup` 配置段与 GGUF/Z-Image 模型文件名、`paths.ffprobe`；**修复 v2 隐患**：`HF_ENDPOINT` 是 URL，不再拿去 `mkdir`（否则会在仓库里生成 `https:/hf-mirror.com` 垃圾目录） |
| `app/server.py` | 新增配音/配乐/合成、矩阵、后处理、抠图、能力探测、工作流预览、向导、界面模式、本机统计、媒体文件读取等 ~25 个 `/api/v2/*` 端点 |
| `app/static/index.html` / `app.js` / `style.css` | 新页签「🔊 配音配乐」「🔬 参数矩阵」「🎛 视频后处理」；右上角模式切换与向导；成片页配音入口；工具页抠图卡；工作台页性能历史；生图高级区引擎选择 |
| `scripts/tts_qwen3.py` / `tts_kokoro.py` / `music_acestep.py`（新） | 三个真实子进程助手，按官方 API 编写；版本不符会明确报错，不返回假音频 |
| `scripts/package_release.py`（新） | 确定性打包（排序 + 固定时间戳）+ 包内/包外 `SHA256SUMS.txt` + 干净性检查 |
| `.github/workflows/ci.yml` / `release.yml`（新） | 全套检查 + 打包 + 解压复跑 + 校验；tag 发布门控；可选 attestation / Windows PyInstaller |
| `packaging/lowvram_studio.spec` / `launcher.py`（新） | PyInstaller onedir 规格（uvicorn/pywebview/pythonnet/clr_loader 已知坑全收；**未在 Windows 实测**） |
| 测试 7 个新文件 + 2 个旧文件更新 | 新增 88 条（详见下） |

### 测试结果（本次沙盒）
- `python3 -m pytest` → **298 passed**（v2 的 210 条全部保留通过 + v3 新增 88 条）。
- `node --check app/static/app.js` → 通过。
- 真实 ffmpeg 9.0 / ffprobe 9.0 实测：配音整轨对齐（用 `silencedetect` 验证某段配音真的从第 4.0 秒开始）、`.srt` 用**实测**时长、`loudnorm` 后用 `ebur128` 验证在 -16 LUFS 附近、9 种后处理操作全部出片并 ffprobe 校验（裁剪 2.0s、1080×1920 竖屏、30fps、插帧 48fps、水印、抽帧、GIF）、`produce` 一站式（配音 → 本地 BGM → 混音）。
- 打包：`scripts/package_release.py` 连跑两次 zip 的 SHA256 完全一致（确定性）；解压到独立目录复跑全套 pytest 全绿；包内 `SHA256SUMS.txt` 逐文件校验一致；包内无 `.git`、`__pycache__`、`config.local.json`、任何 `*.zip`、无 `https:` 残留目录；零密钥（`config.local.json` 从未入库）。
- 版本对齐：`app/__init__.py`、`config.VERSION`、前端徽标、诊断包 `app_version`、README/REPORT/THIRD_PARTY_NOTICES 全部 3.0.0。

### 未验证边界（一律标「未验证，等本机实测」，绝不编造）
1. **真实音频模型权重**未跑：Qwen3-TTS（0.6B/1.7B 的显存数字是社区实测，官方只说推荐 FlashAttention2）、Kokoro 中文音色与 `misaki[zh]` 组合、ACE-Step 1.5（6–8GB 档速度）、rembg 的 u2net/isnet 权重。沙盒里只验证了**注册表、显存互斥时序、子进程命令组装、ffprobe 实测、SRT 对齐、ffmpeg 混音/loudnorm、未安装时的诚实降级**，并用假 CLI 生成真实 wav 证明链路是通的。
2. **ComfyUI 侧**：`SAM3_Detect`、`FrameInterpolate`、`Pre-Process SeedVR2 Input`、`UnetLoaderGGUF`、`ModelSamplingAuraFlow` 只做了 `/object_info` 探测逻辑与工作流结构校验，**未在真实 ComfyUI 提交执行**；FLUX.2 klein GGUF 与 Z-Image NVFP4 在 8GB 上的实际可行性未知（官方只说 bf16 版 16GB 可跑）。
3. **Windows 专属分支**：磁盘类型 PowerShell 查询、PyInstaller onedir 构建、`.bat/.ps1` 实机双击——只做了静态/单元测试。
4. **GitHub Actions**：两个 workflow 只做静态检查（缩进、关键步骤、门控关系），**未在 GitHub 上真跑过**；Windows 构建 job 首次执行时可能需要调整。
5. WanGP / ComfyUI 与音频模型的**真实切换时序**（显存释放耗时）未实测；`gpu_mutex` 只保证「先释放再跑」的顺序，不保证释放一定在你机器上够快（超时会给出中文报错）。

### 铁律自查
- MIT 不变；零遥测；零 C 盘缓存污染（`subprocess_env()` 修掉了 URL 被当目录的 bug）；不自动下载任何权重（TTS/BGM/抠图模型只列清单与安装指引）；不删除/覆盖用户文件（后处理拒绝覆盖源文件、向导只写配置并先备份、LoRA 库只读）。
- 不改 `/workspace/agentdeck`；不覆盖 `lowvram-ai-studio-v0.1.0.zip` 与 `v2.0.0.zip`。
- 镜像域名绝不发送 HF Token（沿用 `auth_headers`）；诊断包不含任何密钥（v2 起已测，v3 保持）。

---

# 低显存 AI 工作台（lowvram-ai-studio）— 交付报告（v2.0.0，存档）


> 版本：**v2.0.0（2026-12-30）** ← 基线 v0.1.0（git `c472fbf`，见文末「v0.1.0 交付报告（存档）」）
> 第三轮深度调研：`RESEARCH_V2.md`（附真实 URL 与日期）
> 仓库位置：`/workspace/lowvram-ai-studio/`（本地 Git，未公开推送）；发行包：`/workspace/lowvram-ai-studio-v2.0.0.zip`

---

## v2.0.0 交付摘要（本次升级）

在 v0.1.0（138 测试全绿）之上，按用户选定范围 **① 成片流 + ② 离线反推 + ④ LoRA 视觉卡片 + ⑥ 联动 AgentDeck** 全量落地，并吃掉第三轮调研红利（WanGP v20+ 参数/版本门控、RTX 50 / NVMe 感知、`--normalvram` 移除、pip freeze 快照、下载预分配 + 装完冒烟、两张新模型卡片、实验性开关区）。

### 新增/改动文件
| 文件 | 作用 |
| --- | --- |
| `RESEARCH_V2.md` | 第三轮调研：H3 Ref2VA/FL2VA 六段式提示词、ffmpeg 合成、Qwen3-TTS/ACE-Step 可行性、WD14/Florence-2/Moondream 对比、safetensors 头/侧车/触发词/架构、WanGP v17→v24.10 时间线、CLI 实核参数、ComfyUI `--async-offload`/`--fast-disk`/`--normalvram`、FLUX.2 GGUF 与 Z-Image NVFP4、AgentDeck 0.3.0 源码接口 |
| `app/storyboard.py`（新） | 一句话→分镜→成片：规则拆镜（多行/单句/长段合并、景别/运镜/时长/种子）、Ref2VA 六段式 & FL2VA 提示词构造、工程存储/导出、`StoryboardRunner`（渐进出图→出视频、断点续跑、单镜重抽、调序、停止）、`FFmpegAssembler`（xfade/acrossfade/concat + amix BGM + subtitles 烧录；无 ffmpeg 降级为命令 + `.m3u` + `.srt`） |
| `app/reverse_prompt.py`（新） | 可插拔反推注册表：WD14 v3 ONNX（CPU 强制）/ Florence-2 ONNX（CPU，未验证路径带明确报错）/ 外部命令；未装权重→「未安装本地反推模型，已降级到图片元数据读取 / 近似反推」并附真实元数据结果；离线 `polish_prompt`；模型下载清单（hf-mirror，不预下载） |
| `app/lora_library.py`（新） | 只读扫描 LoRA 目录；safetensors 头解析（`__metadata__`/张量键）；触发词优先级 civitai.info → A1111 .json → `ss_activation_tags` → `ss_tag_frequency` → `modelspec.tags`；架构推断（SDXL/FLUX.2 klein/FLUX.1/Z-Image/SD 1.5/未知，含 Civitai baseModel 复核）；`.sha256` / 预览优先级；收藏/分类/权重只存数据目录；`validate_stack` 跨架构拦截 + 总强度提醒 |
| `app/agentdeck_bridge.py`（新） | 默认关闭；回环限定 + Bearer Token（`token_urlsafe(32)`，常量时间比较）+ 限流 + 队列上限；`/health` `/capabilities` `/images` `/v1/images/generations`（OpenAI 兼容同步）`/videos` `/videos/{task_id}` `/jobs/{id}` `/jobs/{id}/cancel` `/files/{job_id}/{filename}`（HMAC 签名 + 过期）；管理端 `/config` `/token` `/setup-card`（可复制接入卡）；data URL 校验防 SSRF、成品白名单 + 输出目录校验防穿越 |
| `app/wangp_features.py`（新） | WanGP 特性目录与最低版本（Profile 0→v18.21；Veda Sparse→v18.00；LightVAE→v18.19；Smart Inputs Chunker→v20.00；Extreme Chunker→v20.12；LiveVAE INT8→v24.10）；版本识别（读 README/CHANGELOG）；`resolve_video_feature_plan` 降级与建议卡；草稿/2× 细化参数 |
| `app/experimental.py`（新） | 实验性开关目录（Nunchaku FP4 / CacheDiT / SageAttention2），默认全关、只记录配置与风险 |
| `app/wangp_client.py` | `build_settings` 支持 `image_refs`（Ref2VA）与 `video_prompt_type`；`build_cli_args` / `run` 支持显式 `profile 0/4/4.5/5`（旧 `low_vram_level` 梯子保留） |
| `app/jobs.py` | 生视频接入特性规划/建议卡/草稿/细化/profile（OOM 时 4→4.5→5 升级）；生图接入 Multi-LoRA 校验与叠加 |
| `app/workflows.py` | `add_lora` 节点号避开固定节点（首个仍用 2 号兼容 v0.1）；新增 `add_lora_model_only` / `normalize_loras`；SDXL 多 `LoraLoader` 链、FLUX.2 多 `LoraLoaderModelOnly` 链 |
| `app/doctor.py` | 新检：模型盘存储类型（NVMe/SATA/HDD）、ComfyUI 启动参数体检（`--normalvram` 已移除→一键修复）、`--async-offload`/`--fast-disk` 建议、WanGP 版本与特性；更新前后 `pip freeze` 快照 + 关键包变动告警 + 回滚命令；诊断包 `app_version=2.0.0` 且永不含 Bridge Token |
| `app/model_center.py` / `app/downloader.py` | 新模型卡片：FLUX.2 klein 4B GGUF Q4_K_M（2.6GB，`gguf_unet`→`models/unet`，需 ComfyUI-GGUF）、Z-Image Turbo NVFP4（4.51GB，Blackwell）；`preallocate_file`（Linux fallocate KEEP_SIZE / Windows FileAllocationInfo）；下载完成自动 `smoke_test_file`（safetensors 完整性 / GGUF 魔数 / LoRA 架构） |
| `app/config.py` / `app/server.py` | 版本 2.0.0；新增配置段 `reverse`/`bridge`/`storyboard`/`experimental`、`paths.loras_dir`/`ffmpeg`、`video.profile`/`smart_inputs_chunker`；Bridge Token 打码与掩码回写保护；~30 个 `/api/v2/*` 端点；bridge 路由豁免局域网密码（自带鉴权） |
| `app/static/index.html` / `app.js` | 新页签「🎞️ 成片」「🧩 LoRA 库」；生视频高级参数；拖图复刻后端状态/清单/润色；设置页 AgentDeck 桥接（开关/Token/轮换/接入卡）与实验性开关；设置字段补 `loras_dir`/`ffmpeg`/反推目录 |
| `tests/test_storyboard.py` 等 5 个新测试文件 | 新增 72 条测试（详见下） |

### 测试结果（本次沙盒）
- `python3 -m pytest` → **210 passed**（旧 138 + 新 72；其中真实 ffmpeg 9.0 跑通 `xfade + acrossfade + amix BGM + subtitles 烧录` 并 ffprobe 校对时长）。
- `node --check app/static/app.js` → 通过。
- 新测试覆盖要点：拆镜规则（多行编号/单句/长段/上限合并/景别与台词提取）、Ref2VA 六段式与 FL2VA 锚定句、工程存储/导出/路径穿越、runner 成功/失败断点续跑/重抽换种子/调序不改种子/停止/Ref2VA 参考图注入、ffmpeg 命令结构（xfade offset/acrossfade/amix/volume/subtitles/硬切/过短自动退回）、降级无 ffmpeg、真实 ffmpeg 合成、Storyboard API 端到端；反推注册表未装降级+元数据、WD14 预处理 BGR/形状、标签 CSV 与阈值/角色过滤、假 onnxruntime 验证强制 CPU 与维度不配套报错、缺依赖报错、外部命令、润色、API；LoRA 头解析/触发词优先级/架构推断/只读扫描（目录文件与 mtime 零变化）/预览优先级/跨架构拦截/多 LoRA 节点链不冲突/JobManager 拦截与兼容/API；桥接默认关闭、Token 强度与打码与轮换、401/429/Retry-After、非回环 403（httpx ASGITransport 模拟 10.0.0.8）、OpenAI 同步生图、AgentDeck custom-rest 视频轮询、签名 URL 篡改/过期/越权文件/路径穿越、队列满与取消、接入卡 token 只在 with_token 时出现、诊断包不含 token；WanGP profile CLI、版本识别与门控降级、建议卡、草稿/细化、OOM profile 升级、视频任务透传；实验性默认关；医生新检/修复/回滚/pip 快照差异/预分配不破续传/冒烟测试/新模型卡片/版本与前端对齐。

### 未验证边界（一律标「未验证，等本机实测」，绝不编造）
1. 真实 Windows / RTX 5070 8GB / ComfyUI / WanGP 全链路：分镜出图→图生视频→成片、Ref2VA 保角色效果、Smart Inputs Chunker / Veda Sparse / LightVAE / LiveVAE 的实际效果、GGUF 与 Z-Image 在 ComfyUI 原生模板的实跑。
2. 离线反推只验证了注册表/预处理/降级/强制 CPU/维度校验；**未跑真实 WD14 / Florence-2 权重**（Florence-2 ONNX 手动喂图代码路径按 onnx-community 导出约定编写，未验证，输入名不一致会明确报错，绝不返回假结果）。
3. Windows 专属分支：`detect_storage_kind` 的 PowerShell 查询、`preallocate_file` 的 FileAllocationInfo 分支、pip freeze 快照对本机 ComfyUI/WanGP 解释器的调用。
4. AgentDeck 联合实测未做（只读其 0.3.0 源码按 `image.ts`/`video.ts` 契约实现，未改动 `/workspace/agentdeck`）。
5. 本地配音/音效（Qwen3-TTS / ACE-Step）未集成，只在成片页/文档给出互斥说明。
6. WanGP 版本识别为读 README/CHANGELOG 的粗略判断；识别不到时保守：不启用需新版功能的提示，均标「未验证」。

### 铁律自查
- MIT 不变；零遥测；零 C 盘缓存污染（沿用 `subprocess_env()`）；不自动删除/覆盖/改名用户文件（LoRA 库只读；下载目标已存在不覆盖；成片只写工作台自己的输出目录）；镜像域名绝不发 HF Token（沿用 `auth_headers`）。
- 不预下载任何模型权重（WD14/Florence-2/GGUF/Z-Image 仅列清单）。
- 未改动 `/workspace/agentdeck`；未覆盖 `/workspace/lowvram-ai-studio-v0.1.0.zip`。
- Bridge Token 不进 Git（`config.local.json` 被 `.gitignore` 排除；测试用假 token 文件不写入仓库）；`/api/config` 打码；诊断包脱敏。

---

## v0.1.0 交付报告（存档）

# 低显存 AI 工作台（lowvram-ai-studio v0.1.0）— 交付报告

> 交付时间：2026-12-30（Asia/Shanghai）
> 仓库位置：`/workspace/lowvram-ai-studio/`（本地 Git 仓库，**未公开推送**）
> 发行包：`/workspace/lowvram-ai-studio-v0.1.0.zip`
> 目标机：Windows · RTX 5070 笔记本 **8GB 显存（Blackwell sm_120）** · 32GB 内存 · 已装 ComfyUI（SDXL / FLUX.2 klein）与 WanGP（MiniMax H3），模型在 E 盘，成品默认 `E:\成品`。

---

## 0. 一句话交付摘要

已经建成一个**可安装、可运行、可测试**的中文「低显存 AI 生图生视频统一工作台」：FastAPI 后端 + 零构建中文前端 + pywebview 桌面壳；ComfyUI 与 WanGP 各自作为独立子进程被调度（**不合并依赖、不嵌入 WanGP 网页**）；包含 5 大 8GB 风格模板、显存互斥、爆显存 3 级自动降参重试（界面写明每次改了什么）、模型中心（镜像/续传/SHA256/拦截 pickle/8GB 评级/**镜像不发 HF Token**）、拖图复刻、提示词库/角色卡/画廊/夜间队列、局域网手机遥控（默认关闭）、环境医生（**含 RTX 5070 `sm_120` 内核检查、页面文件、长路径、路径规范、脱敏诊断包、只读 SHA256 重复模型扫描**）、两个双击 `.bat` 安装/检测脚本，以及 **138 个 pytest 用例全部通过**（2.91s）。
**所有涉及本机 Windows / GPU / ComfyUI / WanGP 实测的路径均标「未验证，等本机实测」，没有任何一处宣称已实测。**

---

## 1. 架构选型与调研发现（附实际查阅的官方链接与关键结论）

### 1.1 总体架构

| 层 | 选型 | 理由 |
| --- | --- | --- |
| 后端 | **Python FastAPI + uvicorn**（`app/server.py`） | 异步任务、依赖少、易打包、易用 TestClient 做接口测试 |
| 前端 | **原生 HTML/CSS/JS 零构建**（`app/static/`） | 无 node/打包依赖；离线可用（不引用任何外网 CDN）；`node --check` 语法检查通过 |
| 窗口壳 | **pywebview**（缺失自动回退系统浏览器）（`app/desktop.py`） | 一个桌面快捷方式即可打开中文界面；Windows 上装 pywebview（requirements 条件依赖） |
| 生图调度 | **ComfyUI 独立子进程 + 官方 HTTP/WebSocket API**（`app/comfy_client.py`） | 不复制/不合并 ComfyUI 的 Python 依赖；用户的模型目录原样复用 |
| 生视频调度 | **WanGP 独立 CLI 子进程**（`app/wangp_client.py`） | 工作台内完成生视频，不嵌入/不打开 WanGP 网页；WanGP 依赖装在工作台之外 |
| 配置/密钥 | `config.local.json`（`.gitignore` 排除）+ 环境变量重定向到 E 盘 | 密钥不进仓库/日志；不占 C 盘 |
| 测试 | pytest + pytest-asyncio + httpx.MockTransport + 真实子进程假 `wgp.py` | 沙盒无 GPU 也能覆盖后端全部逻辑 |

### 1.2 ComfyUI 官方 API 调研（2026-12 查阅）

- 官方路由表：<https://docs.comfy.org/development/comfyui-server/comms_routes>
- API 示例：<https://docs.comfy.org/development/comfyui-server/api-examples>
- 官方 `basic_api_example.py`：<https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/script_examples/basic_api_example.py>
- 端点参考：<https://www.runflow.io/blog/comfyui-api-endpoints>（交叉核对）

用到的端点与结论（均已写入 `comfy_client.py`）：
| 端点 | 用途 | 关键结论 |
| --- | --- | --- |
| `POST /prompt` | 提交 API 格式工作流 | 返回 `prompt_id`；400 时读取 `error` + `node_errors` 并翻译成中文 |
| `GET /history/{prompt_id}` | 轮询结果 | 未完成返回 `{}`；`status.status_str=="success"` 且有 `outputs` 即完成；`status_str=="error"` 时从 `status.messages` 的 `execution_error.exception_message` 取错误（含 `CUDA out of memory` → 判定 OOM 触发重试） |
| `GET /view?filename=&subfolder=&type=output` | 取成品字节 | 保存到成品目录 |
| `POST /upload/image` | 上传底图/遮罩（multipart：`image`、`type=input`、`subfolder`、`overwrite`） | 返回 `{name, subfolder}`，节点里填 `subfolder/name` |
| `POST /free` | `{"unload_models": true, "free_memory": true}` 卸载模型释放显存 | 生图→生视频切换、OOM 重试前调用 |
| `POST /interrupt` | 取消当前任务 | 用户点取消时调用 |
| `GET /queue`、`GET /system_stats`、`GET /object_info/{node_class}` | 队列/系统状态/节点输入可选列表 | `/object_info` 用来自动匹配本机实际已安装的模型文件名 |
| `WS /ws?clientId=...` | 实时 `progress` / `executing` / `execution_error` | 播放进度；连接失败自动回退 `/history` 轮询（`parse_ws_message` 已单测） |

### 1.3 WanGP 官方文档调研（2026-12 查阅）

- 仓库：<https://github.com/deepbeepmeep/WanGP>
- `docs/API.md`：<https://github.com/deepbeepmeep/WanGP/blob/main/docs/API.md>
- `docs/CLI.md`：<https://github.com/deepbeepmeep/WanGP/blob/main/docs/CLI.md>
- `docs/SETTINGS.md`：<https://github.com/deepbeepmeep/WanGP/blob/main/docs/SETTINGS.md>
- `docs/MODELS.md`：<https://github.com/deepbeepmeep/WanGP/blob/main/docs/MODELS.md>
- `LICENSE.txt`：<https://raw.githubusercontent.com/deepbeepmeep/WanGP/main/LICENSE.txt>
- MiniMax H3 handler：<https://github.com/deepbeepmeep/Wan2GP/blob/7e45fe7e/models/minimax_h3/minimax_h3_handler.py>（权重仓库 `DeepBeepMeep/MiniMax-H3`）

关键结论（已写入 `wangp_client.py`、界面与 `THIRD_PARTY_NOTICES.md`）：
1. **CLI headless 不接受裸 prompt 参数**：必须 `python wgp.py --process <settings.json 或 queue.zip> --output-dir <目录>`，支持 `--dry-run`、`--verbose 0-2`，退出码 `0` 成功 / `1` 错误 / `130` 中断。
2. **settings 字段**（`docs/SETTINGS.md`）：`model_type`、`prompt`、`resolution`（`WIDTHxHEIGHT`）、`num_inference_steps`、`video_length`（数值或 `"10s"`）、`force_fps`、`seed`；图生视频首帧用 `image_prompt_type: "S"` + `image_start`（本工作台据此生成 `settings.json`，写到工作台临时目录）。
3. **低显存参数**：`--profile 4`（默认）/ `4.5`（省 ~1GB）/ `5`（最低）、`--quantize-transformer true`、`--preload <MB>`、`--attention sdpa|flash|sage|sage2`、`--fp16`、`--perc-reserved-mem-max 0.4`、`--max-vram 8`、`--max-ram 24`。工作台 OOM 重试梯子第①档用 `--profile 4.5 --quantize-transformer true --attention sdpa`，第③档用 `--profile 5 --perc-reserved-mem-max 0.4 --max-vram 8 --max-ram 24`。
4. **Python API**（`shared.api.init(root=..., config_path=..., output_dir=..., callbacks=..., cli_args=[...])` → `WanGPSession.submit_task(settings)` / `job.events.iter()` / `job.result()`）：需要把 WanGP 的 Python 环境并入调用方，这违反“两个工具依赖独立”的原则，所以**改用独立子进程 CLI**；文档保留作为后续可选升级路径。
5. **许可证 = WanGP Community License 2.0**（不是 MIT/GPL）：免费个人/公司内部使用、可修改、可免费集成；**必须在使用它的产品界面和文档中明确披露使用了 WanGP**；**不能出售 WanGP 本身、不能做付费 SaaS/API/白标/OEM/嵌入商业产品**；直接出售用 WanGP 生成的成品时需致谢 WanGP。→ 已在 `README.md`、`/api/about`、工作台「生视频」页与「关于」处披露。
6. **MiniMax H3**：WanGP 已支持 `minimax_h3_fl2va` / `_pruned` / `ref2va` 等（20B Pruned 与 33B）；`docs/MODELS.md` 推荐入门用 **MiniMax H3 FL2VA Pruned**（文/首帧/尾帧 + 立体声）；社区/CHANGELOG 数据：**5 秒（124 帧）约 5–6GB 显存，15 秒 @832×480 约 8–9GB（8GB 卡偏紧）** → 默认 5 秒、832×480，界面标「未验证，等本机实测」。许可证为 **MiniMax H3 Community License Agreement**，注意 `LICENSE` 的 Excluded Territories（EU/UK/KR/US）与 `docs/QA-about-License.md` 存在**地域条款不一致**，已在报告与第三方声明中如实记录。

### 1.4 FLUX.2 [klein] 与 SDXL / 放大模型 / 8GB 量化

- **FLUX.2 [klein] 4B**：<https://huggingface.co/black-forest-labs/FLUX.2-klein-4B> — **Apache-2.0**，4B 蒸馏 4 步；官方标注 FP8 版本约 4GB、~8.4GB VRAM（另一处写 ~13GB 视精度/实现而定）；GGUF Q4_K_M 约 2.6GB；文本编码器 Qwen3-4B FP8 约 5.6GB；VAE 约 0.3GB。
- **ComfyUI 官方教程**：<https://docs.comfy.org/tutorials/flux/flux-2-klein> — 4B 文件：`models/diffusion_models/flux-2-klein-4b-fp8.safetensors`、`models/text_encoders/qwen_3_4b.safetensors`（**4B 专用，不能配 9B 的 qwen_3_8b**）、`models/vae/flux2-vae.safetensors`；节点：`UNETLoader` → `CLIPLoader(type="flux2")`（不是 `flux`）→ `EmptyFlux2LatentImage` → `Flux2Scheduler`/`KSampler`（4 步、CFG 1、euler）→ `VAEDecode` → `SaveImage`。
- **FLUX.2 [klein] 9B / FLUX 3 Image Klein**：9B 为 **FLUX Non-Commercial License**（非商用），VRAM ~19–24GB；FLUX 3 Image Klein（5.6B）官方参考实现未优化需 25–31GB → **8GB 均不适合/不推荐**（界面标红）。
- **SDXL Base 1.0**（<https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0>，CreativeML OpenRAIL++-M）：8GB 甜点约 1MP（1024×1024、896×1152、832×1216、1152×896、768×1344、1344×768），`dpmpp_2m` + `karras`，20–30 步，CFG 5–8，Lightning/Turbo 蒸馏底模 4–8 步、CFG 1.5–2.0（工作台 `auto_tune_for_checkpoint` 自动降步数），不开 Refiner，batch=1。
- **放大模型**：`RealESRGAN_x4plus.pth` 63.9MB、**BSD-3-Clause**（可商用，设为默认）；`4x-UltraSharp` 63.9MB `.pth` / 66.9MB `.safetensors`、**CC BY-NC-SA 4.0（非商用）**（<https://huggingface.co/Kim2091/UltraSharp>，<https://openmodeldb.info/models/4x-UltraSharp>，<https://civitai.com/models/116225/4x-ultrasharp>）→ 不作默认、界面标红提示非商用。
- **Civitai**：**无可靠官方国内镜像**（社区出现过 `civitai.com` / `civitai.green` 之分；替代站 LiblibAI / ModelScope / TusiArt 均非官方镜像）→ 只支持自填代理 + 自填 API Key（仅存本机），不使用不明第三方镜像。

### 1.5 第二轮社区踩坑调研（已全部落到代码，来自并行研究交叉验证）

1. **隐藏 C 盘缓存全重定向**：`HF_HOME`、`PIP_CACHE_DIR`、`UV_CACHE_DIR` + `UV_LINK_MODE=copy`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`GRADIO_TEMP_DIR`、`TEMP`、`TMP`、`npm_config_cache`、`MPLCONFIGDIR`、`PYTHONPYCACHEPREFIX`、`XDG_CACHE_HOME` → 全部在 `config.subprocess_env()`、`installer/install_core.build_env_map()`、`启动_低显存AI工作台.bat` 三处一致设置并单测。
2. **ComfyUI v0.16+ 动态显存（Dynamic VRAM）**：`--lowvram` 在动态显存启用时是空操作；`--novram/--highvram/--gpu-only/--cpu` 还会悄悄关闭动态显存导致更易 OOM。→ OOM 重试第①档改为 `--reserve-vram 1.5`（若 ComfyUI 是工作台拉起则自动带该参数重启），旧版才回退 `--lowvram`；界面说明写清。
3. **RTX 5070 Laptop 8GB = Blackwell `sm_120`**：PyTorch **≥ 2.7.0 + CUDA 12.8 (cu128)** 才有 `sm_120` 内核（cu124/cu126 会报 `sm_120 is not compatible` / `no kernel image is available`）；官方现推荐 **cu130**（需驱动 ≥ 580）；WanGP 推荐 Python 3.11 + PyTorch 2.10 + CUDA 13/13.1；自定义 CUDA attention 报 `Error SM89 Kernel` 时改用 `--attention sdpa`。→ `doctor.py` 的 `torch` 检查项运行 `torch.cuda.get_arch_list()` 并明确判断 `sm_120`（用 ComfyUI 便携版 `python_embeded\python.exe`），`检测_环境与模型.bat` 的 TXT 报告固定输出这段提醒；驱动版本 <580 时给出 cu130 警告。
4. **页面文件 / 虚拟内存**（`os error 1455` 崩溃）：医生用 `GetPerformanceInfo` 读取 `CommitTotal/CommitLimit/PhysicalTotal`；剩余提交空间 <8GB 时警告并给出「虚拟内存设 E 盘 16–32GB」建议。
5. **路径规范 + 管理员 + 长路径**：检查空格/中文/桌面/OneDrive/管理员（WinError 5 风险）；读取 `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled`。
6. **脱敏诊断包**：`GET /api/doctor/diagnostics` 与 `检测_环境与模型.bat` 都生成 JSON（VRAM、PyTorch/CUDA、`get_arch_list()`、各盘空间、页面文件、打码后的环境变量与路径），`secrets_included: false`，路径把用户名目录替换为 `***`。
7. **只读重复模型扫描**：`doctor.find_duplicate_models()` 按**完整 SHA-256** 判重（绝不只看文件名），只给「建议移动/保留」，零自动删除。
8. **一键 UX**：结果卡与画廊卡都有「**再抽一张（换种子）**」；历史耗时/显存只显示**本机自己跑过的记录**（`PreferenceStore.run_stats_summary`，无记录时写「暂无本机历史记录，不估算」）。
9. **小打磨**：工作台有「**打开原版界面 ↗**」链接（打开用户自己的 ComfyUI 网页，不进 WanGP 网页）；环境医生的更新入口会先读取并展示当前 **git commit 回滚点**，`run_component_update()` 更新前把关键配置文件备份到 `备份/update_*`。
10. **hf-mirror 安全**：`downloader.auth_headers()` 只对 `huggingface.co` 发 `Authorization: Bearer <HF token>`，**镜像域名绝不发送**；`huggingface_hub` 2.x 的官方 CLI 是 `hf`（旧 `huggingface-cli` 已弃用），已写入第三方声明。

---

## 2. 每阶段做了什么

| 阶段 | 产出 |
| --- | --- |
| ① 调研 | 查阅 ComfyUI 官方路由/示例、WanGP `API.md/CLI.md/SETTINGS.md/MODELS.md/LICENSE.txt`、FLUX.2 klein HF/ComfyUI 教程、BFL 博客、SDXL、RealESRGAN、4x-UltraSharp、Civitai 许可；吸收第二轮社区踩坑清单 |
| ② 核心后端 | `config.py`（配置/路径/子进程环境变量全在非 C 盘）、`security.py`（密钥打码/日志脱敏/PBKDF2 密码/会话令牌）、`error_translator.py`（13 类英文报错→中文原因+建议，OOM 判定）、`vram.py`（nvidia-smi → pynvml → 优雅降级） |
| ③ 两个工具的客户端 | `comfy_client.py`（提交/历史/查看/上传/free/interrupt/queue/system_stats/WS 解析/超时/取消/OOM 抛错）、`wangp_client.py`（settings 构造、CLI 命令、低显存参数、进度解析、取消/超时、OOM 识别、`--dry-run`） |
| ④ 进程与调度 | `processes.py`（状态灯：未启动/启动中/就绪/出错；只回收自己拉起的子进程；外部已开的 ComfyUI 自动认领但不杀；日志环形缓冲 + 翻译 + 脱敏）、`gpu_mutex.py`（生图⇄生视频显存互斥：/free → 等显存 → 必要时停自己拉起的进程 → 仍不够报中文错）、`oom_retry.py`（同步+异步 3 级降参梯子，记录每次改动）、`jobs.py`（任务编排：模型自动匹配、上传、A/B 对比、自动放大、归档、取消） |
| ⑤ 模板与工作流 | `templates.py`（5 大模板 + 模型事实库 + 许可证 + 8GB 参数 + 偏好合并 + 蒸馏底模自动调参）、`workflows.py`（SDXL 文生图/图生图/局部重绘/放大 + FLUX.2 klein 文生图/图生图 + 结构校验 + 模型引用提取） |
| ⑥ 创作与管理功能 | `prompt_tools.py`（中→英本地词典、质量标签、提示词库、角色卡）、`metadata.py`（ComfyUI PNG/A1111/Civitai 元数据回填 + 缺失模型清单 + 反推占位）、`downloader.py`（续传/SHA256/空间检查/目录映射/拦截 pickle/镜像不发 Token）、`model_center.py`（HF/Civitai 搜索、8GB 评级、下载清单、下载任务）、`preferences.py`（A/B 偏好记忆 + 本机历史统计）、`gallery.py`（成品归档 + .json + 收藏/筛选/对比 + 路径穿越防护）、`night_queue.py`（排队/失败跳过/断点续跑/报告/关机默认关）、`lan_remote.py`（默认关闭/强密码/令牌/二维码/仅局域网）、`doctor.py`（15 项检查 + 修复备份回滚 + 更新回滚点 + 脱敏诊断包 + 重复模型扫描） |
| ⑦ 接口与前端 | `server.py`（约 45 个 `/api/*` 路由 + LAN 鉴权中间件 + 静态页 + 优雅关闭）、`app/static/`（10 个页签：生图/生视频/工作台/模型中心/拖图复刻/创作工具/画廊/夜间队列/环境医生/设置）、`desktop.py`（pywebview + 浏览器回退） |
| ⑧ Windows 安装与检测 | `installer/install_core.py`（非 C 盘工作目录、全量缓存环境变量、自动探测 ComfyUI/WanGP + tkinter 选文件夹、先备份再写配置、只新增一个快捷方式、不删不覆盖）、`installer/detect_env.py`（中文 TXT + JSON 诊断包）、根目录与 installer 内共 5 个 `.bat` + 2 个 `.ps1`（UTF-8/BOM/CRLF 规范） |
| ⑨ 测试 | **17 个测试文件、138 个用例全部通过**；覆盖 Mock ComfyUI HTTP/WS、真子进程假 `wgp.py`（成功/OOM/取消/dry-run）、OOM 3 次重试、显存互斥、PNG/A1111/Civitai 元数据、pickle 拦截、Range 续传/SHA256/空间检查、夜间队列续跑、偏好记忆、API Key 脱敏、LAN 鉴权中间件 401/登录/令牌、医生 sm_120 判定/脱敏包/回滚、`node --check` 前端 JS、`.bat`/`.ps1` 编码换行与“零删除”检查 |
| ⑩ 文档与打包 | `README.md`（中英）、`THIRD_PARTY_NOTICES.md`、`LICENSE`（MIT）、`.gitignore`、`REPORT.md`；`git init` + 初始 commit；干净 zip |

---

## 3. 未验证清单（全部标「未验证，等本机实测」）

| 项 | 说明 |
| --- | --- |
| Windows 上实际双击 `.bat` / `.ps1` 安装 | 沙盒是 Linux，无 PowerShell/tkinter/注册表/setx/WScript.Shell，只做了编码、结构、逻辑与 dry-run 测试 |
| 自动探测本机 ComfyUI / WanGP 路径 + 弹窗选文件夹 | 探测逻辑单测用临时目录；真实盘符扫描与 tkinter 弹窗需本机跑 |
| 桌面快捷方式创建（WScript.Shell） | 未在 Windows 运行 |
| ComfyUI 子进程真实启动、`/system_stats` 就绪、`/object_info` 模型匹配 | 仅用 Mock HTTP 测试协议层；真实启动参数（`--listen --port --reserve-vram`）需本机核对 |
| SDXL 工作流真实出图（文生图/图生图/局部重绘/放大） | 节点名按官方文档与核心节点规范构造，未在真实 ComfyUI 执行 |
| FLUX.2 [klein] 4B 工作流（`CLIPLoader type=flux2`、`EmptyFlux2LatentImage`、`KSampler` 4 步） | 依官方教程与 catalog 示例构造，**实验性**；若本机 ComfyUI 版本没有这些核心节点需更新 ComfyUI（官方要求 Nightly/新稳定版） |
| FLUX.2 klein 图生图（VAEEncode→KSampler） | 实验性，未验证 |
| 新版 ComfyUI 动态显存 `--reserve-vram` 重启生效逻辑 | 参数名与语义按官方说明实现，需本机核对实际版本 |
| WanGP CLI `--process settings.json --output-dir` 真实生成视频 | 用假 `wgp.py` 真子进程测过调用/解析/取消/OOM；真实 WanGP 的日志格式、退出码、输出文件位置、settings 字段（`image_prompt_type` 等）需本机核对 |
| MiniMax H3 在 8GB 上的真实时长/速度/稳定性（5 秒约 5–6GB、15 秒 8–9GB 来自公开资料） | 未验证 |
| OOM 自动重试在真实 OOM 上的触发与三次降参效果 | 模拟 OOM 异常测过；真实 CUDA OOM 的错误形态可能有差异（已覆盖多种常见英文写法） |
| 显存互斥等待阈值（默认要求空闲 6500MB）与超时（25 秒） | 逻辑单测通过；真实释放耗时需本机调 |
| 手机遥控（绑定 `0.0.0.0`、扫码、手机浏览器访问） | 鉴权/令牌/二维码生成单测通过；需本机局域网实测（并需重启一次工作台以切换监听地址） |
| 环境医生真实检查结果（nvidia-smi、torch `arch_list`、页面文件、注册表 `LongPathsEnabled`、管理员判定） | 逻辑单测用注入探针；真实采集需明天本机跑 `检测_环境与模型.bat` |
| 一键修复中的 `pip install` 路径 | 未实际执行安装 |
| 更新 `git pull --ff-only` | 用假 runner 测过流程与备份；未真实更新 |
| 模型下载真实网络（hf-mirror.com/Civitai 代理） | 用 `httpx.MockTransport` 测过 Range 续传/SHA256/搜索解析；实际域名连通性、Civitai 代理需本机核对（注意：本报告中的 hf-mirror 文件 URL 是**按 Hugging Face 仓库路径推断**，仓库是否存在/路径是否一致请以 HF 页面为准，界面已给可编辑的直链下载框） |
| pywebview 窗口 | 未在 Windows 安装运行；缺失时回退浏览器已实现 |

---

## 4. 砍掉 / 延后 / 占位的功能及原因

| 功能 | 状态 | 原因 / 现状 |
| --- | --- | --- |
| 本地小模型「反推提示词」（BLIP / CLIP Interrogator / WD14） | **接口已留、未接真实模型** | 8GB 显存应优先留给生图；`ReversePromptService` 支持配置一条本地命令（`generation.reverse_prompt_cmd`）即可调用，未配置时界面明确提示「近似反推，非原始提示词；未配置本地反推模型」。不预下载模型 |
| 联网翻译 | **默认关闭，仅留接口** | 需求明确「联网翻译默认关闭」；界面有开关与按钮，后端提供 `online_translate` 钩子，未内置任何在线翻译服务商（避免擅自外发提示词） |
| A/B 对比的「网格拼图（grid）」输出 | **改为结果页并排卡片** | 多组并排对比已实现（A/B 候选各自出图、可点选记住偏好）；自动拼成一张 grid 图需 PIL 合成与额外尺寸假设，收益低，留待后续 |
| 夜间队列「跑完自动关机」 | **已实现但默认关闭** | 需用户显式勾选 `night_queue.shutdown_when_done` 才会在所有任务成功后调用关机回调（当前 `shutdown_fn` 回收工作台子进程；Windows 关机命令需本机确认后接入——**未验证**） |
| WanGP 进程内 Python API（`shared.api`）与 MCP 服务 | **未采用** | 会把 WanGP 依赖并入工作台进程，违反「不合并依赖」；CLI headless 已满足需求 |
| 自定义节点工作流（Advanced） | 未提供 | 简化工作台只用 ComfyUI 官方核心节点；应急可在「工作台」点「打开原版界面」去 ComfyUI 里做高级节点 |
| 局部重绘的 FLUX.2 klein 版本 | 延后 | FLUX.2 klein 局部重绘工作流未验证，暂用 SDXL `VAEEncodeForInpaint`（界面会提示已切换 SDXL） |
| 模型 SHA256 自动校验（等下载完成再核对远端哈希） | 部分 | 支持传入 expected_sha256（HF lfs 元数据/Civitai hashes）校验并在失败时改名 `.bad`；对没有哈希的来源会计算并记录实际 SHA256 |
| 截图 | 占位 | README `## 截图` 留占位，需本机首次运行后补图 |

---

## 5. 新模型下载清单（**一律不预下载**，等用户确认后再下）

> 界面「模型中心 → 模型下载清单」中有同一份清单（含一键下载按钮，走 hf-mirror.com，可切官方源）。

| # | 名称 | 用途 | 大小 | 来源 | 许可证 | 8GB 是否适合 | 存放目录 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **FLUX.2 [klein] 4B FP8**（`flux-2-klein-4b-fp8.safetensors`） | 写实人像 / 电商产品 / 电影感模板底模 | 约 4GB | <https://huggingface.co/black-forest-labs/FLUX.2-klein-4B> | **Apache-2.0** | ✅ 适合（建议配 GGUF Q4 文本编码器或开低显存） | `models/diffusion_models/` |
| 2 | **Qwen3-4B 文本编码器**（`qwen_3_4b.safetensors`） | FLUX.2 klein 4B 的 CLIPLoader(type=flux2) | FP8 约 5.6GB（可换 GGUF Q4） | Comfy-Org `vae-text-encorder-for-flux-klein-4b` | Apache-2.0（Qwen3 系列） | ✅ 可跑，显存紧时换 GGUF Q4 | `models/text_encoders/` |
| 3 | **FLUX.2 VAE**（`flux2-vae.safetensors`） | FLUX.2 解码 | 约 0.3GB | 同上 | Apache-2.0 | ✅ | `models/vae/` |
| 4 | **SDXL Base 1.0**（`sd_xl_base_1.0.safetensors`） | 二次元 / 国风模板底模 | 约 6.9GB | <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0> | CreativeML OpenRAIL++-M | ✅ 适合（~1MP） | `models/checkpoints/` |
| 5 | **Animagine XL 4.0**（`animagine-xl-4.0.safetensors`，可选） | 二次元推荐底模 | 约 6.9GB | <https://huggingface.co/cagliostrolab/animagine-xl-4.0> | Fair AI Public License 1.0-SD | ✅ 适合 | `models/checkpoints/` |
| 6 | **RealESRGAN x4plus**（`RealESRGAN_x4plus.pth`，默认放大） | 放大修复 / 电商 4 倍放大 | 约 63.9MB | <https://github.com/xinntao/Real-ESRGAN> | **BSD-3-Clause（可商用）** | ✅ | `models/upscale_models/`（.pth 会弹二次确认） |
| 7 | **4x-UltraSharp**（可选，标红提示） | 更锐利放大 | 63.9MB / 66.9MB | <https://huggingface.co/Kim2091/UltraSharp> | **CC BY-NC-SA 4.0（非商用）** | ✅ 显存，但 ❌ 商用 | `models/upscale_models/` |
| 8 | **MiniMax H3 FL2VA Pruned 20B** | 生视频（文生/首帧） | 由 WanGP 管理下载 | <https://huggingface.co/DeepBeepMeep/MiniMax-H3> | MiniMax H3 Community License Agreement（注意地域条款不一致） | ⚠️ 5 秒约 5–6GB 可试；15 秒 8–9GB 偏紧 | WanGP 自行管理（不进 ComfyUI models） |

> 用户本机已有 SDXL 与 FLUX Klein，可在「设置 → 模型文件名」把模板默认文件名改成你实际的文件名（或让 `/object_info` 自动匹配）。
> 上表 hf-mirror 直链由仓库路径推断（`https://hf-mirror.com/<repo>/resolve/main/<file>`），是否与官方仓库路径完全一致请以 HF 页面为准；模型中心也支持粘贴任意直链下载。

---

## 6. GitHub 文件清单（供用户过目；已确认无密钥/无个人路径）

```
.gitignore
LICENSE                              (MIT)
README.md                            中文为主 + English overview
THIRD_PARTY_NOTICES.md               第三方组件/模型/放大模型许可 + 下载源说明
REPORT.md                            本报告
pyproject.toml                       pytest 配置
requirements.txt                     运行依赖（含 pywebview 条件依赖；不含模型/ComfyUI/WanGP）
安装_低显存AI工作台.bat              根目录双击安装脚本（UTF-8 无 BOM + CRLF + chcp 65001）
检测_环境与模型.bat                  根目录双击检测脚本
启动_低显存AI工作台.bat              启动器（把全部缓存/临时变量指到工作目录）
app/__init__.py
app/config.py                        配置（config.local.json 本机保存，已 gitignore）
app/security.py                      密钥打码/日志脱敏/密码哈希/会话令牌
app/error_translator.py              英文报错→中文原因+建议
app/vram.py                          显存查询（nvidia-smi / pynvml / 降级）
app/processes.py                     子进程管理/状态灯/日志（只回收自己拉起的）
app/comfy_client.py                  ComfyUI HTTP/WS 客户端
app/wangp_client.py                  WanGP CLI 客户端（settings JSON / --process）
app/gpu_mutex.py                     生图⇄生视频显存互斥
app/oom_retry.py                     OOM 3 级降参重试（同步/异步）
app/templates.py                     5 大风格模板 + 模型事实库/许可证/8GB 评级
app/workflows.py                     SDXL / FLUX.2 klein 工作流构造 + 校验
app/jobs.py                          生图/生视频任务编排
app/prompt_tools.py                  中→英本地词典/质量标签/提示词库/角色卡
app/metadata.py                      拖图复刻（ComfyUI/A1111/Civitai）+ 反推占位
app/downloader.py                    续传/SHA256/空间/目录/拦截 pickle/镜像不发 Token
app/model_center.py                  HF/Civitai 搜索 + 8GB 评级 + 下载清单/任务
app/preferences.py                   A/B 偏好记忆 + 本机历史耗时/显存
app/gallery.py                       成品归档（YYYY-MM-DD/image|video + .json）/画廊/收藏/对比
app/night_queue.py                   夜间队列（失败跳过/断点续跑/报告/关机默认关）
app/lan_remote.py                    局域网手机遥控（默认关/强密码/令牌/二维码）
app/doctor.py                        环境医生（sm_120/页面文件/长路径/诊断包/重复扫描/回滚）
app/server.py                        FastAPI 路由 + LAN 鉴权中间件
app/desktop.py                       pywebview 窗口壳（浏览器回退）
app/static/index.html                中文前端（10 个页签）
app/static/style.css
app/static/app.js                    原生 JS（node --check 通过）
installer/install_core.py            安装核心（仅标准库；dry-run 可测）
installer/detect_env.py              检测报告生成（TXT + JSON）
installer/安装_低显存AI工作台.bat
installer/安装_低显存AI工作台.ps1     UTF-8 BOM + CRLF
installer/检测_环境与模型.bat
installer/检测_环境与模型.ps1
scripts/run_dev.py                   开发启动
tests/conftest.py
tests/test_comfy_client.py
tests/test_config_security.py
tests/test_doctor.py
tests/test_error_translator.py
tests/test_gpu_mutex.py
tests/test_jobs_api.py
tests/test_lan_remote.py
tests/test_model_center_downloader.py
tests/test_night_queue.py
tests/test_oom_retry.py
tests/test_packaging_scripts.py
tests/test_preferences_gallery.py
tests/test_processes.py
tests/test_prompt_metadata.py
tests/test_templates_workflows.py
tests/test_vram.py
tests/test_wangp_client.py
```

安全检查：仓库内**没有**任何真实 API Key、Token、密码、个人绝对路径（测试里全是 `tmp_path` / 假值）；`config.local.json`、`*.safetensors`、`*.ckpt`、`成品/`、`*.lnk`、`缓存/`、`venv/`、`__pycache__/`、`.pytest_cache/` 均在 `.gitignore`；`.git/` 未进入 zip。

---

## 7. 明天本机测试步骤清单（一步一步）

1. **解压** `lowvram-ai-studio-v0.1.0.zip` 到一个非 C 盘文件夹，例如 `E:\lowvram-ai-studio-v0.1.0`（不要放桌面/OneDrive/Program Files）。
2. **先跑检测**：双击 **`检测_环境与模型.bat`**（只读，不改任何东西）。
   - 看屏幕有没有 ❌：重点看「PyTorch / CUDA（ComfyUI 环境）」是否显示 `内核含 sm_120 ✓`；如果不是，先按提示升级 PyTorch 到 cu128/cu130（≥2.7.0；cu130 需驱动 ≥580）。
   - 看「已有模型与 LoRA 清单」里是否列出你的 SDXL / FLUX Klein 文件，把名字记下来。
   - 报告 TXT 与 JSON 诊断包保存在 `E:\低显存AI工作台\检测报告\`（或默认工作目录），**把 TXT 全文粘贴发回给助手**（不含密钥）。
3. **安装**：双击 **`安装_低显存AI工作台.bat`**。
   - 它会：选 E 盘工作目录 → 设全部缓存/临时环境变量到 E 盘 → 自动探测 ComfyUI（找到 `main.py`）和 WanGP（找到 `wgp.py`），**探测不到会弹窗让你选文件夹** → 复制程序到 `E:\低显存AI工作台\程序\` → 写 `config.local.json`（改前自动备份）→ 在 E 盘建 venv 并从清华源装依赖 → 桌面新增一个「低显存AI工作台」快捷方式。
   - 观察窗口里每条是否 ✅；如有 ❌，把窗口内容复制发给助手。**它不会删/移动你的任何旧文件或旧快捷方式。**
4. **打开**：双击桌面「**低显存AI工作台**」。
   - 顶部看状态灯：`ComfyUI：未启动/就绪`、`WanGP：…`、`显存：x / 8.0 GB`。
   - 进「⚙️ 设置」：核对 ComfyUI 路径、WanGP 路径、成品输出目录（默认 `E:\成品`）、以及「模型文件名」：把 `sdxl_checkpoint` 填成你实际已有的 SDXL checkpoint 文件名，确认 `flux_klein_unet/clip` 与 `flux2` 相关文件名（或留默认让系统自动匹配）；点「保存设置」。
5. **工作台页**：点「启动」ComfyUI → 等状态灯变绿 → 点「打开原版界面 ↗」确认你自己的 ComfyUI 能开（能看到你原来的模型）。
6. **第一次生图（先测 SDXL 模板，最稳）**：
   - 进「🖼️ 生图」→ 选「二次元」或「国风」（SDXL 工作流）→ 写一句中文提示词（如「一位穿汉服的少女站在桃花树下，柔和光，国风，细节丰富」）→ 点「中文→英文」看翻译 → 选画幅 → 点「✨ 开始生成」。
   - 看进度条与「进度」卡片；如果爆显存，**留意「改动记录」里每次自动改了什么**（① 低显存策略/分块 VAE ② 降分辨率 ③ 减步数）。
   - 出图后在 `E:\成品\YYYY-MM-DD\image\` 确认有图 + 同名 `.json`（含 seed/模板/模型/改动记录）。
7. **再测 FLUX.2 klein 模板**：选「写实人像」或「电商产品」→ 再生成一张；如果报「缺少 FLUX.2 klein 模型文件」或节点校验失败，把报错文字发给助手（界面报错下方有中文原因 + 建议）。
8. **测生视频**（可选，耗时较久）：进「🎬 生视频」→ 文生视频、832×480、5 秒（124 帧）、步数 8 → 开始；观察日志与进度；如 OOM 会自动 ① `--profile 4.5 …` ② 降分辨率 ③ 减帧数/步数。**这一步最需要本机实测，任何报错请截图/复制发回。**
9. **测「拖图复刻」**：把任意一张 ComfyUI 生成的 PNG 拖进去，看是否回填提示词/步数/种子，并列出缺失模型清单。
10. **测「环境医生」**：点「运行检查」→ 看 15 项结果；可点「下载脱敏诊断包 JSON」发回；不要急着点「更新」，先看回滚点提示。
11. **测「手机遥控」**（可选）：设置 → 手机遥控 → 开启（留空自动生成强密码）→ 记下地址和一次性密码 → **重启一次工作台** → 同一 Wi-Fi 手机浏览器打开地址输入密码。
12. 把以上任何报错/截图/检测 TXT 发回给助手；助手据此调整参数/工作流后进入 v0.2。

**回滚**：如果改坏了配置，进「环境医生 → 备份与回滚」点「回滚」；或手动把 `E:\低显存AI工作台\备份\config.local.json.*.bak` 改名回 `config.local.json`。

---

## 8. 有没有未做完或卡住的地方（不拿半成品冒充完成）

- **没有卡住的开发项**：全部模块已写完，138 个 pytest 用例通过，打包完成。
- **明确未验证（必须本机实测才能算完成）的项**：见第 3 节，全部是「只能在你的 Windows + RTX 5070 + 真实 ComfyUI/WanGP 上验证」的路径，界面与文档已统一标注「未验证，等本机实测」。
- **如实标注的占位/延后项**：
  1. 本地小模型反推提示词 → 只留接口与说明（「近似反推，非原始提示词」），未预下载模型；
  2. 联网翻译 → 默认关闭，仅留开关/钩子，未接具体翻译服务；
  3. FLUX.2 klein 图生图工作流 → 实验性（未验证）；
  4. FLUX.2 klein 局部重绘 → 暂用 SDXL 局部重绘并在界面提示；
  5. 夜间队列「跑完关机」→ 选项已做、默认关，Windows 关机命令需本机确认后接入；
  6. 截图 → README 占位，待本机运行后补；
  7. 模型清单里 hf-mirror 直链由仓库路径推断，可能需要按 HF 实际路径微调（界面支持粘贴直链）。
- **不能宣称的事**：没有任何 GPU/Windows/ComfyUI/WanGP 实测结果被宣称完成；没有提交或推送到任何远程 Git 仓库（仅本地 `git init` + commit）。

---

### 测试结果（本次沙盒）

```
$ python3 -m pytest
138 passed, 1 warning in 2.91s
```

- 前端 JS：`node --check app/static/app.js` 通过（Node v22.12.0）。
- 批处理：`.bat` UTF-8（无 BOM）+ CRLF + `chcp 65001`；`.ps1` UTF-8 BOM + CRLF；无 `del/rd/rmdir/erase`。
- 压缩包：`/workspace/lowvram-ai-studio-v0.1.0.zip`（排除 `.git`、`__pycache__`、`.pytest_cache`、缓存等）。
- 本地 Git：`git init` + 初始 commit（见下）。
