# AUDIT_V4 — v4.0.0 全量代码体检、修复清单与第五轮调研记录

> 审计日期：2026-12-30　基线：v3.0.0（git `2ae8a8d`，298 passed）
> 原则：**先查真问题再写新代码**；每条修复都配回归测试（见 `tests/test_v4_audit.py` 等，测试函数名逐条对应下文）。

---

## 一、真实 Bug 审计与修复（每条均配回归测试）

| # | 位置 | 问题（根因） | 影响 | 修复 | 回归测试 |
| --- | --- | --- | --- | --- | --- |
| 1 | `app/jobs.py` `_run_video` + `app/oom_retry.py` | 用户取消生视频时 `attempt_fn` 抛 `JobCancelled`，被 OOM 重试循环当普通异常吞掉；`_run_video` 只看 `outcome.success` 没看 `cancel_event` | 取消的视频任务被标成 **failed**（「视频生成失败：」空原因），不是 cancelled | `_run_video` 在失败分支先检查 `job.cancel_event.is_set()` → 抛 `JobCancelled` | `test_v4_audit.py::test_video_cancel_marks_cancelled_not_failed` |
| 2 | `app/gpu_mutex.py` | 同类型 `acquire` 幂等返回，无引用计数；两个生图任务并发时第一个 `release` 就把 `current` 清空 | 第二个生图任务还在跑，视频任务就能拿到锁 → 不 `/free`、不等显存 → 抢显存 OOM | 新增 `count=True` 引用计数模式（`_holders`），JobManager 与音频管线用 `acquire/release(count=True)`；默认 `count=False` 保留旧语义 | `test_v4_audit.py::test_gpu_mutex_counted_holders_keep_current_until_last_release` |
| 3 | `app/jobs.py` `_run_image/_run_video` | `finally` 无条件 `release("image"/"video")`，但任务可能在 `acquire` 之前就失败（未知模板、参数错） | 提前失败的任务替别的正在跑的任务释放了显存互斥 | 增加 `acquired` 标志，只有真正拿到锁才释放 | `test_v4_audit.py::test_early_failed_job_does_not_release_running_jobs_mutex` |
| 4 | `app/storyboard.py` `make_scene` | `shot_type = shot_type or SHOT_TYPES[...] if index < len(SHOT_TYPES) else "中景"` 运算符优先级错：`(a or b) if c else d`，第 6 镜起（index≥5）已识别出的显式景别 [特写] 被 `"中景"` 覆盖 | 长脚本后段镜头的景别提示词丢失 | 改成 `if not shot_type: shot_type = ... else "中景"` | `test_v4_audit.py::test_make_scene_keeps_explicit_shot_type_after_index_5` |
| 5 | `app/storyboard.py` `StoryboardStore.load/delete`、`app/grid_matrix.py` `GridStore.load/delete` + `server.py` grid 删除/对比页路由 | 非法 id（`!!!`、`..`）时 `_path()` 抛 `ValueError`/`GridError` → HTTP 500；grid DELETE 永远返回 200 | 脏 URL 打 500；删除不存在的矩阵也「成功」 | `load` 返回 `None`、`delete` 返回 `False`；grid DELETE/POST html 路由补 404 | `test_v4_audit.py::test_invalid_ids_return_404_not_500` |
| 6 | `app/audio_pipeline.py` `voiceover` | 先过滤掉无台词镜头再 `zip(segments, tl)`，与全部镜头的时间轴错配 | 第 1 镜没字幕时，后面所有镜头的配音整体提前到上一镜起点（对口型/字幕全错） | 时间轴按全部镜头建成 `id(scene)→tm` 映射，每条配音记录自己的 `timeline_start` 并按它排 `adelay` | `test_v4_audit.py::test_voiceover_alignment_when_earlier_scene_has_no_subtitle` |
| 7 | `app/audio_pipeline.py` `build_mix_command` | 只看 `keep_original` 就假设源视频有音轨 → 拼接 `[0:a]`，源视频无音轨时 ffmpeg 失败 | 无声源视频 + 保留原声合成必挂 | 新增 `has_original_audio` 参数（来自 ffprobe `has_audio`），无音轨时不引用 `[0:a]` | `test_v4_audit.py::test_build_mix_command_does_not_reference_missing_original_audio` |
| 8 | `app/audio_pipeline.py` `pick_from_library` | 显式 `path` 可指向任意本地文件 | 局域网/桥接场景可探测任意文件 | 显式路径必须在本地音频库、成品/数据/临时目录内 | `test_v4_audit.py::test_media_path_endpoints_reject_outside_paths`（mix 路径）+ 既有 bgm 测试 |
| 9 | `app/doctor.py` `rollback` / `restore_env_command` | `backup_dir / backup_id` 未校验，`../x` 或绝对路径可读任意目录的 manifest 并回滚覆盖文件 | 路径穿越 | 新增 `_backup_dir_for()`：只接受单层目录名 + resolve 必须在 backup_dir 内 | `test_v4_audit.py::test_doctor_backup_id_path_traversal_blocked` |
| 10 | `app/doctor.py` `run_component_update` | `git pull --ff-only` 没传 `cwd`，在工作台自己的进程目录跑 | 拉错仓库或直接失败 | `_run(..., cwd=str(组件目录))` | `test_v4_audit.py::test_doctor_component_update_runs_git_pull_in_component_dir` |
| 11 | `app/doctor.py` `parse_comfy_extra_args` / 体检 | 第五轮调研发现：`--disable-api-nodes` 在 ComfyUI v0.47.0（2026-12-01）起弃用 | 用户照着旧攻略填的参数会踩坑 | 新增 `deprecated_disable_api_nodes` 解析 + 体检 `warn` + 中文建议（改用 `--disable-partner-nodes` 或 `--offline`） | `test_v4_audit.py::test_doctor_flags_deprecated_disable_api_nodes` |
| 12 | `app/doctor.py` `build_diagnostic_bundle` | 只对 Windows 盘符路径脱敏，`/home/<用户>`、`/Users/<用户>` 明文进诊断包 | 隐私泄漏 | 新增 `_redact_paths_in_text` 同时脱敏两类路径；删掉原死循环代码 | `test_v4_audit.py::test_diagnostic_bundle_redacts_posix_home_paths` |
| 13 | `app/processes.py` `ProcessManager.start/stop` | 无锁：双击/并发 start 会拉起两个 ComfyUI，后一个覆盖 `svc.proc` → 前一个泄漏；已启动中再次 start 又 spawn | 子进程泄漏、重复占显存 | start/stop 加 `RLock`，`_start_comfy` 在 `owned && proc.poll() is None` 时直接返回状态 | `test_v4_audit.py::test_process_start_does_not_spawn_duplicate_comfy` |
| 14 | `app/gallery.py` `save_outputs` | `seed` 原样拼进文件名（`../evil` 之类） | 文件名/路径注入 | seed 白名单清洗 `[^\w\-] → _`，限长 24 | `test_v4_audit.py::test_gallery_save_outputs_sanitizes_seed` |
| 15 | `app/gallery.py` `list_items` | 列表过滤把 `.gif` 当视频，`item.kind` 又当图片，两处口径不一致 | 仅视频筛选漏/多 .gif | 统一 `VIDEO_EXTS = {.mp4,.webm,.mov,.mkv}`；gif 归图片 | 既有 298 条覆盖 + `test_v4_gallery_search.py` |
| 16 | `app/grid_matrix.py` `normalize_axes` / `_request_for` | 前端 LoRA 轴传 `{name, strength}` 对象，后端 `str()` 成 `"{'name': ...}"` | 矩阵带 LoRA 轴时把 Python repr 当 LoRA 文件名送 ComfyUI，必错 | `_lora_cast` 取 `name/lora/filename`；`_request_for` 用 `loras` 列表 | `test_v4_audit.py::test_grid_lora_axis_accepts_dict_items` |
| 17 | `app/grid_matrix.py` `run` | 上次中断残留 `running` 格子不会重置 | 断点续跑时这些格子被跳过还是永远卡住取决于调用 | 每次 run 开头把 `running` 重置为 `pending`（幂等） | `test_v4_audit.py::test_grid_resume_resets_leftover_running_cells` |
| 18 | `app/video_post.py` `VideoPostQueue.add` / `apply` / `clear_finished` | 默认输出到「源文件同目录」——源在临时目录时会被输出根约束拒绝；`output` 在入队时不校验；ops 参数非数字抛 `ValueError/TypeError` 未捕获；清理不含 cancelled | 队列任务必败或 500 | 默认输出 `output_root/YYYY-MM-DD/post/`；入队校验 `output` 在成品目录内且无 `..`；`apply` 捕获 ValueError/TypeError 返回中文错误；`clear_finished` 同时清理 cancelled | `test_v4_audit.py::test_video_post_queue_default_output_inside_output_root`、`test_video_post_queue_rejects_output_outside_root` |
| 19 | `app/server.py` 多个接路径接口 | `/api/v2/post/apply` 的 `output` 可写任意位置；`source`、`watermark_image`、`/api/v2/audio/mix` 的 `video_path/voice_path/bgm_path/srt_path`、`/api/v2/audio/produce` 的 `video_path`、`/api/v2/mask/apply` 的 `with_image` 均未做目录约束 | 越界读 / 任意写（局域网被攻破时更严重） | 统一 `_require_media_path()`：必须落在成品/数据/临时目录（解析符号链接后），否则 403；输出强制 `path_is_inside_output` + 拒 `..` | `test_v4_audit.py::test_media_path_endpoints_reject_outside_paths` |
| 20 | `app/model_center.py` + `app/downloader.py` | `hf_model_files(repo_id)` 未校验仓库名（可注入 `../`、query）；`start_download` 接受任意 URL scheme；`download_with_resume` 不检查 scheme | SSRF/本地文件 scheme 注入 | `validate_repo_id()` 正则 + 拒 `..`；`validate_download_url()` 只许 http/https；server `hf-files` 对 `ValueError` 返回 400 | `test_v4_audit.py::test_model_center_rejects_bad_repo_and_url` |
| 21 | `app/lora_library.py` `validate_stack` + `app/workflows.py` `normalize_loras` | `float("abc")` 未捕获 | 校验接口 500；出图工作流构造崩 | 容错为 0.8 并给 warning | `test_v4_audit.py::test_lora_validate_stack_tolerates_non_numeric_strength` |
| 22 | `app/server.py` 成片导出 | `Content-Disposition` 直接拼 URL 里的 pid | 头注入风险 | 文件名只保留 `[A-Za-z0-9_-]` | 既有导出测试 + 代码审查 |
| 23 | `app/comfy_client.py` + `app/jobs.py` `ComfyFacade` | ComfyUI v0.50.0 起不带 `/api` 前缀调用 API 路由会打弃用警告；`has_node/choices` 绕过客户端直连 | 新版刷警告；前缀策略不统一 | `ComfyClient._request()` 先试 `/api/...`，404 自动回退无前缀并记住；新增 `object_info()`；`has_node/choices` 优先用它（测试替身兼容旧字段） | `test_v4_audit.py::test_comfy_client_api_prefix_and_legacy_fallback` |
| 24 | `app/static/app.js` | 大量事件处理里的 `async` 调用没有 catch，被拒绝时静默失败；`btnSbSave` 里先 `state.sbDraft = true` 再 `sbEnsureProject()` → 每次保存新建重复工程；post 队列 op 名未转义 | 用户看不到报错；工程越存越多；XSS 面 | 全局 `unhandledrejection` → toast；删掉 `sbDraft = true`（只在拆分新剧本时设一次）；op 名 `esc()`；v4 新代码统一 `esc()` | `test_v4_frontend_backend.py::test_frontend_v4_features_code_checks` |
| 25 | `packaging/lowvram_studio.spec` | `hiddenimports` 只有 `app` 和 `app.server`，v2/v3 新增模块全靠隐式导入 | PyInstaller 打包后可能 `ModuleNotFoundError` | 显式列出全部 `app.*` 子模块（含 v4 新模块） | `test_v4_frontend_backend.py::test_spec_hiddenimports_cover_all_app_modules_and_v4` |
| 26 | `requirements.txt` / CI 测试 | 未声明 PyYAML，workflow 从未真解析过 | YAML 写错要到 GitHub 上才报 | 加 `PyYAML>=6.0`（测试依赖）+ 真实 `yaml.safe_load` 校验测试 | `test_v4_frontend_backend.py::test_github_workflows_parse_as_yaml` |

**安全检查结论（审计后）**
- LAN 鉴权中间件覆盖全部 `/api/*` 路由（除 `/api/remote/login`）：`test_v4_audit.py::test_lan_auth_middleware_covers_all_api_routes`
  逐一枚举 `app.routes` 里 60+ 个 /api 端点，从非回环地址、无令牌请求全部 **401**；`/api/v2/bridge/*` 有独立鉴权（非回环 403/503）。v4 新增的 projects / wildcards / backup 全部挂在 `/api/v2/*` 下，天然被覆盖。
- `index.html` 仍然 **零外链**（无 `http://` / `https://` / CDN），对比滑块、命令面板全部本地 CSS/JS。
- 备份恢复：zip slip（`../`、绝对路径、反斜杠、盘符）、符号链接条目、白名单外文件（如 `app/server.py`）、SHA-256 篡改、zip 炸弹（条目数/总大小上限）全部被拦截并有测试。

**额外发现（静态检查抓到）**：`.github/workflows/ci.yml` 有一行 step 名字含未加引号的 `https:`（`- name: 仓库干净性检查（不允许 https: 之类残留、config.local.json）`），真实 YAML 解析直接 `ScannerError`——GitHub Actions 也无法接受这个 workflow。已改成带引号的字符串，并在 `test_v4_frontend_backend.py::test_github_workflows_parse_as_yaml` 里用 `yaml.safe_load` 真实校验。

---

## 二、第五轮精选调研（2026-12-30，一次简短 `web_search` 核实）

| 发现 | 来源/日期 | 对我们的影响与处理 |
| --- | --- | --- |
| ComfyUI **v0.50.0**（2026-12-22/23） | ComfyUI GitHub Releases / changelog | ① 不带 `/api` 前缀调用 API 路由会打一次弃用警告 → 已改 `ComfyClient` 优先 `/api`（带自动回退）；② transformers 从 ComfyUI 环境移除改用 tokenizers → 工作台不依赖它（WD14/Florence 走独立 onnxruntime，不装 transformers，已在 v2 文档写明），无影响；③ 新增 ForecastCache、Kandinsky ImageSR 2.0 等特性，本期不接入（未验证，不写进默认工作流）。 |
| `--disable-api-nodes` 在 **v0.47.0（2026-12-01）** 起弃用，官方改用 `--disable-partner-nodes`（或 `--offline`） | ComfyUI v0.47.0 changelog | 环境医生新增解析与警告/建议（Bug #11），不自动改用户参数。 |
| v0.48.0 MiniMax H3「上下文窗口顺序采样」与 MLP chunking 降低峰值显存 | ComfyUI v0.48.0 changelog | 属 ComfyUI 侧 H3 节点优化；工作台的视频走 WanGP，不适用；未验证，未写入 WanGP 参数。 |
| WanGP 12 月最后一周无影响我们 CLI 口径的新坑 | WanGP releases（本次搜索未见 12 月末破坏性变更） | 维持 v3 口径：`--profile 4/4.5/5`、`--quantize-transformer`、`--attention sdpa`，全部标「等本机实测」。 |

> 说明：本次为「轻度调研加餐」，以上只做**已核实口径的代码修正**（/api 前缀、`--disable-api-nodes`），未采信未经验证的新参数。

---

## 三、v4.0.0 新功能（全部有测试，零空壳）

1. **多项目工作区** `app/projects.py`（`/api/v2/projects*`，前端「📁 项目」页 + 顶栏项目下拉）：按项目隔离参考图（只记路径）、角色卡引用、提示词模板、项目通配符与变量、成片工程引用、画廊标签/星级/备注；新建 / 切换 / 归档（归档当前项目自动切走）/ 删除（仅删元数据）/ 导出项目摘要 JSON。**不移动、不删除任何原有成品文件**。测试：`tests/test_v4_projects.py`（6 条）。
2. **提示词通配符 & 动态组合引擎** `app/wildcards.py`（`/api/v2/wildcards*`，生图/生视频/成片/矩阵四个入口打通）：`{a|b|c}` 随机（显式种子可复现）/ 顺序 / 笛卡尔展开（带硬上限与明确报错，绝不悄悄截断）；本地 `.txt` 词库（数据目录 `wildcards/` 或设置 `wildcards.dir`）；变量 `{角色}` `{风格}`（成片里自动取角色卡名与风格）；未知 `{标记}` 原样保留并列在 `unresolved`；自引用变量 200 层上限保护。测试：`tests/test_v4_wildcards.py`（17 条）。
3. **画廊升级** `app/gallery.py` + 前端：自定义标签、1–5 星评分、备注；关键词 / 模型 / 模板 / 日期范围 / 收藏 / 仅图或仅视频 / 标签 / 最低星级多维组合检索 + 排序 + 分页（每页 24/48/96）；**前后对比滑块（Before/After Split Slider）** 纯 CSS/JS 零外链：`clip-path` 分割 + `range` 可鼠标拖动也可 Tab 聚焦后键盘 ←→（步长 1%），用于画廊任选两图 A/B 参数对比、生图结果 A/B 两组对比、放大/后处理图「↔ 对比原图」。测试：`tests/test_v4_gallery_search.py`（8 条）+ 前端静态检查。
4. **全局 `Ctrl+K` / `⌘K` 命令面板 & 快捷键**（`index.html` + `app.js` + `style.css`）：跳转全部页签、切新手/进阶、切换项目、查显存、释放显存 `/free`、打开原版 ComfyUI、运行环境医生、创建脱敏备份、用模板生图；输入关键词追加「在画廊搜索 / 在 LoRA 库搜索」；斜杠命令 `/free` `/vram` `/comfy` `/mode` `/project 词` `/gallery 词` `/lora 词` `/template 词`；↑↓ 选择、Enter 执行、Esc 关闭；`preventDefault` 不往文本框打字符，文本框里也不抢 Esc。
5. **配置与工程备份 / 恢复中心** `app/backup_center.py`（`/api/v2/backup/*`，设置页卡片）：zip 备份配置（**默认脱敏**清空 HF Token / Civitai Key / 桥接 Token / 局域网密码哈希并列出 `redacted_keys`；含密钥备份需二次确认并醒目标注「仅限本机保存，不要外发」）、提示词库/角色卡、LoRA 收藏备注、通配符词库、成片工程、项目索引；带 `manifest.json` 与逐文件 SHA-256；恢复前完整性校验 + 路径穿越/符号链接/白名单/zip 炸弹拦截 + **自动创建当前状态回滚点**；脱敏备份恢复时密钥沿用当前值，不会把 API Key 清空。测试：`tests/test_v4_backup.py`（8 条）。
6. 版本号、README/REPORT/THIRD_PARTY_NOTICES/spec/诊断包统一到 **4.0.0**。

---

## 四、验证结果（沙盒实测）

- `python3 -m pytest -q` → **369 passed**（旧 298 条全部保留通过 + v4 新增 71 条：审计回归 23 / 通配符 17 / 项目 6 / 画廊检索 8 / 备份恢复 8 / 前端·CI·静态 9；另 2 个旧测试文件只更新了版本号断言 3.0.0→4.0.0）。
- `node --check app/static/app.js` → 通过。
- 前端↔后端路由对齐：`app.js` 里全部 `/api/...` 字面量在 `server.py` 真实路由中存在。
- `.github/workflows/*.yml` 真实 `yaml.safe_load` 通过。
- `.bat` 无 BOM/UTF-8/全 CRLF/`chcp 65001`/零删除命令；`.ps1` 带 BOM/全 CRLF/零删除命令。
- 打包：确定性（两次打包 SHA-256 一致）、解压到全新空目录复跑全套 pytest 全绿 + `sha256sum -c SHA256SUMS.txt` 全 OK。

**未验证边界（如实声明）**：所有 Windows / RTX 5070 8GB / 真实 ComfyUI / WanGP / TTS / ACE-Step 权重 / PyInstaller 打包路径均未在本机实测；ComfyUI v0.50.0 的 `/api` 前缀行为依据官方 changelog 与 Mock 传输层测试，不等同于真机联调。
