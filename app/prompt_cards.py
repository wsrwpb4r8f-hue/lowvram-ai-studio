"""内置 32 张全链路提示词卡片（v4.3.0，源自 mini-app `ai-prompt-deck` 的 BUILTIN 数据）。

五大类（原文照搬、未改字）：
- image 生图 8 张（FLUX.2/3 Klein 官方散文写法）
- camera 运镜 10 张（MiniMax H3 / FastH3-Omni：Loop Forge + GASP + Reactor + Leadde）
- comic 漫剧 7 张（AI 漫剧导演分镜 + 工业规范）
- audio 声音对白 5 张（对白 / 配音 / 字幕节奏 / BGM）
- guide 秘籍 2 张（FLUX Klein 铁律、H3 实测避坑）

只读模块：不写文件、不联网；每张卡片带 `fill_target`（对应前端提示词框的 DOM id），
供前端「一键填入」用。API 见 server.py 的 GET /api/v2/prompt-cards。
"""
from __future__ import annotations

import copy

SCHEMA = "lowvram-prompt-cards/4.3"
SOURCE = "mini-apps/ai-prompt-deck/index.html"

CAT_ORDER = ("image", "camera", "comic", "audio", "guide")
CAT_LABELS: dict[str, str] = {
    "image": "生图",
    "camera": "运镜",
    "comic": "漫剧",
    "audio": "声音对白",
    "guide": "秘籍",
}

# 前端可一键填入的目标框（src = 提示词卡片里的 fill_target）
FILL_TARGETS: dict[str, dict[str, str]] = {
    "imgPrompt": {"tab": "image", "label": "填入生图提示词框"},
    "vidPrompt": {"tab": "video", "label": "填入生视频提示词框"},
    "sbScript": {"tab": "storyboard", "label": "填入成片剧本框"},
    "auInstruct": {"tab": "audio", "label": "填入配音语气指令"},
    "auBgmPrompt": {"tab": "audio", "label": "填入 BGM 描述"},
}

PROMPT_CARDS: list[dict] = [
    {
        'id': 'img-real-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '胶片写实咖啡馆人像',
        'param': '1024×1024 · 16步 · Kodak Portra 400',
        'prompt': 'A young East Asian woman in her mid-twenties with loose shoulder-length dark hair sits by a tall cafe window, chin resting lightly on one hand as she looks off-frame with a calm half-smile. Soft overcast morning daylight streams from the left, illuminating natural skin texture, stray hair strands, and steam curling from a ceramic cup on the worn walnut table. Shot on Kodak Portra 400, 85mm f/1.8, eye-level rule-of-thirds composition with creamy bokeh background. Style: intimate editorial portrait. Mood: quiet, warm, unposed.',
        'note': 'BFL 官方推荐：主体前置 + 40-70词小说式散文 + 写明光源方向 + 末尾 Style/Mood，去掉 masterpiece 等空词。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-cin-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '电影感雨夜街景（首帧母版）',
        'param': '1024×1024 · 16步 · Sony A7IV 35mm',
        'prompt': 'A quiet rain-soaked East Asian side street at 2 a.m., wet dark asphalt reflecting warm amber shop signs and cool cyan vending-machine glow. A lone figure in a charcoal trench coat holding a clear umbrella walks away down the center corridor toward misty distant streetlights, puddles rippling softly beneath each step. Shot on Sony A7IV, 35mm f/1.4, low eye-level perspective with strong leading lines and subtle atmospheric haze. Style: grounded Neo-Noir film still. Mood: solitary, atmospheric.',
        'note': '专为 FastH3-Omni 首帧优化：街道纵深+清晰背影主体，后续接「一镜到底跟拍」或「缓慢推近」极稳。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-digicam-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '2000s 复古闪光抓拍',
        'param': '1024×1024 · 16步 · Y2K Digicam',
        'prompt': 'A candid nighttime street snapshot of two young friends laughing beside a convenience store doorway, lit by harsh direct on-camera flash that casts crisp dark shadows behind them and catches shiny vinyl jackets and glass reflections. Slight early-digital sensor noise, subtle warm-green fluorescent ambient spill from inside the store. Shot on early 2000s compact digicam, 28mm wide framing, slightly tilted spontaneous composition. Style: raw Y2K flash photography. Mood: nostalgic, lively, authentic.',
        'note': '来自 FLUX 3 官方样式指南：用具体硬件质感（direct flash + sensor noise）比写 “vintage” 强十倍。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-anime-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '通透日系黄昏天台',
        'param': '1024×1024 · 16步 · 漫剧封面/首镜',
        'prompt': 'A clean modern anime illustration of a high-school rooftop overlooking a coastal town at golden hour. A girl in a crisp navy-and-white sailor uniform stands near the chain-link fence with her hand resting on the rail, breeze lifting her hair and skirt hem. Low amber sunlight backlights the edges of her hair and flashes off distant ocean water while towering warm cumulus clouds fill the pale blue sky. Delicate lineart, painterly sky shading, balanced off-center composition. Style: theatrical Japanese animation still. Mood: bittersweet, luminous.',
        'note': '漫剧开场高颜值母版，配色干净无文字，适合当「微手持呼吸感」首帧。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-guo-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '国风仙侠晨雾竹林',
        'param': '1024×1024 · 16步 · 国风首帧',
        'prompt': 'A lone young swordsman in flowing ivory silk robes with an antique silver hair crown stands motionless along a mossy stone path inside a misty bamboo forest at dawn. Pale golden sunbeams slice diagonally through layered fog, illuminating dew on bamboo leaves and faint floating pollen. Wide cinematic composition with dense foreground bamboo framing the left edge, cool jade shadows contrasting warm morning haze. Style: refined Chinese xianxia ink-painterly realism. Mood: serene, poetic, poised.',
        'note': '刻意留出前景竹叶做遮挡层，交给 H3 做「环绕」或「升降」时视差层次极强。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-eco-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '电商产品棚拍（含 HEX 锁色）',
        'param': '1024×1024 · 16步 · Hasselblad 80mm',
        'prompt': 'Commercial minimalist studio photograph of a matte sage-green #8A9A86 ceramic pour-over coffee carafe resting on a honed cream travertine stone plinth. Crisp directional morning sunlight from the right casts a clean soft-edged diagonal shadow across a seamless warm off-white backdrop, highlighting subtle micro-speckled clay texture and gentle rim reflections. Shot on Hasselblad X2D, 80mm lens, f/5.6, generous negative space above for copy overlay. Style: luxury lifestyle editorial product photography. Mood: calm, tactile, refined.',
        'note': 'BFL 官方技巧：Klein 原生支持在提示词里直接写 #8A9A86 这类 HEX 色号精确锁色！',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-sheet-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '角色三视图锁脸母版',
        'param': '1024×1024 · 16步 · 漫剧资产',
        'prompt': 'Clean character turnaround reference sheet on a flat neutral light-gray studio backdrop, showing the exact same young male detective from three angles side by side: front view, side profile, and back view. Short tousled black hair with parted bangs, sharp dark eyebrows, charcoal wool coat #2D3138 over a white shirt and loose burgundy tie, leather watch on left wrist. Even flat studio lighting with zero harsh shadows, consistent height, proportions, and facial features across all three panels. Style: crisp semi-realistic graphic novel design sheet.',
        'note': '漫剧开拍第 1 步必跑：先出锁脸三视图再进多镜生成，避免换镜头就换脸。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'img-prop-1',
        'cat': 'image',
        'cat_label': '生图',
        'title': '暗调悬疑单光源静物',
        'param': '1024×1024 · 16步 · 伏笔特写',
        'prompt': 'High-contrast suspense still of an old wooden desk inside a dimly lit study at night, illuminated solely by a warm brass desk lamp from the upper left while deep teal-slate shadows swallow the background corners. A single yellowed envelope with a cracked dark-red wax seal rests beside a vintage fountain pen and an open pocket watch, fine dust suspended in the narrow cone of light. Shot on 35mm film, 50mm f/2.0, tight top-angle composition, zero readable text. Style: grounded thriller cinematography. Mood: tense, secretive.',
        'note': '严禁要求生成中文文字！重要信件留白或用蜡封替代，需要字后期叠。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'cam-dolly-in',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '缓慢推近（Dolly In）',
        'param': '832×480 · 124帧 · 8~20步 · 单一物理动作',
        'prompt': 'One continuous shot, no cuts. Camera rule, highest priority: eye-level medium shot slowly pushing forward straight toward the subject face over the full duration, decelerating gently into a tight close-up and holding steady for the final second. Keep subject face, hair, and outfit identical to the reference frame while allowing natural blinking and calm breathing. Focus stays locked on the eyes as the background softly separates. Overall soundscape: subtle room tone and quiet natural ambiance.',
        'note': 'Loop Forge 实测：想看清明显运镜幅度，别用 4 步 turbo；8 步起稳，复杂大运动建议试 16–20 步。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-pull-out',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '电影拉远（Aerial / Pull Back）',
        'param': '832×480 · 124帧 · 8步 · profile 4',
        'prompt': 'One continuous shot, no cuts. Camera starts on the exact opening frame close to the subject and glides smoothly backward along a straight horizontal track, gradually revealing the full surrounding street and architecture until settling into a wide establishing composition and holding for 1.5 seconds. Subject posture and clothing remain consistent while distant foliage, clouds, or traffic move subtly. Soundscape: widening open-air ambient sound matching the space.',
        'note': '正向可测约束：写清从起点到终点并「hold for 1.5 seconds」，防止 H3 冲过头。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-pan',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '匀速横移揭示（Truck / Pan Reveal）',
        'param': '832×480 · 124帧 · 8步 · profile 4',
        'prompt': 'One continuous shot, no cuts. Camera remains at fixed chest height and trucks smoothly rightward parallel to the scene, passing behind a subtle foreground edge to create strong multi-layer parallax between foreground, subject, and background. Subject stays sharply framed on the left third as the camera slows to a clean stop. Forbidden: unplanned cuts or zooming. Soundscape: gentle natural environment ambience.',
        'note': 'GASP 技巧：前景遮挡物（柱子/树叶）能让横移显得极度丝滑真实。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-orbit',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '半环绕运镜（180° Orbit Arc）',
        'param': '832×480 · 124帧 · 8~20步 · 稳妥防崩',
        'prompt': 'One continuous shot, no cuts. Smooth stabilized camera arcs steadily halfway around the centered subject from front-left to front-right at constant distance and eye level, keeping the subject at approximately the same size in frame throughout. Background rotates with crisp parallax while lighting direction stays physically consistent on the face and clothing. Decelerates to rest in the final second. Soundscape: light natural breeze and quiet atmosphere.',
        'note': 'Leadde 社区实测：用正向描述 “same size in frame” 比反复写 “do not zoom” 更有效！',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-crane',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '俯拍升起（Crane / Jib Rise）',
        'param': '832×480 · 124帧 · 8步 · profile 4',
        'prompt': 'One continuous shot, no cuts. Camera begins near eye level on the reference frame and rises smoothly upward along a vertical crane path while tilting gently downward to keep the subject anchored in the lower center frame, revealing the wider rooftop, courtyard, or skyline below. Motion eases smoothly into a steady elevated hold for the last second. Forbidden: abrupt eye-level snapback. Soundscape: soft rising wind ambience.',
        'note': 'GASP 反漂移：写明 “Forbidden: abrupt eye-level snapback”，防止 H3 把俯拍拉回平视。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-track',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '一镜到底跟拍（Steadicam Follow）',
        'param': '832×480 · 124帧 · 8步 · profile 4',
        'prompt': 'One continuous Steadicam tracking shot, no cuts. Camera glides steadily behind the walking subject at constant shoulder-distance, matching pace as fabric hems sway naturally with each stride and wet ground catches passing reflections. Foreground lampposts drift past frame edges to reinforce forward motion. Camera holds steady distance until the subject slows down near the end. Soundscape: rhythmic footsteps on pavement and ambient rain or wind.',
        'note': '把「人物走位」和「机位跟随」放同一条时间线，写清物理反馈（衣摆/反光/脚步声）。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-vertigo',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '希区柯克变焦（Dolly Zoom）',
        'param': '832×480 · 124帧 · 16~20步效果最佳',
        'prompt': 'One continuous shot, no cuts. Camera physically moves straight backward while the lens continuously zooms inward so the subject remains approximately the exact same size and height in center frame while the hallway and distant walls visibly stretch and rush backward behind them, creating intense psychological tension. Subtle tense stillness in the subject with only slight eye widening and breath pause. Soundscape: muted room silence with a faint low resonant hum.',
        'note': 'Loop Forge 关键结论：H3 没有内置变焦按钮，必须把「机位后退 + 镜头拉近 + 主体大小不变」拆成物理句子！',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-breath',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '微手持呼吸感（静图微动最稳）',
        'param': '832×480 · 124帧 · 8步 · 低风险首选',
        'prompt': 'One continuous shot, no cuts. Subtle organic handheld camera held at eye level with very gentle breathing micro-sway, maintaining stable framing on the opening image. Subject exhibits lifelike micro-movements: a calm slow blink, soft chest rise on exhale, delicate wind stirring loose hair strands and fabric edges while background lights shimmer subtly. Soundscape: intimate quiet natural ambiance.',
        'note': '日常给 flux3 美图赋予“活起来”质感的第一首选，几乎零变形、出片最像实拍。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-rack-focus',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '焦点转移（Rack Focus）',
        'param': '832×480 · 124帧 · 8~16步 · 叙事利器',
        'prompt': 'One continuous static shot on a locked tripod, no cuts. Shallow depth of field: the first half holds sharp focus on a foreground detail (hand, cup, or prop) while the background character stays softly blurred; smoothly between 2.0s and 3.5s, focus racks forward to lock razor-sharp onto the background subject face as they turn or look up, holding crisp focus to the end. Soundscape: quiet ambient sound with a faint crisp foley cue at the rack moment.',
        'note': '极低崩脸风险！靠虚实切换就能制造极强的电影叙事张力。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cam-fpv-pass',
        'cat': 'camera',
        'cat_label': '运镜',
        'title': '遮挡穿镜（FPV / 连续物理路径）',
        'param': '832×480 · 124帧 · 16~20步 · 进阶玩法',
        'prompt': 'One continuous shot, no cuts. Camera rule: smooth low gliding lens path without cutting. 0-2s: lens drifts steadily over the foreground table surface toward the doorway. 2-4s: passes closely beside the doorframe using it as a brief foreground occluder. 4-5s: emerges smoothly into the brightly lit space beyond and decelerates to a steady hold on the subject. Soundscape: continuous spatial ambience shifting from muffled interior to open room.',
        'note': 'GASP 连续路径公式：写清 0-2s / 2-4s / 4-5s 经过什么物体、在哪停稳。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'cmc-urban',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '都市反转 · 4 镜工业版',
        'param': '9:16 竖屏 · 轴线锁死 · 零废词',
        'prompt': '【固定资产锁】男主：27岁黑短发微侧分、炭灰羊毛大衣 #2D3138、左手银腕表、声线偏冷语速慢。画风：韩漫厚涂强冷暖反差。\n镜1（ENV/中景·平视·微手持）：宴会厅暖黄灯下，男主站在画面左前1/3低头看手机，周围宾客窃笑指点。无字留白。\n镜2（EMO/特写·缓推）：右手拇指划亮屏幕，冷白光照亮眉骨，眼睑微抬、下颌收紧。台词（≤12字）："刚才谁说我买不起？"\n镜3（IMPACT/近景·希区柯克）：对面反派举杯的手僵在半空，瞳孔骤缩、唇线微颤。无心理描写只写微表情。\n镜4（RELATION/全景·拉远）：男主转身背对人群迈向大门，大衣下摆滞后轻摆，全场安静。',
        'note': '每镜一个主目的（ENV/EMO/IMPACT/RELATION），绝不写“心里一沉/震撼”，全靠可见动作与微表情。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'cmc-xianxia',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '国风仙侠 · 4 镜拔剑链',
        'param': '9:16 竖屏 · 接触链防穿模',
        'prompt': '【固定资产锁】青年剑客：25岁长发半束银冠、月白窄袖道袍、左腰佩青铜长剑。画风：国风水墨厚涂，冷青竹雾配晨曦金光。\n镜1（ENV/远景·俯拍升起）：黎明竹林云海间青石山门显现，前景竹叶虚化遮挡。\n镜2（INTRO/中景·一镜跟拍）：剑客自东向西缓行于湿润青石廊，衣摆微扬，停步在石阶前。\n镜3（ACTION/近景·半环绕）：右手掌靠近剑柄→五指握紧→手腕微转→发力抽剑三寸，青色金属反光掠过。\n镜4（EMO/特写·缓推）：剑客抬眼直视镜头，风吹鬓发微动，剑穗轻摆。留 1 秒定格收尾。',
        'note': '遵循「靠近→接触→抓稳→施力」五步接触链，防止手穿剑柄或跳帧！',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'cmc-campus',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '校园甜宠 · 3 镜轴线版',
        'param': '9:16 竖屏 · 正反打不越轴',
        'prompt': '【固定资产锁】女主：白衬衫深蓝百褶裙、齐肩棕发配细发卡；男主：敞开深蓝校服外套、黑色短发。画风：明亮日系动画黄昏金光。\n镜1（ENV/全景·匀速右移）：放学空教室白色窗帘被晚风吹起，粉笔尘在斜射金光里飘浮。\n镜2（RELATION/中近景·微手持）：女主居画面左侧面向右方，转头轻笑并伸手递出一只白色耳机（A看右）。\n镜3（EMO/中近景·缓推）：男主居画面右侧面向左方接过耳机，嘴角微微上扬、耳尖微红（B看左，严守视线轴线）。台词："一起听？"',
        'note': '轴线铁律：A 看画面右，切到 B 必须看画面左；台词 ≤ 30 字且每秒 4–5 字以内。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'cmc-suspense',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '悬疑惊悚 · 3 镜单光源',
        'param': '9:16 竖屏 · 伏笔节奏',
        'prompt': '【固定资产锁】主角：深灰连帽卫衣、黑短发、右手握暖光小手电。画风：低饱和青灰暗调写实漫剧，单暖色点光源。\n镜1（ENV/中景·缓跟）：空荡走廊尽头木门半开，头顶冷白灯管轻微闪烁。\n镜2（ACTION/近景·缓推）：左手缓慢推门，门轴轻响，主角停步胸腔明显起伏、手电光束轻微晃动。\n镜3（IMPACT/特写·焦点转移）：焦点从抖动的手指平顺移到桌上泛黄蜡封信封（无可读文字，留空后期加字）。',
        'note': '结尾切黑留 0.5 秒静音，把悬念钩子留到下一集。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'cmc-char-gen',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '漫剧角色卡生成指令（喂大模型用）',
        'param': '前置资产 · 解决换镜换脸',
        'prompt': '你是角色设定师。请根据剧本为每个出场角色生成「一致性锚点卡」，字段固定不许增删：\n姓名｜年龄感｜体型｜发型（刘海/长度/发色）｜服装（款式/主辅配色 HEX）｜标志配饰｜表情基线｜一句话视觉锚点｜一句话声音锚点｜必须避免的特征。\n最后输出一段 50–70 词英文 FLUX Klein 散文描述，用于先生成该角色正面/侧面/背面三视图。',
        'note': '来源 dk-plus 2026 规范：先锁「视觉锚点 + 声音锚点」，所有镜头复用同一段不改字。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'cmc-audit',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '批量出图审片清单（防穿帮）',
        'param': '后期质检 · 逐镜打勾',
        'prompt': '对照角色卡与分镜表逐镜只列问题（按严重度排序，不写表扬）：\n1. 外形一致性：脸型/发型/服装/配饰差异\n2. 手部与持物接触是否穿模\n3. 画面内是否意外出现乱码中文字符\n4. 站位、视线轴线、光源方向是否与上一镜冲突\n5. 上一镜 Final State 与本镜 Initial State 能否连上',
        'note': '超过 10 镜必做一张 6 列台账（镜号/位置/朝向/持物/主光/备注），防第 3 集剑突然换手。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'aud-h3-sync',
        'cat': 'audio',
        'cat_label': '声音',
        'title': 'FastH3-Omni 音画一体三轨模板',
        'param': '原生音视频同步 · Leadde / 官方结构',
        'prompt': 'integrated_multimodal_description: Medium close-up at eye level in a quiet rain-streaked cafe. A young woman sets a ceramic cup onto the saucer with a crisp clink, glances up, and speaks calmly in a soft low voice: "We should leave before midnight." Rain taps steadily against the glass behind her.\noverall_soundscape: soft steady rainfall on window glass, distant low city hum, crisp ceramic clink.\nnon_diegetic_music: none (or subtle slow felt piano, very low volume).',
        'note': '官方三轨分离：画面对白 / 环境物理声 / 观众背景乐分开写，避免声音糊成一团。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
    {
        'id': 'aud-tts-emotion',
        'cat': 'audio',
        'cat_label': '声音',
        'title': '配音 / TTS 语气与停顿卡',
        'param': '适配 Qwen3-TTS / Kokoro / 配音导演',
        'prompt': '【角色声线锁】音色：偏冷清中低音｜语速：正常偏慢（约4字/秒）｜吐字清晰，句尾微收。\n【情绪指令】平静克制，不喊不吼；关键反转前停顿 0.4 秒。\n【台词示例】"……你刚才说，<停0.4s> 这张表，是谁改的？"',
        'note': '漫剧最忌全程高声念经！控制 4–5 字/秒、单镜台词 ≤30 字，情绪反差靠停顿和降音量。',
        'fill_target': 'auInstruct',
        'fill_target_label': '填入配音语气指令',
        'fill_tab': 'audio',
    },
    {
        'id': 'aud-hook-3s',
        'cat': 'audio',
        'cat_label': '声音',
        'title': '短剧黄金 3 秒钩子对白公式',
        'param': '开篇留存 · 3 种高赞句型',
        'prompt': '1. 反差压制型："别跪了，我刚才只是签了个字，还没决定救不救你。"\n2. 悬念揭秘型："这封信上的邮戳……是三年后。"\n3. 利益倒置型："你花三百万买的画，昨晚刚从我储物间搬出去。"\n规则：前 3 秒必须出现「异常信息 + 情绪冲突」，零寒暄、零背景铺垫。',
        'note': '把对白压短到 12–18 字，正好卡进 3–4 秒首镜，完播率高一截。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'aud-sub-rhythm',
        'cat': 'audio',
        'cat_label': '声音',
        'title': '字幕节奏 & 静音留白剪辑卡',
        'param': 'ffmpeg 后期 / 竖屏漫剧通用',
        'prompt': '1. 字幕断句：每行 ≤12 个汉字，最多两行；不切碎固定词组。\n2. 出入点：对白开口前 0.1s 亮字，说完多留 0.25s 再隐。\n3. BGM 压低（ducking）：有人说话时压到 -18～-22dB，无台词转场回升。\n4. 爆点留白：反转/惊吓镜前一拍抽掉 BGM，留 0.4–0.5s 纯环境音或绝对静音。',
        'note': '配合工作台 v4.2.0 内置 ffmpeg `loudnorm -16 LUFS` 混音使用，听感立刻像成片。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'aud-bgm-prompts',
        'cat': 'audio',
        'cat_label': '声音',
        'title': 'BGM 氛围提示词速查（4 种题材）',
        'param': '配乐情绪 · 适配本地/AI 配乐',
        'prompt': '都市反转：minimal dark electronic pulse, subtle sub-bass, tense modern corporate thriller build, clean slow tempo 85 bpm, no vocals\n国风仙侠：ethereal Chinese guzheng and xiao flute over soft atmospheric strings, misty mountain dawn mood, peaceful and spacious, no vocals\n校园甜宠：warm acoustic guitar fingerpicking with light felt piano, sunny golden hour nostalgia, gentle 95 bpm, no vocals\n悬疑惊悚：sparse dissonant cello drone, faint clockwork tick, distant hollow ambience, slow rising tension, no vocals',
        'note': '务必加 “no vocals”，否则配乐人声会跟你的对白/旁白打架。',
        'fill_target': 'auBgmPrompt',
        'fill_target_label': '填入 BGM 描述',
        'fill_tab': 'audio',
    },
    {
        'id': 'cmc-ledger-6col',
        'cat': 'comic',
        'cat_label': '漫剧',
        'title': '全片一致性 6 列台账模板',
        'param': '超过 10 镜必用 · 防穿帮',
        'prompt': '镜号 | 人物位置（用参照物） | 朝向/视线 | 持物状态 | 主光源方向/色温 | 备注/状态变化\n01 | 男主在木门内侧 | 面向右看窗 | 右手握手机(亮) | 左侧冷白窗光 | 开场锚点\n02 | 同上，近景切镜 | 视线右→下 | 右手拇指滑动 | 屏幕冷光补脸 | 承接01\n规则：每写完一镜就填一行；下一镜开写前先核对上一行，防止道具换手/光向突变。',
        'note': 'AI 漫剧导演 Skill 强调：记忆不可靠，表格可靠。',
        'fill_target': 'sbScript',
        'fill_target_label': '填入成片剧本框',
        'fill_tab': 'storyboard',
    },
    {
        'id': 'guide-klein',
        'cat': 'guide',
        'cat_label': '秘籍',
        'title': 'FLUX Klein 官方 5 条铁律',
        'param': 'BFL 官方文档 · 2026',
        'prompt': '1. 不堆标签，写 40–70 词小说式散文（Klein 无自带扩写，你写啥它收啥）。\n2. 语序：主体前置 → 光线（光源/方向/软硬/色温）→ 构图景深 → 末尾加 Style: ... Mood: ...\n3. 用真实相机/胶片名（Kodak Portra 400 / Sony A7IV 35mm / Hasselblad 80mm）代替 masterpiece / professional。\n4. 支持直接写 #HEX 色号精确锁配色。\n5. 绝不同时写相互冲突的风格（如“写实摄影 + 水彩”）。',
        'note': '来源：docs.bfl.ai / docs.bfl.ml / fal.ai Klein 指南。',
        'fill_target': 'imgPrompt',
        'fill_target_label': '填入生图提示词框',
        'fill_tab': 'image',
    },
    {
        'id': 'guide-h3',
        'cat': 'guide',
        'cat_label': '秘籍',
        'title': 'MiniMax H3 / FastH3 实测 6 坑',
        'param': 'Loop Forge 100+ 实测 + GASP',
        'prompt': '1. 4步 turbo 几乎压死运镜！想要明显运镜幅度用 8步起步，大片级运动试 16–20步 + ≥124帧。\n2. 别写 cinematic/dynamic 等愿望词，改写成“机位怎么物理移动+停在哪”。\n3. 镜头焦段词（8mm vs 50mm）对 H3 几乎无区别；背景参考图会把运镜幅度砍半。\n4. 防切镜必加：One continuous shot, no cuts. 并写出终点停稳 1–2 秒。\n5. 防变焦用正向描述：“subject remains the same size in frame”，少用否定句。\n6. 视觉强度预算：70%+ 用稳镜，短片最多 3–5 个大爆点镜，不连续放两个。',
        'note': '来源：Loop Forge / GASP / Reactor / Leadde / AI 漫剧导演 Skill（2026-09~11）。',
        'fill_target': 'vidPrompt',
        'fill_target_label': '填入生视频提示词框',
        'fill_tab': 'video',
    },
]


CARDS_BY_ID = {c["id"]: c for c in PROMPT_CARDS}


def list_cards(cat: str | None = None, q: str | None = None) -> list[dict]:
    """返回深拷贝的卡片列表；cat 传空返回全部，非法分类抛 KeyError；q 在标题/提示词/备注里做子串搜索。"""
    if cat not in (None, ""):
        if cat not in CAT_LABELS:
            raise KeyError(f"没有这个分类：{cat}（可用：{'、'.join(CAT_ORDER)}）")
    kw = str(q or "").strip().lower()
    out = []
    for c in PROMPT_CARDS:
        if cat and c["cat"] != cat:
            continue
        if kw:
            hay = f"{c['id']} {c['title']} {c['param']} {c['prompt']} {c['note']}".lower()
            if kw not in hay:
                continue
        out.append(copy.deepcopy(c))
    return out


def get_card(card_id: str) -> dict:
    cid = str(card_id or "").strip()
    if cid not in CARDS_BY_ID:
        raise KeyError(f"没有这张提示词卡片：{cid or '（空）'}")
    return copy.deepcopy(CARDS_BY_ID[cid])


def categories() -> list[dict]:
    counts = {k: 0 for k in CAT_ORDER}
    for c in PROMPT_CARDS:
        counts[c["cat"]] += 1
    return [{"id": k, "label": CAT_LABELS[k], "count": counts[k]} for k in CAT_ORDER]


def summary() -> dict:
    return {
        "schema": SCHEMA,
        "source": SOURCE,
        "total": len(PROMPT_CARDS),
        "categories": categories(),
        "fill_targets": copy.deepcopy(FILL_TARGETS),
        "readonly": True,
    }
