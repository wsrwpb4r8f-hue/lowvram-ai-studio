"""提示词通配符 & 动态组合引擎（v4.0.0）。

支持三种玩法，全部纯离线、零依赖、可复现：

1. **随机 / 顺序选择** ``{a|b|c}``（可嵌套，如 ``{清晨|{晴天|雨天}}``）；
2. **笛卡尔展开**：一段提示词里多个 ``{...}`` 会展开成全部组合（有硬上限，超了明确报错不截断）；
3. **变量模板** ``{角色}`` / ``{风格}``：从变量表（项目变量 / 本次请求的 variables）与
   本地通配符词库（``数据目录/wildcards/*.txt``，每行一个词条，``#`` 开头是注释）取值。

随机模式使用显式种子（``random.Random(seed)``）：同样的文本 + 同样的种子 → 同样的结果，
所以每张图的 .json 记录里能复现同一句展开后的提示词。

未知的 ``{名字}``（既不是变量也不是词库、也没写 ``|``）会原样保留并在 ``unresolved`` 里列出，
绝不悄悄删掉用户写的字。
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path
from typing import Any

MODES = ("off", "random", "sequential", "cartesian")
MODE_LABELS = {"off": "关闭", "random": "随机", "sequential": "顺序", "cartesian": "笛卡尔展开"}
DEFAULT_MAX_RESULTS = 128
MAX_TEXT_LEN = 4000
MAX_LIB_LINES = 500
MAX_LIB_NAME = 40
_SAFE_NAME_RE = re.compile(r"[^\w\u4e00-\u9fff\-]+")


class WildcardError(ValueError):
    pass


def safe_lib_name(name: str) -> str:
    s = _SAFE_NAME_RE.sub("_", str(name or "")).strip("_")
    s = s[:MAX_LIB_NAME]
    if not s or s in (".", ".."):
        raise WildcardError("通配符词库名不合法（不能为空，也不能是 . 或 ..）")
    return s


def parse_lib_text(text: str) -> list[str]:
    """把 .txt 词库文本解析成词条列表：每行一条，去首尾空白，跳过空行与 # 注释，去重保序。"""
    out: list[str] = []
    seen: set[str] = set()
    for raw in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
        if len(out) >= MAX_LIB_LINES:
            break
    return out


class WildcardStore:
    """本地通配符词库（数据目录/wildcards/<名字>.txt）。只写工作台自己的数据目录。"""

    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir) / "wildcards"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        safe = safe_lib_name(name)
        p = (self.dir / f"{safe}.txt").resolve()
        root = self.dir.resolve()
        if root not in p.parents:
            raise WildcardError("词库路径越界")
        return p

    def list_libs(self) -> list[dict]:
        out: list[dict] = []
        if not self.dir.is_dir():
            return out
        for p in sorted(self.dir.glob("*.txt")):
            try:
                lines = parse_lib_text(p.read_text(encoding="utf-8", errors="ignore"))
                st = p.stat()
            except OSError:
                continue
            out.append(
                {
                    "name": p.stem,
                    "count": len(lines),
                    "preview": lines[:5],
                    "size_bytes": st.st_size,
                    "updated_at": st.st_mtime,
                }
            )
        return out

    def read_lib(self, name: str) -> list[str]:
        p = self._path(name)
        if not p.is_file():
            return []
        return parse_lib_text(p.read_text(encoding="utf-8", errors="ignore"))

    def save_lib(self, name: str, content: str | list[str]) -> dict:
        p = self._path(name)
        text = "\n".join(content) if isinstance(content, (list, tuple)) else str(content or "")
        lines = parse_lib_text(text)
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return {"name": p.stem, "count": len(lines), "preview": lines[:5], "updated_at": p.stat().st_mtime}

    def delete_lib(self, name: str) -> bool:
        p = self._path(name)
        if p.is_file():
            p.unlink()
            return True
        return False

    def libs_dict(self) -> dict[str, list[str]]:
        return {it["name"]: self.read_lib(it["name"]) for it in self.list_libs()}


def load_libs_dir(folder: str | Path | None) -> dict[str, list[str]]:
    """从任意目录读取 *.txt 词库（设置里可指定自定义通配符目录）。目录不存在返回空。"""
    out: dict[str, list[str]] = {}
    if not folder:
        return out
    d = Path(folder)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.txt")):
        try:
            lines = parse_lib_text(p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if lines:
            out[p.stem] = lines
    return out


# ---------------- 解析与展开 ----------------
def _split_top_level(s: str, sep: str = "|") -> list[str]:
    depth = 0
    parts: list[str] = []
    cur: list[str] = []
    for ch in s:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _first_token(text: str) -> tuple[int, int, str] | None:
    """找第一个「成对的顶层 {...}」，返回 (start, end, inner)；没有返回 None。"""
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth == 0:
                continue  # 多余的右括号按字面保留
            depth -= 1
            if depth == 0:
                return start, i, text[start + 1 : i]
    return None


def _has_top_level_pipe(inner: str) -> bool:
    return len(_split_top_level(inner, "|")) > 1


def _options(inner: str, variables: dict[str, Any], libs: dict[str, list[str]]) -> list[str] | None:
    """解析一个 {...} 里的候选值。返回 None 表示「未知字面量」（原样保留）。"""
    if _has_top_level_pipe(inner):
        return [p.strip() for p in _split_top_level(inner, "|")]
    name = inner.strip()
    if not name:
        if inner == "":
            return [""]
        return None
    if variables and name in variables:
        val = variables[name]
        if isinstance(val, (list, tuple)):
            items = [str(x) for x in val]
            return items or [""]
        return [str(val)]
    if libs and name in libs and libs[name]:
        return [str(x) for x in libs[name]]
    return None


def find_unresolved_tokens(text: str, variables: dict[str, Any] | None = None, libs: dict[str, list[str]] | None = None) -> list[str]:
    """列出文本里无法解析的 {名字}（既无 | 也不在变量/词库里），按出现顺序去重。"""
    variables = variables or {}
    libs = libs or {}
    out: list[str] = []
    rest = str(text or "")
    pos = 0
    while True:
        tok = _first_token(rest[pos:])
        if not tok:
            break
        s, e, inner = tok
        if _options(inner, variables, libs) is None:
            label = inner.strip()
            if f"{{{label}}}" not in out:
                out.append(f"{{{label}}}")
            pos += e + 1
        else:
            pos += s + 1  # 进到括号内部继续找嵌套的未知标记
            rest = rest  # noqa: PLW0127
    return out


def _expand_once(text: str, rng: random.Random, index: int, variables: dict[str, Any], libs: dict[str, list[str]], *, sequential: bool) -> str:
    """随机 / 顺序：反复替换直到没有可解析的 {...}（最多 200 次，防变量自引用死循环）。"""
    cur = text
    for _ in range(200):
        tok = _first_token(cur)
        if not tok:
            return cur
        s, e, inner = tok
        opts = _options(inner, variables, libs)
        if opts is None:
            # 字面量：保留原样，继续处理它后面的部分
            tail = _expand_once(cur[e + 1 :], rng, index, variables, libs, sequential=sequential)
            return cur[: e + 1] + tail
        chosen = opts[index % len(opts)] if sequential else rng.choice(opts)
        cur = cur[:s] + chosen + cur[e + 1 :]
    raise WildcardError("通配符展开层数过深（超过 200 层，可能是变量引用了自己）")


def _expand_all(text: str, variables: dict[str, Any], libs: dict[str, list[str]], max_results: int, depth: int = 0) -> list[str]:
    """笛卡尔展开：把所有 {...} 的全部组合展开成列表。"""
    if depth > 50:
        raise WildcardError("通配符嵌套太深（超过 50 层）")
    tok = _first_token(text)
    if not tok:
        return [text]
    s, e, inner = tok
    opts = _options(inner, variables, libs)
    prefix, suffix = text[:s], text[e + 1 :]
    if opts is None:
        tail = _expand_all(suffix, variables, libs, max_results, depth + 1)
        return [prefix + text[s : e + 1] + t for t in tail]
    prefix_list = _expand_all(prefix, variables, libs, max_results, depth + 1) if "{" in prefix else [prefix]
    suffix_list = _expand_all(suffix, variables, libs, max_results, depth + 1) if "{" in suffix else [suffix]
    out: list[str] = []
    for opt in opts:
        opt_list = _expand_all(opt, variables, libs, max_results, depth + 1) if "{" in opt else [opt]
        for pl in prefix_list:
            for ol in opt_list:
                for sl in suffix_list:
                    out.append(pl + ol + sl)
                    if len(out) > max_results:
                        raise WildcardError(
                            f"笛卡尔展开超过上限 {max_results} 条（当前维度组合太多），请减少选择项或把上限调大后再试"
                        )
    return out


def expand(
    text: str,
    *,
    mode: str = "random",
    seed: int | None = None,
    index: int = 0,
    variables: dict[str, Any] | None = None,
    libs: dict[str, list[str]] | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> dict:
    """展开通配符提示词。

    mode: random（按种子随机）/ sequential（按 index 轮询）/ cartesian（全部组合）
    返回 {ok, mode, seed, index, results, count, unresolved, max_results}
    """
    m = str(mode or "random").strip().lower()
    if m in ("", "off", "none", "关"):
        raise WildcardError("需要指定展开模式：random / sequential / cartesian")
    if m not in MODES:
        raise WildcardError(f"不支持的通配符模式：{mode}（可用：random / sequential / cartesian）")
    src = str(text or "")
    if len(src) > MAX_TEXT_LEN:
        raise WildcardError(f"提示词太长（{len(src)} 字符，上限 {MAX_TEXT_LEN}）")
    variables = dict(variables or {})
    libs = dict(libs or {})
    limit = max(1, min(int(max_results or DEFAULT_MAX_RESULTS), 512))
    unresolved = find_unresolved_tokens(src, variables, libs)
    used_seed: int
    if seed is None or seed == "":
        used_seed = random.SystemRandom().randint(0, 2**31 - 1)
    else:
        try:
            used_seed = int(seed)
        except Exception:
            raise WildcardError("seed 必须是整数")
    idx = int(index or 0)
    if idx < 0:
        idx = 0
    if m == "cartesian":
        results = _expand_all(src, variables, libs, limit)
    elif m == "sequential":
        results = [_expand_once(src, random.Random(used_seed), idx, variables, libs, sequential=True)]
    else:
        results = [_expand_once(src, random.Random(used_seed), idx, variables, libs, sequential=False)]
    return {
        "ok": True,
        "mode": m,
        "seed": used_seed,
        "index": idx,
        "results": results,
        "count": len(results),
        "unresolved": unresolved,
        "max_results": limit,
        "note": {"random": "同文本 + 同种子 → 同一个结果（可复现）", "sequential": "按 index 依次轮询每个 {...} 的候选", "cartesian": "列出全部组合（不随机）"}[m],
    }


def expand_for_prompt(text: str, wc: dict | None, *, libs: dict[str, list[str]] | None = None, default_seed: int | None = None, index: int = 0) -> dict | None:
    """给生图/生视频/矩阵/成片用的便捷入口：wc = {mode, seed?, index?, variables?}。

    mode 为空/off 时返回 None（不展开）。
    """
    if not isinstance(wc, dict):
        return None
    mode = str(wc.get("mode") or "off").strip().lower()
    if mode in ("", "off", "none"):
        return None
    seed = wc.get("seed")
    if seed in (None, ""):
        seed = default_seed
    variables = wc.get("variables") if isinstance(wc.get("variables"), dict) else None
    idx = wc.get("index")
    if idx in (None, ""):
        idx = index
    res = expand(text, mode=mode, seed=seed, index=int(idx or 0), variables=variables, libs=libs)
    res["source"] = text
    return res
