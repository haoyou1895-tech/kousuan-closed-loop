#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
set_token.py —— 从剪贴板取 Label Studio 令牌，写入 .env 并当场验证
====================================================================
⚠️ 这个脚本被 Rewrite 过两次，每次都是被真实故障教育的，记录在此：

  v1 失败：假设令牌是「纯十六进制」，用 [0-9a-f]{32,} 白名单校验。
           结果 Label Studio 1.23 发的是 JWT（含 . 和 -），
           真令牌被自己的规则拦掉。
           → 教训：能用权威源验证的，别用自己的猜测做校验。

  v2 失败：只查长度和空格，把剪贴板里的网址 http://localhost:8080
           （21 字符）当令牌写进了配置。
           → 教训：格式校验要用白名单思路（必须是这个形状），
             但白名单的「形状」得来自真实样本，不能凭记忆。

  v3 失败：用 Authorization: Token <40位key> 调 API，永远 401。
           原因：Label Studio 1.23 关闭了 legacy token 认证，
           必须走 JWT + Bearer，且要用 refresh 换 access。
           → 教训：认证方式会随版本变，别照抄旧教程。

  最终设计（本版本）：
    1. 只拦明显不是令牌的东西（网址、含空白）
    2. 解 JWT 看 token_type，是 refresh 才收（access 几分钟就过期，存不住）
    3. **先验证通过，才写文件**（写文件是不可逆副作用，必须排在验证之后）

用法：双击 连接标注平台.bat
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ls_client import ENV_PATH, LSClient, jwt_payload, load_env  # noqa: E402

HOST_DEFAULT = "http://localhost:8080"


def read_clipboard() -> str:
    """读剪贴板文本。不依赖第三方库。"""
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        try:
            return r.clipboard_get().strip()
        finally:
            r.destroy()
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def upsert_env(key: str, value: str) -> None:
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if re.match(rf"^\s*{re.escape(key)}\s*=", line):
            lines[i] = f"{key}={value}"
            break
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mask(t: str) -> str:
    return f"{t[:6]}...{t[-6:]}（长度 {len(t)}）"


def main() -> int:
    print("=" * 64)
    print("  连接 Label Studio")
    print("=" * 64)
    print()

    token = read_clipboard()

    # ---- 情况一：剪贴板为空 ----
    if not token:
        print("剪贴板是空的。")
        print()
        print("请先在浏览器里复制令牌：")
        print("  1. 打开  http://localhost:8080/user/account/")
        print("  2. Personal Access Token 区域点 Create Token")
        print("  3. 弹窗里点 Copy（一定要点 Copy 按钮，别用鼠标拖选）")
        print("  4. 再双击本文件")
        return 1

    # ---- 情况二：明显不是令牌 ----
    if re.match(r"^https?://", token, re.I):
        print(f"剪贴板里是个网址：{token[:60]}")
        print()
        print("令牌不在地址栏。打开这个页面去拿：")
        print("  http://localhost:8080/user/account/")
        return 1

    if re.search(r"\s", token):
        print("剪贴板里的内容含空格或换行，不像令牌（多半是拖选复制的）。")
        print("请在弹窗里点 Copy 按钮再试。")
        return 1

    # ---- 情况三：旧式 40 位令牌 ----
    if re.fullmatch(r"[0-9a-fA-F]{40}", token):
        print(f"这是旧式 API 令牌（{mask(token)}）。")
        print()
        print("❌ Label Studio 1.23 已经停用这种认证方式，用了也会 401。")
        print("   服务端原话：legacy token authentication has been disabled")
        print()
        print("请重新拿：打开 http://localhost:8080/user/account/")
        print("点 Create Token，复制弹窗里那串以 eyJ 开头的长串。")
        return 1

    # ---- 情况四：JWT，判断类型 ----
    payload = jwt_payload(token)
    if not payload:
        print(f"这个字符串我看不懂（{mask(token)}），既不是 JWT 也不是旧式令牌。")
        print("请重新复制一次。")
        return 1

    ttype = payload.get("token_type", "?")
    print(f"识别为 JWT，类型 = {ttype}，{mask(token)}")

    if ttype == "access":
        print()
        print("⚠️  这是 access 令牌，几分钟后就会过期，存进配置没意义。")
        print("   请复制弹窗里给的那一串（它才是 refresh）。")
        print("   如果你已经关掉弹窗，去 /user/account/ 点 Create Token 重新生成。")
        return 1

    if ttype != "refresh":
        print(f"未知令牌类型 {ttype}，停止。")
        return 1

    # ---- 先验证 ----
    print("正在验证（换 access → 调 whoami）...")
    try:
        ls = LSClient(HOST_DEFAULT, token)
        me = ls.whoami()
        n_proj = len(ls.list_projects())
    except Exception as e:  # noqa: BLE001
        print(f"❌ 验证失败：{e}")
        print()
        print("配置未改动。检查那个黑窗口是不是还开着。")
        return 1

    print(f"✅ 认证成功：{me.get('email')}（user_id={me.get('id')}）")
    print(f"✅ 当前项目数：{n_proj}")

    # ---- 验证通过，才落盘 ----
    upsert_env("LS_HOST", HOST_DEFAULT)
    upsert_env("LS_REFRESH_TOKEN", token)
    print(f"✅ 已写入 {ENV_PATH.name}")

    print()
    print("标注平台与代码已经打通。")
    print("这就是作业第 1 项要求的「通过公开 API 与标注平台交互」。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
