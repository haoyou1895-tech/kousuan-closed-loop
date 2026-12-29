#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ls_client.py —— 与 Label Studio 交互的唯一入口
===============================================
为什么要有这一层，而不是每个脚本自己 urllib 一把：

  作业第 1 项有句硬要求：标注平台是「外部服务，只允许通过公开 API 交互」。
  落实成工程，就是「所有对平台的调用都从这一个文件出去」。
  好处有两个：

  1. 平台换掉只改这一个文件（明天想换成别的标注工具，不用动业务代码）
  2. 认证方式变化只在这一处修 —— 今天刚吃过这个亏

--------------------------------------------------------------------------
⚠️ 一个必须记住的版本坑（1.23.x）

Label Studio 旧版用 DRF 的 `Authorization: Token <40位key>` 认证。
1.23 起**关闭了这套 legacy 认证**，继续用会收到：

    401 Authentication token no longer valid:
        legacy token authentication has been disabled for this organization

现在必须走 JWT，而且要两步：

    POST /api/token/refresh/   {"refresh": "<refresh令牌>"}  →  {"access": "<短效令牌>"}
    GET  /api/projects/        Authorization: Bearer <access>

为什么不在配置里直接存 access？因为 access 只有几分钟寿命，
存下来过一会儿就失效了。refresh 才是长期凭证。
所以本模块的策略是：**存 refresh，用时换 access，并在内存里缓存。**

用法：
    from ls_client import LSClient
    ls = LSClient.from_env()
    print(ls.whoami())
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"


def load_env(path: Path = ENV_PATH) -> dict:
    """读 .env（KEY=VALUE），不做任何变量展开，够用就好。"""
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip()
    return data


def jwt_payload(token: str) -> dict:
    """不验签、只解码 JWT 的 payload，用来判断 token_type 和过期时间。"""
    import base64
    try:
        seg = token.split(".")
        if len(seg) != 3:
            return {}
        s = seg[1] + "=" * (-len(seg[1]) % 4)
        return json.loads(base64.urlsafe_b64decode(s))
    except Exception:  # noqa: BLE001
        return {}


class LSClient:
    def __init__(self, host: str, refresh: str):
        self.host = host.rstrip("/")
        self._refresh = refresh
        self._access: str | None = None
        self._access_exp: float = 0.0
        # 显式禁用代理：本机服务不该过系统代理，否则会拿到代理的 502
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def from_env(cls) -> "LSClient":
        env = load_env()
        host = env.get("LS_HOST") or "http://localhost:8080"
        refresh = env.get("LS_REFRESH_TOKEN") or ""
        if not refresh:
            raise RuntimeError(
                "没有找到 LS_REFRESH_TOKEN。先运行：双击 连接标注平台.bat"
            )
        return cls(host, refresh)

    # -- 认证 --------------------------------------------------------------
    def access_token(self, force: bool = False) -> str:
        """取得可用的 access 令牌。内存缓存，快过期才重新换。"""
        now = time.time()
        if not force and self._access and now < self._access_exp - 60:
            return self._access

        req = urllib.request.Request(
            f"{self.host}/api/token/refresh/",
            data=json.dumps({"refresh": self._refresh}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=15) as r:
            self._access = json.loads(r.read().decode("utf-8"))["access"]

        payload = jwt_payload(self._access)
        # 解不出 exp 就保守给 3 分钟
        self._access_exp = float(payload.get("exp") or (now + 180))
        return self._access

    # -- 通用请求 ----------------------------------------------------------
    def request(self, method: str, path: str, body: dict | None = None,
                raw: bool = False, timeout: int = 30):
        """发一次 API 请求。401 时自动换新 access 重试一次。"""
        url = f"{self.host}{path}"
        for attempt in (1, 2):
            headers = {"Authorization": f"Bearer {self.access_token(force=attempt == 2)}",
                       "Accept": "application/json"}
            data = None
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with self._opener.open(req, timeout=timeout) as r:
                    payload = r.read()
                    if raw:
                        return payload
                    return json.loads(payload.decode("utf-8")) if payload else {}
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code == 401 and attempt == 1:
                    continue  # access 过期，换一个再来
                raise RuntimeError(f"{method} {path} → HTTP {e.code}: {detail}") from None
        raise RuntimeError("unreachable")

    # -- 业务快捷方法 ------------------------------------------------------
    def whoami(self) -> dict:
        return self.request("GET", "/api/current-user/whoami")

    def list_projects(self) -> list[dict]:
        return self.request("GET", "/api/projects/").get("results", [])

    def create_project(self, title: str, label_config: str) -> dict:
        return self.request("POST", "/api/projects/",
                            {"title": title, "label_config": label_config})

    def get_project(self, pid: int) -> dict:
        return self.request("GET", f"/api/projects/{pid}/")


def looks_like_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s.strip(), re.I))
