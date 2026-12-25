"""Discover trusted, self-contained scene tasks without importing any scene code."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Optional


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"无效名称 {value!r}，请使用字母、数字、点、下划线或连字符")
    return value


def _mapping(value, field):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field} 应为非空对象")
    for name in value:
        identifier(name)
    return value


def _check_options(options):
    if not isinstance(options, dict):
        raise ValueError("渲染配置应为对象")
    for key, value in options.items():
        if key in ("samples", "rays"):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} 应为正整数")
        elif key == "static_cache":
            if type(value) is not bool:
                raise ValueError("static_cache 应为布尔值")
        else:
            raise ValueError(f"不支持的渲染参数 {key!r}")


@dataclass(frozen=True)
class Scene:
    root: Path
    description: str
    tasks: dict
    default_task: str
    profiles: dict
    default_profile: str

    @classmethod
    def load(cls, root: Path):
        root = root.resolve()
        path = root / "scene.json"
        if not path.is_file():
            raise ValueError(f"找不到场景配置 {path}")
        config = _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
        description = config.get("description", "")
        if not isinstance(description, str):
            raise ValueError("description 应为字符串")
        tasks = _mapping(config.get("tasks"), "tasks")
        for name, args in tasks.items():
            if not isinstance(args, list) or not args or not all(isinstance(v, str) for v in args):
                raise ValueError(f"任务 {name} 需要脚本及参数组成的字符串数组")
            script = (root / args[0]).resolve()
            if Path(args[0]).is_absolute() or not script.is_relative_to(root) or not script.is_file():
                raise ValueError(f"任务 {name} 需要场景目录内的脚本 {args[0]!r}")
        default = identifier(config.get("default_task"))
        if default not in tasks:
            raise ValueError(f"未定义的默认任务 {default}")
        render = config.get("rendering", {"default": "default", "profiles": {"default": {}}})
        if not isinstance(render, dict) or set(render) != {"default", "profiles"}:
            raise ValueError("rendering 需要 default 和 profiles")
        profiles = _mapping(render["profiles"], "rendering.profiles")
        for options in profiles.values():
            _check_options(options)
        selected = identifier(render["default"])
        if selected not in profiles:
            raise ValueError(f"未定义的默认渲染配置 {selected}")
        return cls(root, description, tasks, default, profiles, selected)

    def profile(self, name: Optional[str] = None) -> str:
        selected = name or os.environ.get("PSR_PROFILE") or self.default_profile
        if selected not in self.profiles:
            raise ValueError(f"未知渲染配置 {selected}，可选 {', '.join(self.profiles)}")
        return selected

    def rendering(self) -> dict:
        """Scene adapters pass these overrides to the common renderer."""
        return self.profiles[self.profile()].copy()

    def run(self, task=None, profile=None, args=(), *, runtime=None) -> int:
        task = task or self.default_task
        if task not in self.tasks:
            raise ValueError(f"未知任务 {task}，可选 {', '.join(self.tasks)}")
        selected = self.profile(profile)
        script, *params = self.tasks[task]
        if runtime is None:
            from .settings import resolve
            runtime = resolve(self.root)
        env = dict(os.environ, PSR_PROFILE=selected, **runtime)
        print(f"PSR · {self.root.name} · {task} · {selected} · {env['PSR_BACKEND']}", flush=True)
        return subprocess.run([self.root / script, *params, *args], cwd=self.root, env=env).returncode
