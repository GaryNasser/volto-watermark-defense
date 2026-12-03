"""配置加载：base.yaml + 命令行/YAML 覆盖，产出带默认值的属性对象。"""

import copy
from pathlib import Path

import yaml

DEFAULTS = {}


class Config(dict):
    """支持 cfg.a.b 访问的 dict。"""

    def __getattr__(self, item):
        try:
            v = self[item]
        except KeyError:
            raise AttributeError(item)
        return Config(v) if isinstance(v, dict) else v

    def __setattr__(self, key, value):
        self[key] = value

    def get_path(self, dotted, default=None):
        node = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted, value):
        parts = dotted.split(".")
        node = self
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value


def _deep_update(base, other):
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, overrides=None) -> Config:
    cfg = {}
    if path and Path(path).exists():
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    else:
        base = Path(__file__).resolve().parent / "configs" / "base.yaml"
        cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    if overrides:
        cfg = _deep_update(cfg, overrides)
    return Config(copy.deepcopy(cfg))
