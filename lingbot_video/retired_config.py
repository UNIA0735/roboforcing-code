""""""
from collections.abc import Mapping
from types import MappingProxyType


RETIREMENT_DATE = "2026-09-24"

RETIRED_ACTION_DEFAULTS = MappingProxyType({
    "action_conditioning": False,
    "action_inject": "prompt_fuse",
    "action_rope_align": "none",
    "action_hidden": 512,
    "action_dropout": 0.1,
    "action_null_scale": "zero",
    "action_normalizer": "",
    "action_frame": "ee_local",
    "anno_sample_mode": "head",
    "action_source_limit": 0,
    "action_name_like": "",
})


def retired_action_problems(options) -> list[str]:
    """"""
    get = options.get if isinstance(options, Mapping) else lambda k, d: getattr(options, k, d)
    problems = []
    for key, default in RETIRED_ACTION_DEFAULTS.items():
        value = get(key, default)
        if value != default:
            problems.append(
                f"{key}={value!r} 已于 {RETIREMENT_DATE} 退役；仅接受兼容值 {default!r}")
    if get("dataset", "") == "action_video":
        problems.append(f"dataset=action_video 已于 {RETIREMENT_DATE} 退役；请使用 trainlist")
    if get("prope_action_conditioning", "none") == "camera_qk":
        problems.append(
            f"prope_action_conditioning=camera_qk 已于 {RETIREMENT_DATE} 退役；"
            "数据集几何使用 camera_qk_dataset")
    return problems


def validate_retired_actions(options) -> None:
    problems = retired_action_problems(options)
    if problems:
        raise ValueError("; ".join(problems))


def validate_retired_environment(environ):
    """"""
    values = {}
    for key, default in RETIRED_ACTION_DEFAULTS.items():
        raw = environ.get(key.upper())
        if raw in (None, ""):
            continue
        try:
            if isinstance(default, bool):
                if raw not in ("0", "1", "false", "true", "False", "True"):
                    raise ValueError(raw)
                value = raw in ("1", "true", "True")
            else:
                value = type(default)(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key.upper()}={raw!r} 已于 {RETIREMENT_DATE} 退役") from None
        values[key] = value
    values["dataset"] = environ.get("DATASET", "")
    values["prope_action_conditioning"] = environ.get("PROPE_ACTION_CONDITIONING", "none")
    validate_retired_actions(values)
