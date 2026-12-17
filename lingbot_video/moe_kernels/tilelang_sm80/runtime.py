"""Validated runtime and per-rank JIT cache for TileLang SM80 training."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import import_module
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import warnings

import torch


_REQUIRED_DISTRIBUTIONS = (
    ("tilelang", "0.1.12", "tilelang"),
    ("apache-tvm-ffi", "0.1.11", "tvm_ffi"),
    ("z3-solver", "4.15.4.0", "z3"),
    ("torch-c-dlpack-ext", "0.1.5", "torch_c_dlpack_ext"),
    ("cloudpickle", "3.1.2", "cloudpickle"),
    ("ml-dtypes", "0.5.4", "ml_dtypes"),
)

# The reviewed profile is a compatibility cohort, not one bit-identical wheel:
# cloud-vendor local wheel suffixes and toolkit patch banners may differ. The
# observable Torch version, available git prefix, and NVCC banner still enter
# the JIT cache namespace so binaries are not shared when those identities
# differ.
_CERTIFIED_PYTHON = (3, 10)
_CERTIFIED_TORCH_BASE = "2.10.0"
_CERTIFIED_TORCH_CUDA = (12, 8)
_CERTIFIED_NVCC = (12, 8)
_MINIMUM_PYTHON = (3, 10)
_MINIMUM_CUDA_TOOLKIT = (12, 0)
_TRUE_VALUES = {"1", "true", "yes", "on"}
_TVM_PATH_ENVIRONMENT = (
    "TVM_IMPORT_PYTHON_PATH",
    "TVM_LIBRARY_PATH",
)


@dataclass(frozen=True)
class _ValidatedRuntimeLayout:
    """Paths derived from the already-validated TileLang installation."""

    distribution_root: Path
    tilelang_package: Path
    tvm_python: Path
    tilelang_native: Path
    tvm_ffi_package: Path


def _normalize_distribution_name(name: str) -> str:
    # PEP 503 canonical form: runs of '-', '_' and '.' are equivalent.
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _parse_major_minor(version: str, label: str) -> tuple[int, int]:
    match = re.match(r"\s*(\d+)\.(\d+)", version)
    if match is None:
        raise RuntimeError(f"cannot parse {label} version {version!r}")
    return int(match.group(1)), int(match.group(2))


def _find_nvcc() -> str:
    explicit_toolkits = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        if variable not in os.environ:
            continue
        cuda_root = os.environ[variable]
        if not cuda_root:
            raise RuntimeError(
                f"tilelang_sm80_v1 found an empty explicit {variable}. "
                "Unset it to use nvcc from PATH, or set it to a CUDA Toolkit "
                "installation."
            )
        root = Path(cuda_root).expanduser()
        candidate = root / "bin" / "nvcc"
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise RuntimeError(
                f"tilelang_sm80_v1 found invalid {variable}={cuda_root!r}; "
                f"expected an executable nvcc at {candidate}. The runtime "
                "will not silently fall back to a different toolkit on PATH."
            )
        resolved_nvcc = candidate.resolve()
        explicit_toolkits.append((variable, resolved_nvcc.parent.parent, resolved_nvcc))

    if explicit_toolkits:
        toolkit_roots = {root for _, root, _ in explicit_toolkits}
        if len(toolkit_roots) != 1:
            detail = ", ".join(
                f"{name}={root}" for name, root, _ in explicit_toolkits
            )
            raise RuntimeError(
                "tilelang_sm80_v1 requires CUDA_HOME and CUDA_PATH to select "
                f"the same CUDA Toolkit; got {detail}"
            )
        _, toolkit_root, nvcc = explicit_toolkits[0]
        # TileLang snapshots CUDA_HOME when it is imported. Normalize it here
        # so its JIT uses the exact toolkit that this preflight validated.
        os.environ["CUDA_HOME"] = str(toolkit_root)
        return str(nvcc)

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "tilelang_sm80_v1 requires nvcc. Set CUDA_HOME to a CUDA Toolkit "
            "installation or put nvcc on PATH."
        )
    resolved_nvcc = Path(nvcc).expanduser().resolve()
    toolkit_root = resolved_nvcc.parent.parent
    os.environ["CUDA_HOME"] = str(toolkit_root)
    return str(resolved_nvcc)


def _read_nvcc_banner(nvcc: str) -> str:
    try:
        result = subprocess.run(
            (nvcc, "--version"),
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(
            f"tilelang_sm80_v1 could not execute nvcc at {nvcc!r}: {exc}"
        ) from exc
    nvcc_text = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0:
        raise RuntimeError(
            "tilelang_sm80_v1 could not execute nvcc successfully; "
            f"{nvcc!r} reported {nvcc_text.strip()!r}"
        )
    return nvcc_text


def _read_nvcc_release(nvcc: str) -> tuple[int, int]:
    nvcc_text = _read_nvcc_banner(nvcc)
    match = re.search(r"\brelease\s+(\d+)\.(\d+)", nvcc_text)
    if match is None:
        raise RuntimeError(
            "tilelang_sm80_v1 could not identify the CUDA Toolkit version; "
            f"{nvcc!r} reported {nvcc_text.strip()!r}"
        )
    return int(match.group(1)), int(match.group(2))


def _nvcc_fingerprint(nvcc: str) -> str:
    banner = _read_nvcc_banner(nvcc)
    return hashlib.sha256(banner.encode()).hexdigest()[:12]


def _runtime_cache_namespace() -> str:
    python_tag = f"py{sys.version_info[0]}{sys.version_info[1]}"
    torch_tag = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        str(torch.__version__),
    ).strip("_")
    torch_git = getattr(torch.version, "git_version", None)
    if torch_git:
        torch_tag += f"-git{torch_git[:12]}"
    torch_cuda = torch.version.cuda or "cpu"
    torch_cuda_tag = re.sub(r"[^0-9]+", "", torch_cuda) or "unknown"
    nvcc = _find_nvcc()
    nvcc_release = _read_nvcc_release(nvcc)
    nvcc_tag = f"{nvcc_release[0]}{nvcc_release[1]}"
    return (
        f"tl0.1.12-{python_tag}-torch{torch_tag}-cu{torch_cuda_tag}-"
        f"nvcc{nvcc_tag}-{_nvcc_fingerprint(nvcc)}-sm80"
    )


def _validate_host_runtime() -> None:
    python_version = sys.version_info[:2]
    if python_version < _MINIMUM_PYTHON:
        raise RuntimeError(
            "tilelang_sm80_v1 requires Python >=3.10; got "
            f"{python_version[0]}.{python_version[1]}"
        )

    torch_library = getattr(torch, "library", None)
    required_torch_apis = {
        "torch.compile": getattr(torch, "compile", None),
        "torch.library.custom_op": getattr(torch_library, "custom_op", None),
        "torch.library.register_fake": getattr(
            torch_library,
            "register_fake",
            None,
        ),
    }
    missing_apis = [
        name for name, value in required_torch_apis.items() if not callable(value)
    ]
    if missing_apis:
        raise RuntimeError(
            "tilelang_sm80_v1 requires PyTorch custom-op and compile APIs; "
            "missing " + ", ".join(missing_apis)
        )

    torch_cuda_text = torch.version.cuda
    if torch_cuda_text is None:
        raise RuntimeError(
            "tilelang_sm80_v1 requires a CUDA-enabled PyTorch build; "
            f"got torch={torch.__version__}"
        )
    torch_cuda = _parse_major_minor(torch_cuda_text, "torch CUDA")
    nvcc_path = _find_nvcc()
    nvcc_release = _read_nvcc_release(nvcc_path)
    if (
        torch_cuda < _MINIMUM_CUDA_TOOLKIT
        or nvcc_release < _MINIMUM_CUDA_TOOLKIT
    ):
        raise RuntimeError(
            "tilelang_sm80_v1 requires CUDA >=12.0 for the TileLang 0.1.12 "
            "C++20 JIT path; got "
            f"torch.version.cuda={torch_cuda_text} nvcc={nvcc_release[0]}."
            f"{nvcc_release[1]}"
        )
    if torch_cuda[0] != nvcc_release[0]:
        raise RuntimeError(
            "tilelang_sm80_v1 requires PyTorch and nvcc from the same CUDA "
            f"major release; got torch CUDA {torch_cuda_text} and nvcc "
            f"{nvcc_release[0]}.{nvcc_release[1]} at {nvcc_path}"
        )

    torch_base = torch.__version__.split("+", 1)[0]
    certified = (
        python_version == _CERTIFIED_PYTHON
        and torch_base == _CERTIFIED_TORCH_BASE
        and torch_cuda == _CERTIFIED_TORCH_CUDA
        and nvcc_release == _CERTIFIED_NVCC
    )
    if certified:
        return

    detail = (
        f"python={python_version[0]}.{python_version[1]} "
        f"torch={torch.__version__} torch_cuda={torch_cuda_text} "
        f"nvcc={nvcc_release[0]}.{nvcc_release[1]}"
    )
    message = (
        "tilelang_sm80_v1 host runtime meets the minimum capability checks "
        "but is not a certified toolchain profile "
        f"({detail}). Set LINGBOT_TILELANG_ALLOW_UNVALIDATED_RUNTIME=1 only "
        "for an explicit compatibility test, then run the TileLang operator, "
        "block, FSDP2, and benchmark gates before production."
    )
    allow_unvalidated = os.environ.get(
        "LINGBOT_TILELANG_ALLOW_UNVALIDATED_RUNTIME",
        "0",
    ).lower().strip() in _TRUE_VALUES
    if not allow_unvalidated:
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


@lru_cache(maxsize=1)
def configure_tilelang_cache() -> str:
    """"""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    explicit_cache = os.environ.get("TILELANG_CACHE_DIR")
    cache_root = os.environ.get("LINGBOT_TILELANG_CACHE_ROOT")
    if explicit_cache and not cache_root:
        if world_size != 1:
            raise RuntimeError(
                "multi-rank tilelang_sm80_v1 must set "
                "LINGBOT_TILELANG_CACHE_ROOT instead of sharing one "
                "TILELANG_CACHE_DIR"
            )
        cache_path = (
            Path(explicit_cache).expanduser().resolve()
            / _runtime_cache_namespace()
        )
    else:
        root = Path(
            cache_root
            or Path(os.environ.get("TMPDIR", "/tmp")) / "lingbot-tilelang"
        ).expanduser().resolve()
        job = os.environ.get("GD_JOBID", f"manual-{os.getpid()}")
        node = os.environ.get(
            "GD_NODE_RANK",
            os.environ.get("GROUP_RANK", "0"),
        )
        rank = os.environ.get("RANK")
        if world_size != 1 and rank is None:
            raise RuntimeError("WORLD_SIZE>1 but torchrun RANK is unavailable")
        rank = rank or "0"
        cache_path = (
            root
            / _runtime_cache_namespace()
            / job
            / f"node{node}"
            / f"rank{rank}"
        )
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["TILELANG_CACHE_DIR"] = str(cache_path)
    os.environ["TILELANG_KERNEL_CACHE_USE_LIB_STAMP"] = "1"
    inductor_cache = cache_path / "torchinductor"
    inductor_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_cache))
    return str(cache_path)


def _validated_distribution_roots() -> dict[str, Path]:
    """Return the installation root of each exact, non-duplicated dependency."""
    required_names = {
        _normalize_distribution_name(distribution)
        for distribution, _, _ in _REQUIRED_DISTRIBUTIONS
    }
    observed = {name: set() for name in required_names}
    for installed in importlib_metadata.distributions():
        raw_name = installed.metadata.get("Name")
        if not raw_name:
            continue
        normalized = _normalize_distribution_name(raw_name)
        if normalized in observed:
            # Metadata finders can yield the same target more than once when
            # a path is duplicated in sys.path. Deduplicate that benign case,
            # while treating a second version or root as a fail-closed mix.
            observed[normalized].add(
                (installed.version, Path(installed.locate_file("")).resolve())
            )

    def _observed_detail(distribution: str) -> str:
        entries = sorted(
            observed[_normalize_distribution_name(distribution)],
            key=lambda item: (item[0], str(item[1])),
        )
        return ",".join(f"{version}@{root}" for version, root in entries)

    mismatches = [
        f"{distribution}={_observed_detail(distribution) or '<missing>'} "
        f"(required {required})"
        for distribution, required, _ in _REQUIRED_DISTRIBUTIONS
        if len(observed[_normalize_distribution_name(distribution)]) != 1
        or next(iter(observed[_normalize_distribution_name(distribution)]))[0]
        != required
    ]
    if mismatches:
        raise RuntimeError(
            "LINGBOT_MOE_EXPERT_BACKEND=tilelang_sm80_v1 requires the exact "
            "root uv.lock train-tilelang-sm80 cohort with no duplicate versions; "
            f"dependency preflight failed: {', '.join(mismatches)}. "
            "Run `uv sync --locked --group train-tilelang-sm80` before "
            "starting training."
        )

    return {
        normalized: next(iter(entries))[1]
        for normalized, entries in observed.items()
    }


def _validate_module_origins(
    distribution_roots: dict[str, Path],
) -> _ValidatedRuntimeLayout:
    """Verify imports resolve to one cohort and derive bundled TVM paths."""
    requested_root_raw = os.environ.get("LINGBOT_TILELANG_PACKAGE_DIR")
    requested_root = None
    if requested_root_raw:
        requested_root = Path(requested_root_raw).expanduser().resolve()
        if not requested_root.is_dir():
            raise RuntimeError(
                "LINGBOT_TILELANG_PACKAGE_DIR does not exist or is not a "
                f"directory: {requested_root}"
            )

    module_errors = []
    module_paths = {}
    unique_roots = set()
    for distribution, _, module_name in _REQUIRED_DISTRIBUTIONS:
        normalized = _normalize_distribution_name(distribution)
        distribution_root = distribution_roots[normalized]
        unique_roots.add(distribution_root)
        spec = importlib_util.find_spec(module_name)
        if spec is None or spec.origin is None:
            module_errors.append(f"{module_name}=<not importable>")
            continue
        module_path = Path(spec.origin).resolve()
        module_paths[module_name] = module_path
        if not module_path.is_file():
            module_errors.append(f"{module_name} origin is not a file: {module_path}")
        if not _is_within(module_path, distribution_root):
            module_errors.append(
                f"{module_name}={module_path} outside dist root {distribution_root}"
            )
        if requested_root is not None and not _is_within(
            module_path,
            requested_root,
        ):
            module_errors.append(
                f"{module_name}={module_path} outside requested root {requested_root}"
            )
    if len(unique_roots) != 1:
        module_errors.append(
            "pinned distributions span multiple roots: "
            + ", ".join(sorted(str(root) for root in unique_roots))
        )
    if module_errors:
        raise RuntimeError(
            "TileLang module/distribution origin preflight failed: "
            + "; ".join(module_errors)
        )
    distribution_root = next(iter(unique_roots))
    tilelang_package = module_paths["tilelang"].parent
    tvm_python = tilelang_package / "3rdparty" / "tvm" / "python"
    tilelang_native = tilelang_package / "lib"
    tvm_ffi_package = module_paths["tvm_ffi"].parent
    layout_errors = []
    for label, path in (
        ("bundled TVM Python", tvm_python),
        ("TileLang native library", tilelang_native),
        ("tvm_ffi package", tvm_ffi_package),
    ):
        if not path.is_dir():
            layout_errors.append(f"{label} directory is missing: {path}")
    if layout_errors:
        raise RuntimeError(
            "TileLang installation layout preflight failed: "
            + "; ".join(layout_errors)
        )
    return _ValidatedRuntimeLayout(
        distribution_root=distribution_root,
        tilelang_package=tilelang_package,
        tvm_python=tvm_python,
        tilelang_native=tilelang_native,
        tvm_ffi_package=tvm_ffi_package,
    )


def _reject_external_tvm_state() -> None:
    polluted_environment = [
        name for name in _TVM_PATH_ENVIRONMENT if name in os.environ
    ]
    if polluted_environment:
        detail = ", ".join(
            f"{name}={os.environ[name]!r}" for name in polluted_environment
        )
        raise RuntimeError(
            "tilelang_sm80_v1 requires TileLang's bundled TVM Python and "
            "native libraries. Unset externally supplied TVM path variables "
            f"before importing TileLang; found {detail}"
        )

    preloaded_runtime = sorted(
        name
        for name in sys.modules
        if name == "tvm"
        or name.startswith("tvm.")
        or name == "tvm_ffi"
        or name.startswith("tvm_ffi.")
    )
    if preloaded_runtime:
        raise RuntimeError(
            "tilelang_sm80_v1 cannot validate an already-loaded TVM/TVM-FFI "
            "runtime. "
            "Start a clean Python process and let TileLang load its bundled "
            "runtime first; preloaded modules include "
            f"{', '.join(preloaded_runtime[:8])}"
        )


def _module_file(module, label: str, expected_root: Path) -> Path:
    raw_path = getattr(module, "__file__", None)
    if not raw_path:
        raise RuntimeError(f"loaded {label} module has no __file__")
    module_path = Path(raw_path).resolve()
    if not module_path.is_file() or not _is_within(module_path, expected_root):
        raise RuntimeError(
            f"loaded {label} module {module_path} is not a file inside "
            f"{expected_root}"
        )
    return module_path


def _native_library_path(
    raw_path,
    label: str,
    expected_root: Path,
    expected_basename: str,
) -> Path:
    if not isinstance(raw_path, (str, os.PathLike)):
        raise RuntimeError(f"loaded {label} has no native library path")
    library_path = Path(raw_path).expanduser().resolve()
    if not library_path.is_file() or not _is_within(library_path, expected_root):
        raise RuntimeError(
            f"loaded {label} native library {library_path} is not a file "
            f"inside {expected_root}"
        )
    if library_path.name != expected_basename:
        raise RuntimeError(
            f"loaded {label} native library has unexpected name "
            f"{library_path.name!r}; expected {expected_basename!r}"
        )
    return library_path


def _validate_imported_runtime(tilelang, layout: _ValidatedRuntimeLayout) -> None:
    if getattr(tilelang, "__version__", None) != "0.1.12":
        raise RuntimeError(
            "imported TileLang module reports an unexpected version: "
            f"{getattr(tilelang, '__version__', '<missing>')}"
        )
    _module_file(tilelang, "TileLang", layout.tilelang_package)

    expected_cuda_home = os.environ.get("CUDA_HOME")
    tilelang_env = getattr(tilelang, "env", None)
    tilelang_cuda_home = getattr(tilelang_env, "CUDA_HOME", None)
    if not expected_cuda_home or not tilelang_cuda_home:
        raise RuntimeError(
            "TileLang did not expose the CUDA_HOME selected by runtime preflight"
        )
    if Path(tilelang_cuda_home).resolve() != Path(expected_cuda_home).resolve():
        raise RuntimeError(
            "TileLang selected a different CUDA Toolkit than runtime preflight: "
            f"preflight={expected_cuda_home} tilelang={tilelang_cuda_home}"
        )

    tilelang_path = _native_library_path(
        getattr(tilelang, "_LIB_PATH", None),
        "TileLang",
        layout.tilelang_native,
        "libtilelang.so",
    )
    tilelang_handle_path = _native_library_path(
        getattr(getattr(tilelang, "_LIB", None), "_name", None),
        "TileLang loaded handle",
        layout.tilelang_native,
        "libtilelang.so",
    )
    if tilelang_path != tilelang_handle_path:
        raise RuntimeError(
            "TileLang _LIB_PATH and loaded native handle refer to different files"
        )

    try:
        tvm = import_module("tvm")
        tvm_base = import_module("tvm.base")
        tvm_ffi = import_module("tvm_ffi")
        tvm_ffi_libinfo = import_module("tvm_ffi.libinfo")
    except Exception as exc:
        raise RuntimeError(
            f"TileLang imported, but validating its TVM runtime failed: {exc}"
        ) from exc
    _module_file(tvm, "bundled TVM", layout.tvm_python)
    _module_file(tvm_base, "bundled TVM base", layout.tvm_python)
    _module_file(tvm_ffi, "tvm_ffi", layout.tvm_ffi_package)
    _module_file(tvm_ffi_libinfo, "tvm_ffi.libinfo", layout.tvm_ffi_package)
    if getattr(tilelang, "tvm", None) is not tvm:
        raise RuntimeError("TileLang is not bound to the validated bundled TVM module")

    _native_library_path(
        getattr(getattr(tvm_base, "_LIB_RUNTIME", None), "_name", None),
        "TVM runtime",
        layout.tilelang_native,
        "libtvm_runtime.so",
    )
    _native_library_path(
        getattr(getattr(tvm_base, "_LIB", None), "_name", None),
        "TVM compiler",
        layout.tilelang_native,
        "libtvm_compiler.so",
    )

    find_libtvm_ffi = getattr(tvm_ffi_libinfo, "find_libtvm_ffi", None)
    if not callable(find_libtvm_ffi):
        raise RuntimeError("loaded tvm_ffi.libinfo has no find_libtvm_ffi()")
    tvm_ffi_library = _native_library_path(
        find_libtvm_ffi(),
        "tvm_ffi",
        layout.tvm_ffi_package,
        "libtvm_ffi.so",
    )
    tvm_ffi_handle = _native_library_path(
        getattr(getattr(tvm_ffi, "LIB", None), "_name", None),
        "tvm_ffi loaded handle",
        layout.tvm_ffi_package,
        "libtvm_ffi.so",
    )
    if tvm_ffi_library != tvm_ffi_handle:
        raise RuntimeError(
            "tvm_ffi libinfo and loaded native handle refer to different files"
        )

    tvm_library_path = os.environ.get("TVM_LIBRARY_PATH")
    if tvm_library_path is None:
        raise RuntimeError("TileLang did not set TVM_LIBRARY_PATH")
    raw_tvm_library_entries = tvm_library_path.split(os.pathsep)
    tvm_library_entries = [
        Path(entry).expanduser().resolve() for entry in raw_tvm_library_entries
    ]
    if tvm_library_entries != [layout.tilelang_native]:
        raise RuntimeError(
            "TileLang selected an unexpected TVM_LIBRARY_PATH: "
            f"{tvm_library_path!r}; expected {str(layout.tilelang_native)!r}"
        )


def _import_validated_tilelang(layout: _ValidatedRuntimeLayout):
    """Import TileLang, then validate its Python and native TVM runtime."""
    _reject_external_tvm_state()
    try:
        tilelang = import_module("tilelang")
    except Exception as exc:
        raise RuntimeError(
            "TileLang dependency versions are correct, but importing tilelang "
            f"failed: {exc}"
        ) from exc
    _validate_imported_runtime(tilelang, layout)
    return tilelang


@lru_cache(maxsize=1)
def load_validated_tilelang_runtime():
    """Validate and load the exact TileLang runtime required by this backend.

    This preflight is deliberately lazy so standalone inference and an explicit
    grouped-mm training fallback do not import TileLang or require its
    dependencies.
    """

    _validate_host_runtime()
    configure_tilelang_cache()
    # Reject preloaded TVM/TVM-FFI before module-origin discovery. In
    # particular, importlib.find_spec() itself raises when a preloaded module
    # has no __spec__, which would bypass our actionable fail-closed error.
    _reject_external_tvm_state()
    distribution_roots = _validated_distribution_roots()
    runtime_layout = _validate_module_origins(distribution_roots)
    return _import_validated_tilelang(runtime_layout)


@lru_cache(maxsize=1)
def load_tilelang_dsl():
    """Load the TileLang language and layout APIs after runtime validation.

    Kernel factories call this function instead of importing TileLang directly.
    That keeps standalone inference and the explicit grouped-mm training
    fallback independent of TileLang, while preserving validation-before-import
    ordering when a factory is invoked outside normal trainer startup.
    """

    load_validated_tilelang_runtime()
    try:
        language = import_module("tilelang.language")
        layout = import_module("tilelang.layout")
        make_swizzled_layout = layout.make_swizzled_layout
    except Exception as exc:
        raise RuntimeError(
            "The validated TileLang runtime is present, but loading its kernel "
            f"DSL failed: {exc}"
        ) from exc
    return language, make_swizzled_layout


@lru_cache(maxsize=None)
def ensure_sm80_device(device_index: int) -> None:
    """Fail when the selected device is not SM80, such as A100 or A800."""

    capability = torch.cuda.get_device_capability(device_index)
    if capability != (8, 0):
        raise RuntimeError(
            "tilelang_sm80_v1 requires NVIDIA SM80 (compute capability 8.0); "
            f"CUDA device {device_index} has capability {capability}"
        )


__all__ = [
    "configure_tilelang_cache",
    "ensure_sm80_device",
    "load_tilelang_dsl",
    "load_validated_tilelang_runtime",
]
