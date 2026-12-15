"""NVRTC and CUDA Driver API runtime for compiling and launching CUDA C++ kernels."""

import ctypes
import glob
import hashlib
import os
import sys

import torch

_NVRTC = None
_CUDA = None
_MODULE_CACHE = {}

CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9


def _load_libs():
    global _NVRTC, _CUDA
    if _NVRTC is not None and _CUDA is not None:
        return _NVRTC, _CUDA

    if sys.platform == "win32":
        tlib = os.path.join(os.path.dirname(torch.__file__), "lib")
        cands = sorted(
            p for p in glob.glob(os.path.join(tlib, "nvrtc64_*.dll"))
            if not p.endswith(".alt.dll")
        )
        if not cands:
            raise RuntimeError(f"nvrtc64_*.dll not found in {tlib}")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(tlib)
        _NVRTC = ctypes.CDLL(cands[0])
        _CUDA = ctypes.CDLL("nvcuda.dll")
    else:
        pkg_root = os.path.dirname(os.path.dirname(torch.__file__))
        tlib = os.path.join(os.path.dirname(torch.__file__), "lib")
        nvrtc_cands = sorted(
            glob.glob(os.path.join(pkg_root, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))
            + glob.glob(os.path.join(tlib, "libnvrtc*.so*"))
        )
        nvrtc_cands = [p for p in nvrtc_cands if "builtins" not in os.path.basename(p)]
        _NVRTC = None
        for cand in nvrtc_cands + ["libnvrtc.so.12", "libnvrtc.so"]:
            try:
                _NVRTC = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if _NVRTC is None:
            raise RuntimeError("Could not locate libnvrtc.so (bundled with PyTorch or system CUDA).")
        _CUDA = None
        for cand in ("libcuda.so.1", "libcuda.so"):
            try:
                _CUDA = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if _CUDA is None:
            raise RuntimeError("Could not locate libcuda.so.1 / libcuda.so.")

    _NVRTC.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _NVRTC.nvrtcCreateProgram.restype = ctypes.c_int
    _NVRTC.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    _NVRTC.nvrtcCompileProgram.restype = ctypes.c_int
    _NVRTC.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    _NVRTC.nvrtcGetProgramLogSize.restype = ctypes.c_int
    _NVRTC.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _NVRTC.nvrtcGetProgramLog.restype = ctypes.c_int
    _NVRTC.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    _NVRTC.nvrtcGetPTXSize.restype = ctypes.c_int
    _NVRTC.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _NVRTC.nvrtcGetPTX.restype = ctypes.c_int
    if hasattr(_NVRTC, "nvrtcGetCUBINSize") and hasattr(_NVRTC, "nvrtcGetCUBIN"):
        _NVRTC.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        _NVRTC.nvrtcGetCUBINSize.restype = ctypes.c_int
        _NVRTC.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        _NVRTC.nvrtcGetCUBIN.restype = ctypes.c_int
    _NVRTC.nvrtcDestroyProgram.argtypes = [ctypes.c_void_p]
    _NVRTC.nvrtcDestroyProgram.restype = ctypes.c_int

    _CUDA.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    _CUDA.cuModuleLoadData.restype = ctypes.c_int
    _CUDA.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    _CUDA.cuModuleGetFunction.restype = ctypes.c_int
    _CUDA.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    _CUDA.cuFuncSetAttribute.restype = ctypes.c_int
    _CUDA.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    _CUDA.cuFuncGetAttribute.restype = ctypes.c_int
    _CUDA.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    _CUDA.cuLaunchKernel.restype = ctypes.c_int
    return _NVRTC, _CUDA


def _check_cuda(err: int, ctx: str = "") -> None:
    if err != 0:
        raise RuntimeError(f"CUDA driver error {err} in {ctx}")


class CompiledModule:
    def __init__(self, cu_module, cuda_lib):
        self._mod = cu_module
        self._cuda = cuda_lib
        self._funcs = {}
        self._max_smem = {}

    def get_function(self, name: str, max_dynamic_smem: int = 0):
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            err = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("utf8"))
            _check_cuda(err, f"cuModuleGetFunction({name})")
            static_smem = ctypes.c_int(0)
            self._cuda.cuFuncGetAttribute(ctypes.byref(static_smem), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
            if static_smem.value >= 24 * 1024 or max_dynamic_smem > 0:
                self._cuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
            self._funcs[name] = fn
            self._max_smem[name] = 48 * 1024
        fn = self._funcs[name]
        if max_dynamic_smem > self._max_smem[name]:
            self._cuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
            err = self._cuda.cuFuncSetAttribute(
                fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(max_dynamic_smem)
            )
            _check_cuda(err, f"cuFuncSetAttribute({name}, smem={max_dynamic_smem})")
            self._max_smem[name] = int(max_dynamic_smem)
        return fn

    def inspect(self, name: str) -> dict[str, int]:
        fn = self.get_function(name)
        out = {}
        for k, attr in (
            ("static_smem", CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            ("local_bytes", CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            ("num_regs", CU_FUNC_ATTRIBUTE_NUM_REGS),
        ):
            v = ctypes.c_int(0)
            self._cuda.cuFuncGetAttribute(ctypes.byref(v), attr, fn)
            out[k] = v.value
        return out

    def launch(self, name: str, grid, block, args, smem: int = 0, stream=None) -> None:
        fn = self.get_function(name, max_dynamic_smem=smem)
        c_args = []
        for a in args:
            if isinstance(a, torch.Tensor):
                c_args.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, ctypes._SimpleCData):
                c_args.append(a)
            elif isinstance(a, int):
                c_args.append(ctypes.c_int(a))
            elif isinstance(a, float):
                c_args.append(ctypes.c_float(a))
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(a)}")
        ptrs = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(x) for x in c_args))
        gx, gy, gz = (grid + (1, 1))[:3] if isinstance(grid, tuple) else (int(grid), 1, 1)
        bx, by, bz = (block + (1, 1))[:3] if isinstance(block, tuple) else (int(block), 1, 1)
        stream_ptr = torch.cuda.current_stream().cuda_stream if stream is None else stream.cuda_stream
        err = self._cuda.cuLaunchKernel(
            fn, gx, gy, gz, bx, by, bz, int(smem), ctypes.c_void_p(stream_ptr), ptrs, None
        )
        _check_cuda(err, f"cuLaunchKernel({name})")


def compile_cuda(source: str, name: str = "kernel.cu", extra_opts=()) -> CompiledModule:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    # Force primary CUDA context initialization before calling driver API.
    torch.empty(1, device="cuda")
    dev = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"compute_{major}{minor}"

    key = (dev, arch, tuple(extra_opts), hashlib.sha256(source.encode("utf8")).hexdigest())
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]

    nvrtc, cuda = _load_libs()
    use_cubin = hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    target_arch = f"sm_{major}{minor}" if use_cubin else arch

    def _compile_image(arch_flag: str, want_cubin: bool) -> bytes:
        prog = ctypes.c_void_p()
        err = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf8"), name.encode("utf8"), 0, None, None)
        if err != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed ({err})")

        opts = [f"--gpu-architecture={arch_flag}", "--std=c++17", *extra_opts]
        c_opts = (ctypes.c_char_p * len(opts))(*(o.encode("utf8") for o in opts))
        comp_err = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)

        log_size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log = ""
        if log_size.value > 1:
            buf = ctypes.create_string_buffer(log_size.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            log = buf.value.decode("utf8", errors="replace")

        if comp_err != 0:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile failed ({comp_err}) for {name} ({arch_flag}):\n{log}")

        img_size = ctypes.c_size_t()
        if want_cubin:
            nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(img_size))
            img_buf = ctypes.create_string_buffer(img_size.value)
            nvrtc.nvrtcGetCUBIN(prog, img_buf)
        else:
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(img_size))
            img_buf = ctypes.create_string_buffer(img_size.value)
            nvrtc.nvrtcGetPTX(prog, img_buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return img_buf.raw

    image = _compile_image(target_arch, use_cubin)
    mod = ctypes.c_void_p()
    err = cuda.cuModuleLoadData(ctypes.byref(mod), image)
    if err != 0 and use_cubin:
        # Fall back to PTX if direct CUBIN loading is unsupported on this driver.
        image = _compile_image(arch, False)
        err = cuda.cuModuleLoadData(ctypes.byref(mod), image)
    _check_cuda(err, f"cuModuleLoadData({name})")

    cm = CompiledModule(mod, cuda)
    _MODULE_CACHE[key] = cm
    return cm
