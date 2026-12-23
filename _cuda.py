"""Optional NVRTC implementation of the published tree traversal for Windows."""

import ctypes as ct
import os
from pathlib import Path

import torch

# Columns are contiguous. The second grid dimension selects a spatial fold.
# Each fold has its own thresholds, training medians and log-scale intercept.
_CUDA_SOURCE = b"""
extern "C" __global__ void score(const double *x, const double *value,
 const int *nodes, const double *median, const double *base, double *out,
 int n, int count, int dim) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const int fold = blockIdx.y;
    double total = base[fold];
    for (int k=0; k<count; ++k) {
        const int offset = (fold*count+k)*32;
        int j = offset;
        while (nodes[j] >= 0) {
            int info=nodes[j], c=info & 255;
            double f=x[c*n+row];
            if (f!=f) f=median[fold*dim+c];
            j=offset+((f<=value[j]) ? ((info>>8)&255) : ((info>>16)&255));
        }
        total+=value[j];
    }
    out[fold*n+row] = exp(total)/20.0;
}
"""


def _checked(code):
    if code:
        raise RuntimeError(f"CUDA driver or NVRTC returned {code}")


class CudaTrees:
    """NVRTC in-memory kernel. All thresholds and traversals use float64."""

    def __init__(self, device, trees):
        if os.name != "nt":
            raise RuntimeError("This NVRTC loader targets Windows")
        self.device = device
        with torch.cuda.device(device):
            self.driver = ct.WinDLL("nvcuda.dll")
            self.compile()
            self.params = {
                kind: tuple(torch.as_tensor(v, device=device) for v in models)
                for kind, models in trees.items()
            }

    def compile(self):
        P = ct.c_void_p
        lib = Path(torch.__file__).parent / "lib"
        dll = next(p for p in lib.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        nv = ct.WinDLL(str(dll))
        prog, size = P(), ct.c_size_t()
        _checked(nv.nvrtcCreateProgram(ct.byref(prog), _CUDA_SOURCE, b"gdpp.cu", 0, None, None))
        try:
            cap = "".join(map(str, torch.cuda.get_device_capability(self.device)))
            options = (ct.c_char_p * 1)(f"--gpu-architecture=compute_{cap}".encode())
            if nv.nvrtcCompileProgram(prog, 1, options):
                _checked(nv.nvrtcGetProgramLogSize(prog, ct.byref(size)))
                msg = ct.create_string_buffer(size.value)
                _checked(nv.nvrtcGetProgramLog(prog, msg))
                raise RuntimeError(msg.value.decode(errors="replace"))
            _checked(nv.nvrtcGetPTXSize(prog, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            _checked(nv.nvrtcGetPTX(prog, ptx))
        finally:
            nv.nvrtcDestroyProgram(ct.byref(prog))
        self.module, self.kernel = P(), P()
        _checked(self.driver.cuModuleLoadData(ct.byref(self.module), ptx))
        _checked(self.driver.cuModuleGetFunction(ct.byref(self.kernel), self.module, b"score"))

    def predict(self, columns, shallow):
        n = columns.shape[1]
        P = ct.c_void_p
        with torch.cuda.device(self.device):
            x = torch.as_tensor(columns, device=self.device)
            params = self.params[shallow]
            out = torch.empty((5, n), dtype=torch.float64, device=self.device)
            args = [P(t.data_ptr()) for t in (x, *params, out)]
            args += [ct.c_int(k) for k in (n, params[0].shape[1], columns.shape[0])]
            offsets = (P * len(args))(*[ct.addressof(v) for v in args])
            stream = P(torch.cuda.current_stream(self.device).cuda_stream)
            _checked(
                self.driver.cuLaunchKernel(
                    self.kernel, (n + 255) // 256, 5, 1, 256, 1, 1, 0, stream, offsets, None
                )
            )
            return out.cpu().numpy()

    def close(self):
        if getattr(self, "module", None):
            with torch.cuda.device(self.device):
                _checked(self.driver.cuModuleUnload(self.module))
            self.module = None
