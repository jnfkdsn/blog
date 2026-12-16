"""Query the CUDA driver only when a kernel is loaded for device measurements."""
import ctypes


def resources(kernel):
    """Ask the driver about the loaded cubin, using its actual shared allocation."""
    kernel._init_handles()
    cuda = ctypes.CDLL('libcuda.so.1')
    occ = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occ.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_size_t]
    blocks = ctypes.c_int()
    status = occ(ctypes.byref(blocks), ctypes.c_void_p(kernel.function),
                 kernel.metadata.num_warps * 32, kernel.metadata.shared)
    if status:
        raise RuntimeError(f'cuOccupancyMaxActiveBlocksPerMultiprocessor: {status}')
    props = {}
    for name, attr in [('max_threads_per_sm', 39), ('registers_per_sm', 82),
                       ('shared_bytes_per_sm', 81), ('warp_size', 10)]:
        value = ctypes.c_int()
        if cuda.cuDeviceGetAttribute(ctypes.byref(value), attr, 0):
            raise RuntimeError(f'cuDeviceGetAttribute: {attr}')
        props[name] = value.value
    return {'registers_per_thread': kernel.n_regs,
            'local_bytes_per_thread': kernel.n_spills * 4,
            'triton_n_spills': kernel.n_spills,
            'shared_bytes_per_cta': kernel.metadata.shared,
            'max_active_ctas_per_sm': blocks.value,
            'max_active_warps_per_sm': blocks.value * kernel.metadata.num_warps,
            'device_limits': props}
