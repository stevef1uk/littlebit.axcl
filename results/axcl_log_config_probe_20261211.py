#!/usr/bin/env python3
"""Check AXCL initialization with an isolated, writable log configuration."""

import ctypes
import sys


class DeviceList(ctypes.Structure):
    _fields_ = [("num", ctypes.c_uint32), ("devices", ctypes.c_int32 * 256)]


class DeviceProperties(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_char * 64),
        ("uid", ctypes.c_uint64),
        ("pci_domain", ctypes.c_uint32),
        ("pci_bus", ctypes.c_uint32),
        ("pci_device", ctypes.c_uint32),
        ("temperature", ctypes.c_int32),
        ("total_mem_kib", ctypes.c_uint32),
        ("free_mem_kib", ctypes.c_uint32),
        ("total_cmm_kib", ctypes.c_uint32),
        ("free_cmm_kib", ctypes.c_uint32),
        ("cpu_load", ctypes.c_uint32),
        ("npu_load", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 32),
    ]


def check(result, name):
    if result:
        raise RuntimeError(f"{name}: {result}")


def main():
    lib = ctypes.CDLL("/usr/lib/axcl/libaxcl_rt.so")
    lib.axclInit.argtypes = [ctypes.c_char_p]
    check(lib.axclInit(sys.argv[1].encode()), "axclInit")
    try:
        devices = DeviceList()
        check(lib.axclrtGetDeviceList(ctypes.byref(devices)), "device list")
        if devices.num != 1:
            raise RuntimeError(f"expected one device, got {devices.num}")
        props = DeviceProperties()
        check(lib.axclrtGetDeviceProperties(devices.devices[0], ctypes.byref(props)),
              "device properties")
        print("CMM_KIB", props.total_cmm_kib - props.free_cmm_kib,
              "TOTAL_KIB", props.total_cmm_kib, "NPU_LOAD", props.npu_load,
              "TEMP_C", props.temperature, flush=True)
    finally:
        check(lib.axclFinalize(), "axclFinalize")


if __name__ == "__main__":
    main()
