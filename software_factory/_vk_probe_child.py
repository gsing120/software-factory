"""Native Vulkan calls, run only in a child process: ``python -I <this file>``.

A driver fault, a hang or a JIT crash must not take ``sf`` down, so nothing here
is ever imported by the parent for its effects. Standard library only; no
package imports.

    probe                                     ask the driver who it is
    clear <width> <height> <runs> <out.rgba>  clear an image, copy it, read it back

Prints one JSON object. Exit 0 done, 3 a Vulkan call failed, 4 no loader.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

LOADERS = ("libvulkan.so.1", "libvulkan.dylib", "vulkan-1.dll")
u8, u32, i32, u64, f32 = ctypes.c_uint8, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_float
ptr = ctypes.c_void_p
size_t = ctypes.c_size_t

API_1_1 = (1 << 22) | (1 << 12)
FORMAT_R8G8B8A8_UNORM = 37
QUEUE_FAMILY_IGNORED = 0xFFFFFFFF
LAYOUT_UNDEFINED, LAYOUT_TRANSFER_SRC, LAYOUT_TRANSFER_DST = 0, 6, 7
ACCESS_TRANSFER_READ, ACCESS_TRANSFER_WRITE, ACCESS_HOST_READ = 0x800, 0x1000, 0x2000
STAGE_TOP, STAGE_TRANSFER, STAGE_HOST = 0x1, 0x1000, 0x4000
MEM_DEVICE_LOCAL, MEM_HOST_VISIBLE, MEM_HOST_COHERENT = 0x1, 0x2, 0x4
CLEAR_RGBA = (0.25, 0.5, 0.75, 1.0)


class VulkanError(Exception):
    pass


def _struct(name: str, fields: list[tuple[str, type]]) -> type[ctypes.Structure]:
    return type(name, (ctypes.Structure,), {"_fields_": fields})


AppInfo = _struct("AppInfo", [("sType", i32), ("pNext", ptr), ("pApplicationName", ctypes.c_char_p),
                              ("applicationVersion", u32), ("pEngineName", ctypes.c_char_p),
                              ("engineVersion", u32), ("apiVersion", u32)])
InstanceInfo = _struct("InstanceInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("pApplicationInfo", ptr),
                                        ("enabledLayerCount", u32), ("ppEnabledLayerNames", ptr),
                                        ("enabledExtensionCount", u32), ("ppEnabledExtensionNames", ptr)])
DriverProps = _struct("DriverProps", [("sType", i32), ("pNext", ptr), ("driverID", i32),
                                      ("driverName", ctypes.c_char * 256), ("driverInfo", ctypes.c_char * 256),
                                      ("conformance", u8 * 4)])
# Only the head of VkPhysicalDeviceProperties is read; the rest is opaque padding
# (824 bytes in all on 64-bit).
Props2 = _struct("Props2", [("sType", i32), ("pNext", ptr), ("properties", u64 * 103)])
QueueFamily = _struct("QueueFamily", [("queueFlags", u32), ("queueCount", u32), ("timestampValidBits", u32),
                                      ("granularity", u32 * 3)])
QueueInfo = _struct("QueueInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("queueFamilyIndex", u32),
                                  ("queueCount", u32), ("pQueuePriorities", ptr)])
DeviceInfo = _struct("DeviceInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("queueCreateInfoCount", u32),
                                    ("pQueueCreateInfos", ptr), ("enabledLayerCount", u32),
                                    ("ppEnabledLayerNames", ptr), ("enabledExtensionCount", u32),
                                    ("ppEnabledExtensionNames", ptr), ("pEnabledFeatures", ptr)])
ImageInfo = _struct("ImageInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("imageType", i32),
                                  ("format", i32), ("extent", u32 * 3), ("mipLevels", u32), ("arrayLayers", u32),
                                  ("samples", i32), ("tiling", i32), ("usage", u32), ("sharingMode", i32),
                                  ("queueFamilyIndexCount", u32), ("pQueueFamilyIndices", ptr),
                                  ("initialLayout", i32)])
BufferInfo = _struct("BufferInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("size", u64),
                                    ("usage", u32), ("sharingMode", i32), ("queueFamilyIndexCount", u32),
                                    ("pQueueFamilyIndices", ptr)])
MemoryReq = _struct("MemoryReq", [("size", u64), ("alignment", u64), ("memoryTypeBits", u32)])
MemoryType = _struct("MemoryType", [("propertyFlags", u32), ("heapIndex", u32)])
MemoryHeap = _struct("MemoryHeap", [("size", u64), ("flags", u32)])
MemoryProps = _struct("MemoryProps", [("memoryTypeCount", u32), ("memoryTypes", MemoryType * 32),
                                      ("memoryHeapCount", u32), ("memoryHeaps", MemoryHeap * 16)])
AllocInfo = _struct("AllocInfo", [("sType", i32), ("pNext", ptr), ("allocationSize", u64), ("memoryTypeIndex", u32)])
PoolInfo = _struct("PoolInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("queueFamilyIndex", u32)])
CmdAllocInfo = _struct("CmdAllocInfo", [("sType", i32), ("pNext", ptr), ("commandPool", u64), ("level", i32),
                                        ("commandBufferCount", u32)])
BeginInfo = _struct("BeginInfo", [("sType", i32), ("pNext", ptr), ("flags", u32), ("pInheritanceInfo", ptr)])
Range = _struct("Range", [("aspectMask", u32), ("baseMipLevel", u32), ("levelCount", u32),
                          ("baseArrayLayer", u32), ("layerCount", u32)])
Barrier = _struct("Barrier", [("sType", i32), ("pNext", ptr), ("srcAccessMask", u32), ("dstAccessMask", u32),
                              ("oldLayout", i32), ("newLayout", i32), ("srcQueueFamilyIndex", u32),
                              ("dstQueueFamilyIndex", u32), ("image", u64), ("subresourceRange", Range)])
BufferImageCopy = _struct("BufferImageCopy", [("bufferOffset", u64), ("bufferRowLength", u32),
                                              ("bufferImageHeight", u32), ("aspectMask", u32), ("mipLevel", u32),
                                              ("baseArrayLayer", u32), ("layerCount", u32),
                                              ("imageOffset", i32 * 3), ("imageExtent", u32 * 3)])
SubmitInfo = _struct("SubmitInfo", [("sType", i32), ("pNext", ptr), ("waitSemaphoreCount", u32),
                                    ("pWaitSemaphores", ptr), ("pWaitDstStageMask", ptr),
                                    ("commandBufferCount", u32), ("pCommandBuffers", ptr),
                                    ("signalSemaphoreCount", u32), ("pSignalSemaphores", ptr)])
FenceInfo = _struct("FenceInfo", [("sType", i32), ("pNext", ptr), ("flags", u32)])


ref = ctypes.byref
# What a Vulkan entry point is handed here.
CArg = "ctypes._CData | ctypes._CArgObject | int | None"


def call(lib: ctypes.CDLL, name: str, restype: type | None, argtypes: list[type], *args: CArg) -> int:
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = restype, argtypes
    result = fn(*args)
    if restype is i32 and result != 0:
        raise VulkanError(f"{name} returned {result}")
    return result if restype is i32 else 0


def version(value: int) -> str:
    return f"{(value >> 22) & 0x7F}.{(value >> 12) & 0x3FF}.{value & 0xFFF}"


def load() -> tuple[ctypes.CDLL, str]:
    failures: list[str] = []
    for name in LOADERS:
        try:
            return ctypes.CDLL(name), name
        except OSError as exc:
            failures.append(f"{name}: {exc}")
    raise FileNotFoundError(f"no Vulkan loader ({'; '.join(failures)})")


def instance(lib: ctypes.CDLL) -> ptr:
    app = AppInfo(0, None, b"sf-vk", 1, b"sf", 1, API_1_1)
    info = InstanceInfo(1, None, 0, ctypes.addressof(app), 0, None, 0, None)
    handle = ptr()
    call(lib, "vkCreateInstance", i32, [ptr, ptr, ptr], ref(info), None, ref(handle))
    return handle


def physical_devices(lib: ctypes.CDLL, inst: ptr) -> list[ptr]:
    count = u32(0)
    call(lib, "vkEnumeratePhysicalDevices", i32, [ptr, ptr, ptr], inst, ref(count), None)
    handles = (ptr * max(count.value, 1))()
    call(lib, "vkEnumeratePhysicalDevices", i32, [ptr, ptr, ptr], inst, ref(count), handles)
    return [ptr(handles[i]) for i in range(count.value)]


def describe(lib: ctypes.CDLL, device: ptr) -> dict[str, object]:
    driver = DriverProps()
    driver.sType = 1000196000
    props = Props2()
    props.sType = 1000059001
    props.pNext = ctypes.addressof(driver)
    call(lib, "vkGetPhysicalDeviceProperties2", None, [ptr, ptr], device, ref(props))
    raw = bytes(props.properties)
    api, driver_version, vendor, dev, kind = (int.from_bytes(raw[k:k + 4], "little") for k in (0, 4, 8, 12, 16))
    major, minor, sub, patch = driver.conformance
    return {
        "device_name": raw[20:276].split(b"\0", 1)[0].decode("utf-8", "replace"),
        "api_version": version(api), "driver_version_raw": driver_version, "vendor_id": hex(vendor),
        "device_id": hex(dev), "device_type": kind, "driver_id": driver.driverID,
        "driver_name": driver.driverName.decode("utf-8", "replace"),
        "driver_info": driver.driverInfo.decode("utf-8", "replace"),
        "conformance_version": f"{major}.{minor}.{sub}.{patch}",
    }


def probe(lib: ctypes.CDLL) -> dict[str, object]:
    level = u32(0)
    if hasattr(lib, "vkEnumerateInstanceVersion"):
        call(lib, "vkEnumerateInstanceVersion", i32, [ptr], ref(level))
    inst = instance(lib)
    devices = [describe(lib, d) for d in physical_devices(lib, inst)]
    call(lib, "vkDestroyInstance", None, [ptr, ptr], inst, None)
    return {"instance_version": version(level.value), "devices": devices}


def memory_type(props: ctypes.Structure, bits: int, wanted: int) -> int:
    for index in range(props.memoryTypeCount):
        if bits & (1 << index) and props.memoryTypes[index].propertyFlags & wanted == wanted:
            return index
    for index in range(props.memoryTypeCount):
        if bits & (1 << index) and wanted == MEM_DEVICE_LOCAL:
            return index
    raise VulkanError("no suitable memory type")


def clear(lib: ctypes.CDLL, width: int, height: int, runs: int, out_file: Path) -> dict[str, object]:
    inst = instance(lib)
    found = physical_devices(lib, inst)
    if not found:
        raise VulkanError("the driver reports no physical device")
    gpu = found[0]
    count = u32(0)
    call(lib, "vkGetPhysicalDeviceQueueFamilyProperties", None, [ptr, ptr, ptr], gpu, ref(count), None)
    families = (QueueFamily * max(count.value, 1))()
    call(lib, "vkGetPhysicalDeviceQueueFamilyProperties", None, [ptr, ptr, ptr], gpu, ref(count), families)
    # vkCmdClearColorImage needs a graphics or compute queue.
    family = next((i for i in range(count.value) if families[i].queueFlags & 0x3), None)
    if family is None:
        raise VulkanError("no graphics or compute queue")
    priority = f32(1.0)
    queue_info = QueueInfo(2, None, 0, family, 1, ctypes.addressof(priority))
    device_info = DeviceInfo(3, None, 0, 1, ctypes.addressof(queue_info), 0, None, 0, None, None)
    device = ptr()
    call(lib, "vkCreateDevice", i32, [ptr, ptr, ptr, ptr], gpu, ref(device_info), None, ref(device))
    queue = ptr()
    call(lib, "vkGetDeviceQueue", None, [ptr, u32, u32, ptr], device, family, 0, ref(queue))
    mem_props = MemoryProps()
    call(lib, "vkGetPhysicalDeviceMemoryProperties", None, [ptr, ptr], gpu, ref(mem_props))

    def bind(kind: str, handle: u64, wanted: int) -> u64:
        req = MemoryReq()
        call(lib, f"vkGet{kind}MemoryRequirements", None, [ptr, u64, ptr], device, handle, ref(req))
        info = AllocInfo(5, None, req.size, memory_type(mem_props, req.memoryTypeBits, wanted))
        memory = u64()
        call(lib, "vkAllocateMemory", i32, [ptr, ptr, ptr, ptr], device, ref(info), None, ref(memory))
        call(lib, f"vkBind{kind}Memory", i32, [ptr, u64, u64, u64], device, handle, memory, 0)
        return memory

    image_info = ImageInfo(14, None, 0, 1, FORMAT_R8G8B8A8_UNORM, (u32 * 3)(width, height, 1), 1, 1, 1, 0,
                           0x1 | 0x2, 0, 0, None, LAYOUT_UNDEFINED)
    image = u64()
    call(lib, "vkCreateImage", i32, [ptr, ptr, ptr, ptr], device, ref(image_info), None, ref(image))
    bind("Image", image, MEM_DEVICE_LOCAL)
    size = width * height * 4
    buffer_info = BufferInfo(12, None, 0, size, 0x2, 0, 0, None)
    buffer = u64()
    call(lib, "vkCreateBuffer", i32, [ptr, ptr, ptr, ptr], device, ref(buffer_info), None, ref(buffer))
    host_memory = bind("Buffer", buffer, MEM_HOST_VISIBLE | MEM_HOST_COHERENT)

    pool_info = PoolInfo(39, None, 0x2, family)  # reset individual command buffers
    pool = u64()
    call(lib, "vkCreateCommandPool", i32, [ptr, ptr, ptr, ptr], device, ref(pool_info), None, ref(pool))
    cmd_info = CmdAllocInfo(40, None, pool.value, 0, 1)
    cmd = ptr()
    call(lib, "vkAllocateCommandBuffers", i32, [ptr, ptr, ptr], device, ref(cmd_info), ref(cmd))
    fence_info = FenceInfo(8, None, 0)
    fence = u64()
    call(lib, "vkCreateFence", i32, [ptr, ptr, ptr, ptr], device, ref(fence_info), None, ref(fence))

    span = Range(1, 0, 1, 0, 1)
    colour = (f32 * 4)(*CLEAR_RGBA)

    def barrier(src: int, dst: int, old: int, new: int, from_stage: int, to_stage: int) -> None:
        item = Barrier(45, None, src, dst, old, new, QUEUE_FAMILY_IGNORED, QUEUE_FAMILY_IGNORED, image.value, span)
        call(lib, "vkCmdPipelineBarrier", None, [ptr, u32, u32, u32, u32, ptr, u32, ptr, u32, ptr],
             cmd, from_stage, to_stage, 0, 0, None, 0, None, 1, ref(item))

    hashes: list[str] = []
    samples: list[float] = []
    first = b""
    for _ in range(runs):
        started = time.perf_counter()
        call(lib, "vkResetCommandBuffer", i32, [ptr, u32], cmd, 0)
        begin = BeginInfo(42, None, 0x1, None)
        call(lib, "vkBeginCommandBuffer", i32, [ptr, ptr], cmd, ref(begin))
        barrier(0, ACCESS_TRANSFER_WRITE, LAYOUT_UNDEFINED, LAYOUT_TRANSFER_DST, STAGE_TOP, STAGE_TRANSFER)
        call(lib, "vkCmdClearColorImage", None, [ptr, u64, i32, ptr, u32, ptr],
             cmd, image, LAYOUT_TRANSFER_DST, colour, 1, ref(span))
        barrier(ACCESS_TRANSFER_WRITE, ACCESS_TRANSFER_READ, LAYOUT_TRANSFER_DST, LAYOUT_TRANSFER_SRC,
                STAGE_TRANSFER, STAGE_TRANSFER)
        region = BufferImageCopy(0, 0, 0, 1, 0, 0, 1, (i32 * 3)(0, 0, 0), (u32 * 3)(width, height, 1))
        call(lib, "vkCmdCopyImageToBuffer", None, [ptr, u64, i32, u64, u32, ptr],
             cmd, image, LAYOUT_TRANSFER_SRC, buffer, 1, ref(region))
        call(lib, "vkCmdPipelineBarrier", None, [ptr, u32, u32, u32, u32, ptr, u32, ptr, u32, ptr],
             cmd, STAGE_TRANSFER, STAGE_HOST, 0, 1,
             ref(_struct("Global", [("sType", i32), ("pNext", ptr), ("src", u32), ("dst", u32)])(
                 46, None, ACCESS_TRANSFER_WRITE, ACCESS_HOST_READ)),
             0, None, 0, None)
        call(lib, "vkEndCommandBuffer", i32, [ptr], cmd)
        submit = SubmitInfo(4, None, 0, None, None, 1, ctypes.addressof(cmd), 0, None)
        call(lib, "vkQueueSubmit", i32, [ptr, u32, ptr, u64], queue, 1, ref(submit), fence)
        call(lib, "vkWaitForFences", i32, [ptr, u32, ptr, u32, u64], device, 1, ref(fence), 1, 10_000_000_000)
        call(lib, "vkResetFences", i32, [ptr, u32, ptr], device, 1, ref(fence))
        mapped = ptr()
        call(lib, "vkMapMemory", i32, [ptr, u64, u64, u64, u32, ptr], device, host_memory, 0, size, 0, ref(mapped))
        frame = ctypes.string_at(mapped.value, size)
        call(lib, "vkUnmapMemory", None, [ptr, u64], device, host_memory)
        samples.append((time.perf_counter() - started) * 1000)
        hashes.append(hashlib.sha256(frame).hexdigest())
        first = first or frame

    with out_file.open("wb") as handle:
        handle.write(first)
    device_info_out = describe(lib, gpu)
    call(lib, "vkDeviceWaitIdle", i32, [ptr], device)
    call(lib, "vkDestroyDevice", None, [ptr, ptr], device, None)
    call(lib, "vkDestroyInstance", None, [ptr, ptr], inst, None)
    expected = [round(c * 255) for c in CLEAR_RGBA]
    wrong = sum(1 for i, byte in enumerate(first) if abs(byte - expected[i % 4]) > 1)
    return {"samples_ms": samples, "raw_sha256": hashes, "byte_length": len(first), "wrong_bytes": wrong,
            "devices": [device_info_out]}


def main(argv: list[str]) -> int:
    out: dict[str, object] = {}
    try:
        lib, out["loader"] = load()
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc), "code": "loader_missing"}))
        return 4
    try:
        if argv[:1] == ["probe"]:
            out.update(probe(lib))
        elif argv[:1] == ["clear"] and len(argv) == 5:
            out.update(clear(lib, int(argv[1]), int(argv[2]), int(argv[3]), Path(argv[4])))
        else:
            print(json.dumps({"error": "usage: probe | clear W H RUNS OUT", "code": "usage"}))
            return 2
    except (VulkanError, AttributeError) as exc:
        print(json.dumps({**out, "error": str(exc), "code": "vulkan_error"}))
        return 3
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
