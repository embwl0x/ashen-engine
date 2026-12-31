"""Hands bytes that OpenGL holds to Vulkan: what SlangPy and ModernGL do not offer for it, with ctypes.

Shared: Vulkan makes a buffer and a timeline semaphore that OpenGL imports (GL_EXT_memory_object_fd,
GL_EXT_semaphore_fd, GL_NV_timeline_semaphore). OpenGL copies into the buffer and signals. Vulkan waits, takes the
buffer over from outside (VK_QUEUE_FAMILY_EXTERNAL), reads it, gives it back and signals in turn, and OpenGL waits
for that before the next copy. Nothing passes through this side.

Copied: where the card cannot share, the bytes are read back and uploaded again.

Both are used alike:

    transport.fill(buffer_of_opengl, size)      # with the OpenGL context current
    encoder = device.create_command_encoder()
    transport.acquire(encoder)
    ...                                         # record what reads transport.buffer
    transport.release(encoder)
    transport.submit(encoder.finish())

Values from the Khronos registry (EXT_external_objects, EXT_external_objects_fd, NV_timeline_semaphore) and
vulkan_core.h."""
import ctypes as ct
import os

import numpy as np

# OpenGL
GL_EXTENSIONS, GL_NUM_EXTENSIONS = 0x1F03, 0x821D
GL_BUFFER_UPDATE_BARRIER_BIT = 0x200
GL_DEDICATED_MEMORY_OBJECT_EXT, GL_HANDLE_TYPE_OPAQUE_FD_EXT = 0x9581, 0x9586
GL_DEVICE_UUID_EXT = 0x9597
GL_SEMAPHORE_TYPE_NV, GL_SEMAPHORE_TYPE_TIMELINE_NV, GL_TIMELINE_SEMAPHORE_VALUE_NV = 0x95B3, 0x95B5, 0x9595
# Vulkan
VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 44, 1000059001
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004
VK_QUEUE_FAMILY_EXTERNAL, VK_WHOLE_SIZE, VK_QUEUE_GRAPHICS_BIT = 0xFFFFFFFE, 0xFFFFFFFFFFFFFFFF, 1
VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT = 0x10000, 0x8000, 0x10000

EXTENSIONS = ("GL_EXT_memory_object", "GL_EXT_memory_object_fd", "GL_EXT_semaphore", "GL_EXT_semaphore_fd",
              "GL_NV_timeline_semaphore")
BLOCK = 1 << 20          # a shared buffer grows in whole blocks, so that a little more does not make a new one


class Unshared(RuntimeError):
    """This card and these drivers cannot share the memory."""


class MemoryRequirements(ct.Structure):
    _fields_ = [("size", ct.c_uint64), ("alignment", ct.c_uint64), ("memoryTypeBits", ct.c_uint32)]


class BufferBarrier(ct.Structure):
    _fields_ = [("sType", ct.c_uint32), ("pNext", ct.c_void_p), ("srcAccessMask", ct.c_uint32),
                ("dstAccessMask", ct.c_uint32), ("srcQueueFamilyIndex", ct.c_uint32),
                ("dstQueueFamilyIndex", ct.c_uint32), ("buffer", ct.c_uint64), ("offset", ct.c_uint64),
                ("size", ct.c_uint64)]


class DeviceId(ct.Structure):
    _fields_ = [("sType", ct.c_uint32), ("pNext", ct.c_void_p), ("deviceUUID", ct.c_ubyte * 16),
                ("driverUUID", ct.c_ubyte * 16), ("deviceLUID", ct.c_ubyte * 8), ("deviceNodeMask", ct.c_uint32),
                ("deviceLUIDValid", ct.c_uint32)]


class _GL:
    """Functions of OpenGL by name from eglGetProcAddress. The context of ModernGL must be current."""

    def __init__(self):
        egl = ct.CDLL("libEGL.so.1")
        egl.eglGetProcAddress.restype = ct.c_void_p
        egl.eglGetProcAddress.argtypes = [ct.c_char_p]
        self._address = egl.eglGetProcAddress
        u, i, e, p, s, q = ct.c_uint, ct.c_int, ct.c_uint, ct.c_void_p, ct.c_ssize_t, ct.c_uint64
        up, ip = ct.POINTER(ct.c_uint), ct.POINTER(ct.c_int)
        self._load(("glGetError", e, []), ("glGetStringi", ct.c_char_p, [e, u]), ("glGetIntegerv", None, [e, ip]))
        count = ct.c_int()
        self.glGetIntegerv(GL_NUM_EXTENSIONS, ct.byref(count))
        found = {self.glGetStringi(GL_EXTENSIONS, k).decode() for k in range(count.value)}
        missing = [name for name in EXTENSIONS if name not in found]
        if missing:
            raise Unshared(f"OpenGL has no {', '.join(missing)}")
        self._load(
            ("glFlush", None, []), ("glFinish", None, []), ("glMemoryBarrier", None, [u]),
            ("glCreateBuffers", None, [i, up]), ("glDeleteBuffers", None, [i, up]),
            ("glCopyNamedBufferSubData", None, [u, u, s, s, s]),
            ("glCreateMemoryObjectsEXT", None, [i, up]), ("glMemoryObjectParameterivEXT", None, [u, e, ip]),
            ("glNamedBufferStorageMemEXT", None, [u, s, u, q]), ("glDeleteMemoryObjectsEXT", None, [i, up]),
            ("glGetUnsignedBytei_vEXT", None, [e, u, p]), ("glImportMemoryFdEXT", None, [u, q, e, i]),
            ("glCreateSemaphoresNV", None, [i, up]), ("glSemaphoreParameterivNV", None, [u, e, ip]),
            ("glSemaphoreParameterui64vEXT", None, [u, e, ct.POINTER(q)]),
            ("glImportSemaphoreFdEXT", None, [u, e, i]), ("glDeleteSemaphoresEXT", None, [i, up]),
            ("glSignalSemaphoreEXT", None, [u, u, up, u, up, up]), ("glWaitSemaphoreEXT", None, [u, u, up, u, up, up]))

    def _load(self, *functions):
        for name, result, arguments in functions:
            address = self._address(name.encode())
            if not address:
                raise Unshared(f"OpenGL gives no {name}")
            setattr(self, name, ct.CFUNCTYPE(result, *arguments)(address))

    def check(self, where):
        error = self.glGetError()
        if error:
            raise Unshared(f"OpenGL error 0x{error:04x} at {where}")


class _Vulkan:
    """A few functions of Vulkan on the device SlangPy made."""

    def __init__(self, spy, device):
        self.lib = ct.CDLL("libvulkan.so.1")
        handles = {h.type: h.value for h in device.native_handles}
        kinds = spy.NativeHandleType
        self.physical, self.device = handles[kinds.VkPhysicalDevice], handles[kinds.VkDevice]
        lib = self.lib
        lib.vkGetBufferMemoryRequirements.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(MemoryRequirements)]
        lib.vkGetPhysicalDeviceProperties2.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.vkGetPhysicalDeviceQueueFamilyProperties.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.c_void_p]
        lib.vkCmdPipelineBarrier.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
                                             ct.c_void_p, ct.c_uint32, ct.POINTER(BufferBarrier), ct.c_uint32,
                                             ct.c_void_p]
        count = ct.c_uint32()
        lib.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, ct.byref(count), None)
        families = (ct.c_uint32 * (6 * count.value))()          # VkQueueFamilyProperties: six words
        lib.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, ct.byref(count), families)
        # SlangPy submits to the graphics queue.
        self.family = next(k for k in range(count.value) if families[6 * k] & VK_QUEUE_GRAPHICS_BIT)

    def uuid(self):
        ident = DeviceId(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
        properties = (ct.c_ubyte * 4096)()                      # VkPhysicalDeviceProperties2, of which only the chain
        ct.c_uint32.from_buffer(properties, 0).value = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
        ct.c_void_p.from_buffer(properties, 8).value = ct.addressof(ident)
        self.lib.vkGetPhysicalDeviceProperties2(self.physical, properties)
        return bytes(ident.deviceUUID)

    def size_of(self, buffer):
        out = MemoryRequirements()
        self.lib.vkGetBufferMemoryRequirements(self.device, buffer.native_handle.value, ct.byref(out))
        return out.size

    def transfer(self, encoder, buffer, acquire):
        """Take a buffer over from outside Vulkan, or give it back, at this place of the encoder."""
        def record(handle):
            barrier = BufferBarrier(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER)
            both = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
            barrier.srcAccessMask, barrier.dstAccessMask = (0, both) if acquire else (both, 0)
            barrier.srcQueueFamilyIndex, barrier.dstQueueFamilyIndex = (
                (VK_QUEUE_FAMILY_EXTERNAL, self.family) if acquire else (self.family, VK_QUEUE_FAMILY_EXTERNAL))
            barrier.buffer, barrier.offset, barrier.size = buffer.native_handle.value, 0, VK_WHOLE_SIZE
            self.lib.vkCmdPipelineBarrier(handle.value, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, None, 1, ct.byref(barrier), 0, None)
        encoder.execute_callback(record)


def _usage(spy):
    usage = spy.BufferUsage
    return usage.shader_resource | usage.copy_destination | usage.copy_source


def _fits(buffer, size):
    return buffer is not None and size <= buffer.size <= 2 * size + BLOCK


class Copied:
    """The bytes read back and uploaded again."""
    shared = False

    def __init__(self, spy, device):
        self.spy, self.device = spy, device
        self.buffer = self._data = None

    def fill(self, source, size):
        self._data = np.frombuffer(source.read(size), "u1").copy()
        if not _fits(self.buffer, size):
            self.device.wait_for_idle()
            self.buffer = self.device.create_buffer(size=(size + BLOCK - 1) // BLOCK * BLOCK, usage=_usage(self.spy))

    def acquire(self, encoder):
        encoder.upload_buffer_data(self.buffer, 0, self._data)
        encoder.global_barrier()

    def release(self, encoder):
        self._data = None

    def submit(self, commands):
        self.device.submit_command_buffer(commands)

    def close(self):
        self.buffer = self._data = None


class Shared:
    """Memory of the card that both OpenGL and Vulkan hold. Raises Unshared where that cannot be."""
    shared = True

    def __init__(self, spy, device, ctx):
        self.spy, self.device, self.ctx = spy, device, ctx
        self.gl = _GL()
        self.vk = _Vulkan(spy, device)
        theirs = (ct.c_ubyte * 16)()
        self.gl.glGetUnsignedBytei_vEXT(GL_DEVICE_UUID_EXT, 0, theirs)
        self.gl.check("glGetUnsignedBytei_vEXT")
        if bytes(theirs) != self.vk.uuid():
            raise Unshared("OpenGL draws on another device than the one that follows the rays")
        self.buffer = None
        self.name = self.memory = self.semaphore = 0
        self.value = 0                  # of the timeline, what Vulkan signals last
        try:
            self._semaphore()
        except Unshared:
            raise
        except Exception as exc:
            raise Unshared(f"No shared semaphore: {exc}") from None

    def _semaphore(self):
        self.fence = self.device.create_fence(initial_value=0, shared=True)
        handle = self.fence.shared_handle
        semaphore = ct.c_uint()
        self.gl.glCreateSemaphoresNV(1, ct.byref(semaphore))        # glGenSemaphoresEXT only reserves the name
        self.semaphore = semaphore.value
        kind = ct.c_int(GL_SEMAPHORE_TYPE_TIMELINE_NV)
        self.gl.glSemaphoreParameterivNV(self.semaphore, GL_SEMAPHORE_TYPE_NV, ct.byref(kind))
        # SlangPy closes its own descriptor, so OpenGL gets a copy, which it keeps.
        self.gl.glImportSemaphoreFdEXT(self.semaphore, GL_HANDLE_TYPE_OPAQUE_FD_EXT, os.dup(handle.value))
        self.gl.check("the shared semaphore")

    def _reserve(self, size):
        if _fits(self.buffer, size):
            return
        self._free()
        size = (size + BLOCK - 1) // BLOCK * BLOCK
        buffer = self.device.create_buffer(size=size, usage=_usage(self.spy) | self.spy.BufferUsage.shared)
        handle = buffer.shared_handle
        if handle.type != self.spy.NativeHandleType.file_descriptor:
            raise Unshared(f"Vulkan gives a {handle.type} and no file descriptor")
        memory, name = ct.c_uint(), ct.c_uint()
        self.gl.glCreateMemoryObjectsEXT(1, ct.byref(memory))
        self.memory = memory.value
        dedicated = ct.c_int(1)             # SlangPy gives a shared buffer memory of its own
        self.gl.glMemoryObjectParameterivEXT(self.memory, GL_DEDICATED_MEMORY_OBJECT_EXT, ct.byref(dedicated))
        self.gl.glImportMemoryFdEXT(self.memory, self.vk.size_of(buffer), GL_HANDLE_TYPE_OPAQUE_FD_EXT, os.dup(handle.value))
        self.gl.check("glImportMemoryFdEXT")
        self.gl.glCreateBuffers(1, ct.byref(name))
        self.name = name.value
        self.gl.glNamedBufferStorageMemEXT(self.name, size, self.memory, 0)
        self.gl.check("glNamedBufferStorageMemEXT")
        self.buffer = buffer

    def _gl_semaphore(self, value, call):
        v, name = ct.c_uint64(value), ct.c_uint(self.name)
        self.gl.glSemaphoreParameterui64vEXT(self.semaphore, GL_TIMELINE_SEMAPHORE_VALUE_NV, ct.byref(v))
        call(self.semaphore, 1, ct.byref(name), 0, None, None)

    def fill(self, source, size):
        self._reserve(size)
        if self.value:
            self._gl_semaphore(self.value, self.gl.glWaitSemaphoreEXT)     # Vulkan has read what came last
        self.gl.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT)
        self.gl.glCopyNamedBufferSubData(source.glo, self.name, 0, 0, size)
        self.value += 1
        self._gl_semaphore(self.value, self.gl.glSignalSemaphoreEXT)
        self.gl.glFlush()                   # Vulkan waits for commands the driver might still hold back
        self.gl.check("handing over to Vulkan")

    def acquire(self, encoder):
        self.vk.transfer(encoder, self.buffer, True)

    def release(self, encoder):
        self.vk.transfer(encoder, self.buffer, False)

    def submit(self, commands):
        self.device.submit_command_buffers([commands], wait_fences=[self.fence], wait_fence_values=[self.value],
                                           signal_fences=[self.fence], signal_fence_values=[self.value + 1])
        self.value += 1             # only now, or a failed submit would have OpenGL wait for ever

    def _free(self):
        """Let go of the buffer once neither side works on it."""
        if self.buffer is None and not self.name and not self.memory:
            return
        self.gl.glFinish()
        self.device.wait_for_idle()
        name, memory = ct.c_uint(self.name), ct.c_uint(self.memory)
        if self.name:
            self.gl.glDeleteBuffers(1, ct.byref(name))
        if self.memory:
            self.gl.glDeleteMemoryObjectsEXT(1, ct.byref(memory))
        self.name = self.memory = 0
        self.buffer = None

    def close(self):
        """With the OpenGL context current."""
        self._free()
        if self.semaphore:
            semaphore = ct.c_uint(self.semaphore)
            self.gl.glDeleteSemaphoresEXT(1, ct.byref(semaphore))
            self.semaphore = 0


def transport(spy, device, ctx):
    """(Shared, None) where the card can share, else (Copied, why not). ASHEN_PATHS_SHARE=0 asks for copies."""
    if os.environ.get("ASHEN_PATHS_SHARE") == "0":
        return Copied(spy, device), "ASHEN_PATHS_SHARE=0"
    try:
        return Shared(spy, device, ctx), None
    except (Unshared, OSError) as exc:
        return Copied(spy, device), str(exc)
