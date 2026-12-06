"""Add --torq_device_allocator=cpu to every Torq NPU session in this process and its children.
On these Coralboards the default dmabuf allocator fails with 'failed to writeXram()'.
Active only while this folder is on PYTHONPATH."""
try:
    import torq.runtime.vmfb as _vm
    _orig = _vm.VMFBInferenceRunner.__init__
    def _init(self, *a, runtime_flags=None, **kw):
        flags = list(runtime_flags or [])
        if not any(f.startswith("--torq_device_allocator") for f in flags):
            flags.append("--torq_device_allocator=cpu")
        _orig(self, *a, runtime_flags=flags, **kw)
    _vm.VMFBInferenceRunner.__init__ = _init
except Exception:
    pass
