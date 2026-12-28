# diam-ui-hal

Zero-dependency raw OS FFI hardware abstraction layer for `diam-ui`:
- Core traits: `PlatformWindow`, `WindowConfig`, `BackdropMode`, `InputEvent`, `PointerCoalescer`, `PowerState`, `OsThemeInfo`, `DisplayPosture`, and `UiDispatcher`.
- Windows backend (`win32`): Dynamic `LoadLibraryW` / `GetProcAddress` FFI for `user32.dll`, `dwmapi.dll`, `kernel32.dll`, and `uxtheme.dll`.
- Linux backends (`wayland`, `x11`): Dynamic `dlopen` / `dlsym` FFI for `libwayland-client.so.0` and `libX11.so.6`, plus `/sys/class/power_supply` AC/battery detection.

Dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`.