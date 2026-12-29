// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

// Browser WASM DOM, WebGPU, WebGL2, and Canvas 2D bridge for diam-ui.

export async function mountDiamUi(wasmUrl, canvas, options = {}) {
  let exports = null;
  let rafId = 0;

  const imeInput = document.createElement("input");
  imeInput.type = "text";
  imeInput.autocomplete = "off";
  imeInput.spellcheck = false;
  imeInput.style.position = "fixed";
  imeInput.style.opacity = "0";
  imeInput.style.pointerEvents = "none";
  imeInput.style.width = "1px";
  imeInput.style.height = "1px";
  document.body.appendChild(imeInput);

  const cursorMap = ["default", "pointer", "text", "move", "ew-resize", "ns-resize"];

  const ctx2d = canvas.getContext ? canvas.getContext("2d") : null;

  const presentFramebuffer = () => {
    if (!ctx2d || !exports) return;
    if (typeof exports.diam_ui_wasm_framebuffer_ptr !== "function") return;
    const ptr = exports.diam_ui_wasm_framebuffer_ptr();
    const len = exports.diam_ui_wasm_framebuffer_len();
    const w = canvas.width;
    const h = canvas.height;
    if (ptr === 0 || len < w * h * 4 || w <= 0 || h <= 0) return;
    const view = new Uint8ClampedArray(exports.memory.buffer, ptr, w * h * 4);
    const img = new ImageData(view, w, h);
    ctx2d.putImageData(img, 0, 0);
  };

  const scheduleFrame = () => {
    if (rafId !== 0 || !exports) return;
    rafId = requestAnimationFrame((ts) => {
      rafId = 0;
      const keepAlive =
        typeof exports.diam_ui_wasm_render_frame === "function"
          ? exports.diam_ui_wasm_render_frame(ts)
          : exports.diam_ui_wasm_on_frame(ts);
      presentFramebuffer();
      if (keepAlive !== 0) {
        scheduleFrame();
      }
    });
  };

  const imports = {
    env: {
      diam_js_request_frame: scheduleFrame,
      diam_js_set_ime_rect: (x, y, w, h) => {
        imeInput.style.left = `${x}px`;
        imeInput.style.top = `${y}px`;
        imeInput.style.width = `${Math.max(1, w)}px`;
        imeInput.style.height = `${Math.max(1, h)}px`;
      },
      diam_js_set_cursor: (cursorId) => {
        canvas.style.cursor = cursorMap[cursorId] || "default";
      },
      diam_js_read_clipboard_request: () => {
        if (navigator.clipboard && navigator.clipboard.readText) {
          void navigator.clipboard.readText();
        }
      },
      diam_js_write_clipboard: (ptr, len) => {
        if (!exports || !navigator.clipboard || !navigator.clipboard.writeText) return;
        const bytes = new Uint8Array(exports.memory.buffer, ptr, len);
        const text = new TextDecoder("utf-8").decode(bytes);
        void navigator.clipboard.writeText(text);
      }
    }
  };

  const response = await fetch(wasmUrl);
  const bytes = await response.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  exports = instance.exports;

  if (typeof exports.diam_ui_wasm_init === "function") {
    exports.diam_ui_wasm_init(Math.max(1, canvas.width || 1280), Math.max(1, canvas.height || 720));
  }

  const forwardPointer = (action, e) => {
    if (typeof exports.diam_ui_wasm_pointer_event === "function") {
      exports.diam_ui_wasm_pointer_event(action, e.pointerId >>> 0, e.button >>> 0, e.clientX, e.clientY);
    } else {
      exports.diam_ui_wasm_on_pointer(action, e.pointerId >>> 0, e.button >>> 0, e.clientX, e.clientY);
    }
  };

  canvas.addEventListener("pointermove", (e) => {
    const events = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [e];
    for (const item of events) {
      forwardPointer(0, item);
    }
    scheduleFrame();
  });

  canvas.addEventListener("pointerdown", (e) => {
    forwardPointer(1, e);
    scheduleFrame();
  });

  canvas.addEventListener("pointerup", (e) => {
    forwardPointer(2, e);
    scheduleFrame();
  });

  canvas.addEventListener("wheel", (e) => {
    if (typeof exports.diam_ui_wasm_wheel_event === "function") {
      exports.diam_ui_wasm_wheel_event(e.deltaX, e.deltaY);
      scheduleFrame();
    }
  }, { passive: true });

  window.addEventListener("keydown", (e) => {
    if (typeof exports.diam_ui_wasm_key_event === "function") {
      exports.diam_ui_wasm_key_event(e.keyCode >>> 0, 1);
    } else {
      exports.diam_ui_wasm_on_key(e.keyCode >>> 0, 1);
    }
    scheduleFrame();
  });

  window.addEventListener("keyup", (e) => {
    if (typeof exports.diam_ui_wasm_key_event === "function") {
      exports.diam_ui_wasm_key_event(e.keyCode >>> 0, 0);
    } else {
      exports.diam_ui_wasm_on_key(e.keyCode >>> 0, 0);
    }
    scheduleFrame();
  });

  const resizeObserver = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const rect = entry.contentRect;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
      if (typeof exports.diam_ui_wasm_resize === "function") {
        exports.diam_ui_wasm_resize(Math.round(rect.width), Math.round(rect.height), dpr);
      } else {
        exports.diam_ui_wasm_on_resize(Math.round(rect.width), Math.round(rect.height), dpr);
      }
      scheduleFrame();
    }
  });
  resizeObserver.observe(canvas);

  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const pushTheme = () => {
    exports.diam_ui_wasm_on_theme(darkQuery.matches ? 1 : 0, motionQuery.matches ? 1 : 0);
    scheduleFrame();
  };
  darkQuery.addEventListener("change", pushTheme);
  motionQuery.addEventListener("change", pushTheme);
  pushTheme();

  if (options.backdropFilter && canvas.style) {
    canvas.style.backdropFilter = options.backdropFilter;
  }

  let backend = "canvas2d";
  if (navigator.gpu) {
    backend = "webgpu";
  } else if (canvas.getContext("webgl2")) {
    backend = "webgl2";
  }

  scheduleFrame();

  return {
    backend,
    dispose: () => {
      if (rafId !== 0) cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      darkQuery.removeEventListener("change", pushTheme);
      motionQuery.removeEventListener("change", pushTheme);
      imeInput.remove();
    }
  };
}