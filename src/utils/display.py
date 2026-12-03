import cv2

_HAS_HIGHGUI = hasattr(cv2, 'imshow')

from .text_utils import put_text


class Display:
    def __init__(self, title="CUIA AR"):
        self.title = title
        self._running = True
        self._scale = 1.0

        if _HAS_HIGHGUI:
            self._backend = "opencv"
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 640, 480)
        else:
            self._backend = "tk"
            self._init_tk()

    def _init_tk(self):
        import tkinter as tk
        from PIL import Image, ImageTk
        self._Image = Image
        self._ImageTk = ImageTk
        self.root = tk.Tk()
        self.root.title(self.title)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda e: self._on_close())
        self._tk_key = None
        self.root.bind("<Key>", self._on_key)

    def _on_key(self, event):
        self._tk_key = event.keysym

    def _on_close(self):
        self._running = False

    def set_scale(self, s):
        self._scale = max(0.25, min(3.0, s))

    def get_scale(self):
        return self._scale

    def show(self, frame):
        if not self._running:
            return None
        if self._backend == "opencv":
            if abs(self._scale - 1.0) > 0.01:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (int(w * self._scale), int(h * self._scale)))
            cv2.imshow(self.title, frame)
            key = cv2.waitKey(1) & 0xFF
            return key
        else:
            if abs(self._scale - 1.0) > 0.01:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (int(w * self._scale), int(h * self._scale)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = self._Image.fromarray(rgb)
            imgtk = self._ImageTk.PhotoImage(image=img)
            self.label.imgtk = imgtk
            self.label.configure(image=imgtk)
            self.root.update()
            key = self._tk_key
            self._tk_key = None
            return key

    def is_running(self):
        return self._running

    def destroy(self):
        self._running = False
        if self._backend == "opencv":
            cv2.destroyAllWindows()
        else:
            try:
                self.root.destroy()
            except Exception:
                pass
