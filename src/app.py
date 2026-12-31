"""步骤6：Tkinter 图形界面（线程池推理、单图 + 批量、CSV 导出）。

用法：uv run python -m src.app
      uv run python -m src.app --selftest --image dataset_demo/cat/xxx.png
"""

from __future__ import annotations

import argparse
import queue
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from .config import IMG_EXTS, MODELS_DIR
from .predictor import CatDogPredictor, export_csv

CAT_COLOR = "#1f6feb"
DOG_COLOR = "#c26a1f"
MUTED = "#6b7280"


def enable_dpi_awareness() -> None:
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 - 非 Windows 或旧系统忽略
        pass


class CatDogApp(tk.Tk):
    def __init__(self, ckpt: str | Path | None = None, autoload: bool = True):
        super().__init__()
        self.title("猫狗图像分类器")
        self.geometry("1120x780")
        self.minsize(980, 700)

        self.predictor: CatDogPredictor | None = None
        self.current_path: str | None = None
        self.batch_paths: list[Path] = []
        self.batch_results: list[dict] = []
        self.stop_event = threading.Event()
        self.queue: queue.Queue = queue.Queue()
        self._photo: ImageTk.PhotoImage | None = None
        self._busy = False

        self._init_fonts()
        self._init_style()
        self._build_ui()
        self.after(80, self._poll)

        if autoload:
            default = Path(ckpt) if ckpt else self._default_ckpt()
            if default is not None:
                self.after(150, lambda p=default: self.load_model(p))
            else:
                self._set_status("未找到模型文件：请先运行 run_train.bat 训练，或点击“重新加载”选择模型")

    # ------------------------------------------------------------------ 样式
    def _init_fonts(self) -> None:
        families = set(tkfont.families(self))
        family = next((f for f in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei") if f in families), "TkDefaultFont")
        self.font_ui = (family, 10)
        self.font_big = (family, 13, "bold")
        self.font_result = (family, 30, "bold")
        self.font_small = (family, 9)

    def _init_style(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TButton", font=self.font_ui, padding=(10, 6))
        style.configure("TLabel", font=self.font_ui)
        style.configure("TCheckbutton", font=self.font_ui)
        style.configure("Treeview", font=self.font_ui, rowheight=26)
        style.configure("Treeview.Heading", font=(self.font_ui[0], 10, "bold"))

    # ------------------------------------------------------------------ 布局
    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=(16, 12, 16, 6))
        header.pack(fill="x")

        ttk.Label(header, text="猫狗图像分类器", font=self.font_big).pack(side="left")
        self.header_info = ttk.Label(header, text="模型未加载", foreground=MUTED, font=self.font_small)
        self.header_info.pack(side="left", padx=12)

        ttk.Button(header, text="关于", command=self.show_about).pack(side="right")
        self.reload_button = ttk.Button(header, text="重新加载", command=self.load_model)
        self.reload_button.pack(side="right", padx=6)
        self.model_choice = tk.StringVar(value="")
        self.model_box = ttk.Combobox(
            header, textvariable=self.model_choice, state="readonly", width=28, values=self._available_models()
        )
        self.model_box.pack(side="right", padx=6)
        if self.model_box["values"]:
            self.model_choice.set(self.model_box["values"][0])
        ttk.Label(header, text="模型：").pack(side="right")

        body = ttk.Frame(self, padding=(16, 0, 16, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # 左：预览
        left = ttk.LabelFrame(body, text="图像预览", padding=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.preview = tk.Label(
            left,
            text="点击「打开图片」选择本地猫狗照片\n（支持 png / jpg / jpeg / bmp / webp）",
            background="#f4f6f8",
            foreground=MUTED,
            font=self.font_ui,
            width=10,
            height=4,
        )
        self.preview.grid(row=0, column=0, sticky="nsew")

        # 右：结果
        right = ttk.LabelFrame(body, text="预测结果", padding=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        self.result_var = tk.StringVar(value="—")
        self.result_label = tk.Label(
            right, textvariable=self.result_var, font=self.font_result, foreground=MUTED, anchor="center"
        )
        self.result_label.grid(row=0, column=0, sticky="ew", pady=(6, 2))

        self.conf_var = tk.StringVar(value="置信度 —")
        ttk.Label(right, textvariable=self.conf_var, anchor="center").grid(row=1, column=0, sticky="ew")
        self.conf_bar = ttk.Progressbar(right, maximum=100, value=0, length=260)
        self.conf_bar.grid(row=2, column=0, sticky="ew", pady=6)

        self.detail_var = tk.StringVar(value="等待选择图片…")
        ttk.Label(right, textvariable=self.detail_var, justify="left", wraplength=340, foreground=MUTED).grid(
            row=3, column=0, sticky="w", pady=(8, 10)
        )

        self.tta_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="TTA 增强预测（水平翻转平均，稍慢）", variable=self.tta_var).grid(
            row=4, column=0, sticky="w"
        )
        self.predict_button = ttk.Button(right, text="预测当前图片", command=self.predict_current, state="disabled")
        self.predict_button.grid(row=5, column=0, sticky="ew", pady=(12, 0))

        ttk.Separator(right).grid(row=6, column=0, sticky="ew", pady=12)
        ttk.Label(right, text="操作提示", font=(self.font_ui[0], 10, "bold")).grid(row=7, column=0, sticky="w")
        ttk.Label(
            right,
            text="· 单图：打开图片后自动预测\n· 批量：打开文件夹 → 批量预测 → 导出 CSV\n· 双击列表行可回看该图预测",
            justify="left",
            foreground=MUTED,
            wraplength=340,
            font=self.font_small,
        ).grid(row=8, column=0, sticky="w", pady=(4, 0))

        # 底部：批量
        bottom = ttk.LabelFrame(self, text="批量预测", padding=(12, 8, 12, 10))
        bottom.pack(fill="both", expand=False, padx=16, pady=(10, 14))

        toolbar = ttk.Frame(bottom)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="打开图片", command=self.open_image).pack(side="left")
        ttk.Button(toolbar, text="打开文件夹", command=self.open_folder).pack(side="left", padx=6)
        self.batch_button = ttk.Button(toolbar, text="批量预测", command=self.run_batch, state="disabled")
        self.batch_button.pack(side="left")
        self.stop_button = ttk.Button(toolbar, text="停止", command=self.stop_batch, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        self.export_button = ttk.Button(toolbar, text="导出 CSV", command=self.export_results, state="disabled")
        self.export_button.pack(side="left")

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(toolbar, textvariable=self.status_var, foreground=MUTED).pack(side="right")

        self.progress = ttk.Progressbar(bottom, maximum=100, value=0)
        self.progress.pack(fill="x", pady=6)

        tree_frame = ttk.Frame(bottom)
        tree_frame.pack(fill="both", expand=True)
        columns = ("label", "conf", "status")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=6)
        self.tree.heading("label", text="预测类别")
        self.tree.heading("conf", text="置信度")
        self.tree.heading("status", text="状态")
        self.tree.column("#0", width=0, stretch=False)
        self.tree.column("label", width=120, anchor="center")
        self.tree.column("conf", width=120, anchor="center")
        self.tree.column("status", width=420, anchor="w")
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", self._on_row_activate)

    # ------------------------------------------------------------------ 工具
    def _available_models(self) -> list[str]:
        if not MODELS_DIR.is_dir():
            return []
        names = sorted(p.stem for p in MODELS_DIR.glob("*.pth") if not p.stem.startswith("last_"))
        return names

    def _default_ckpt(self) -> Path | None:
        for name in ("best_resnet18", "best_resnet34", "best_simplecnn"):
            path = MODELS_DIR / f"{name}.pth"
            if path.is_file():
                return path
        candidates = self._available_models()
        return MODELS_DIR / f"{candidates[0]}.pth" if candidates else None

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        ready = "normal" if self.predictor is not None else "disabled"
        self.reload_button.configure(state=state)
        self.predict_button.configure(state="disabled" if busy else ready)
        self.batch_button.configure(state="disabled" if busy or not self.batch_paths else ready)
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.export_button.configure(state="normal" if self.batch_results else "disabled")

    def _submit(self, fn, kind: str = "single", on_done=None) -> None:
        if self._busy:
            self._set_status("正在处理上一项任务，请稍候")
            return
        self._set_busy(True)

        def worker() -> None:
            try:
                self.queue.put(("result", (kind, fn(), on_done)))
            except Exception as exc:  # noqa: BLE001 - 统一回传主线程提示
                self.queue.put(("error", (exc, traceback.format_exc())))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ 模型
    def load_model(self, ckpt: str | Path | None = None) -> None:
        if ckpt is None:
            name = self.model_choice.get()
            ckpt = MODELS_DIR / f"{name}.pth" if name else self._default_ckpt()
        if ckpt is None:
            messagebox.showwarning("缺少模型", "models/ 下没有可用模型，请先运行 run_train.bat 训练")
            return
        ckpt = Path(ckpt)

        self._set_busy(True)
        self._set_status(f"正在加载模型 {ckpt.name} …")

        def worker() -> None:
            try:
                self.queue.put(("model", CatDogPredictor(ckpt)))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(("error", (exc, traceback.format_exc())))

        threading.Thread(target=worker, daemon=True).start()

    def load_model_blocking(self, ckpt: str | Path) -> CatDogPredictor:
        predictor = CatDogPredictor(ckpt)
        self._apply_model(predictor)
        return predictor

    def _apply_model(self, predictor: CatDogPredictor) -> None:
        self.predictor = predictor
        device = "GPU" if predictor.device.type == "cuda" else "CPU"
        self.header_info.configure(text=f"{predictor.summary} · {device} 推理", foreground=MUTED)
        self._set_status(f"模型已加载：{Path(predictor.ckpt_path).name}")
        self._set_busy(False)
        if self.current_path:
            self.predict_current()

    # ------------------------------------------------------------------ 单图
    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self._show_image(path)
        if self.predictor is None:
            self._set_status("模型未加载，无法预测")
            return
        self.predict_current()

    def _show_image(self, path: str | Path) -> None:
        try:
            with Image.open(path) as im:
                image = ImageOps.contain(im.convert("RGB"), (660, 540), Image.LANCZOS)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("打开失败", f"无法读取图片：\n{exc}")
            return
        self._photo = ImageTk.PhotoImage(image)  # 必须持有引用，否则图片不显示
        self.preview.configure(image=self._photo, text="", width=0, height=0)
        self.current_path = str(path)
        self._set_status(f"已选择：{Path(path).name}")

    def show_image(self, path: str | Path) -> None:
        self._show_image(path)

    def predict_current(self) -> None:
        if self.predictor is None:
            messagebox.showinfo("提示", "请先加载模型（点击「重新加载」）")
            return
        if not self.current_path:
            messagebox.showinfo("提示", "请先打开一张图片")
            return
        path = self.current_path
        tta = self.tta_var.get()
        self._set_status(f"正在预测 {Path(path).name} …")
        self._submit(lambda: self.predictor.predict(path, tta=tta))

    def predict_blocking(self, path: str | Path) -> dict:
        result = self.predictor.predict(path, tta=False)
        self._update_result(result)
        return result

    def _update_result(self, result: dict) -> None:
        if not result.get("ok"):
            self.result_var.set("无法识别")
            self.result_label.configure(foreground=MUTED)
            self.conf_var.set("置信度 —")
            self.conf_bar.configure(value=0)
            self.detail_var.set(result.get("error", "未知错误"))
            self._set_status("预测失败")
            return

        label = result["label"]
        prob = result["prob"] * 100
        self.result_var.set(label)
        self.result_label.configure(foreground=CAT_COLOR if label == "cat" else DOG_COLOR)
        self.conf_var.set(f"置信度 {prob:.1f}%")
        self.conf_bar.configure(value=prob)

        probs = result.get("probs", {})
        others = " / ".join(f"{name} {value*100:.1f}%" for name, value in probs.items())
        width, height = result.get("size", (0, 0))
        self.detail_var.set(
            f"文件：{Path(result.get('path', '')).name}\n"
            f"类别概率：{others}\n"
            f"图像尺寸：{width}×{height}  耗时：{result.get('elapsed_ms', 0)} ms"
            + ("  （TTA）" if result.get("tta") else "")
        )
        self._set_status(f"预测完成：{label}（{prob:.1f}%）")

    # ------------------------------------------------------------------ 批量
    def open_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择图片文件夹")
        if not folder:
            return
        self.batch_paths = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        self.batch_results = []
        self.tree.delete(*self.tree.get_children())
        for index, path in enumerate(self.batch_paths):
            self.tree.insert("", "end", iid=str(index), values=("—", "—", path.name))
        self.progress.configure(value=0)
        self._set_status(f"已载入 {len(self.batch_paths)} 张图片，点击「批量预测」开始")
        self._set_busy(False)

    def run_batch(self) -> None:
        if self.predictor is None:
            messagebox.showinfo("提示", "请先加载模型")
            return
        if not self.batch_paths:
            messagebox.showinfo("提示", "请先打开一个包含图片的文件夹")
            return

        self.batch_results = []
        self.stop_event.clear()
        self.progress.configure(value=0, maximum=len(self.batch_paths))
        self._set_busy(True)
        tta = self.tta_var.get()
        paths = list(self.batch_paths)

        def worker() -> None:
            for index, path in enumerate(paths):
                if self.stop_event.is_set():
                    self.queue.put(("stopped", None))
                    return
                try:
                    result = self.predictor.predict(path, tta=tta)
                except Exception as exc:  # noqa: BLE001
                    result = {"ok": False, "path": str(path), "error": f"{type(exc).__name__}: {exc}"}
                self.queue.put(("row", (index, result)))
            self.queue.put(("batch_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def stop_batch(self) -> None:
        self.stop_event.set()
        self._set_status("正在停止…")

    def export_results(self) -> None:
        if not self.batch_results:
            messagebox.showinfo("提示", "还没有可导出的预测结果")
            return
        path = filedialog.asksaveasfilename(
            title="导出预测结果", defaultextension=".csv", filetypes=[("CSV 文件", "*.csv")], initialfile="predictions.csv"
        )
        if not path:
            return
        export_csv(self.batch_results, path)
        self._set_status(f"已导出 {len(self.batch_results)} 条结果到 {Path(path).name}")
        messagebox.showinfo("导出完成", f"已保存到：\n{path}")

    def _on_row_activate(self, _event=None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        index = int(selection[0])
        if index >= len(self.batch_paths):
            return
        self._show_image(self.batch_paths[index])
        if index < len(self.batch_results) and self.batch_results[index].get("ok"):
            self._update_result(self.batch_results[index])
        elif self.predictor is not None:
            self.predict_current()

    # ------------------------------------------------------------------ 队列
    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "model":
                    self._apply_model(payload)
                elif kind == "result":
                    _kind, result, on_done = payload
                    self._set_busy(False)
                    if on_done is not None:
                        on_done(result)
                    else:
                        self._update_result(result)
                elif kind == "row":
                    index, result = payload
                    while len(self.batch_results) <= index:
                        self.batch_results.append({})
                    self.batch_results[index] = result
                    values = (
                        (result.get("label", "—"), f"{result.get('prob', 0)*100:.1f}%", Path(result.get("path", "")).name)
                        if result.get("ok")
                        else ("失败", "—", f"{Path(result.get('path', '')).name}（{result.get('error', '')}）")
                    )
                    if self.tree.exists(str(index)):
                        self.tree.item(str(index), values=values)
                        self.tree.see(str(index))
                    self.progress.configure(value=index + 1)
                    self._set_status(f"批量预测中 {index + 1}/{len(self.batch_paths)}")
                elif kind == "batch_done":
                    self._set_busy(False)
                    ok = sum(1 for r in self.batch_results if r.get("ok"))
                    self._set_status(f"批量预测完成：成功 {ok}/{len(self.batch_paths)}，可导出 CSV")
                elif kind == "stopped":
                    self._set_busy(False)
                    self._set_status("已停止批量预测")
                elif kind == "error":
                    exc, detail = payload
                    self._set_busy(False)
                    self._set_status(f"出错：{exc}")
                    messagebox.showerror("出错了", f"{type(exc).__name__}: {exc}\n\n{detail.splitlines()[-1]}")
        except queue.Empty:
            pass
        finally:
            self.after(80, self._poll)

    # ------------------------------------------------------------------ 关于
    def show_about(self) -> None:
        if self.predictor is None:
            messagebox.showinfo("关于", "猫狗图像分类器\n\n模型尚未加载。")
            return
        metrics = self.predictor.bundle.get("metrics", {})
        lines = [
            "猫狗图像分类器（PyTorch + Tkinter）",
            f"模型：{self.predictor.bundle.get('model_name')} · 输入 {self.predictor.img_size}px",
            f"设备：{self.predictor.device}",
            f"验证集：{metrics.get('val_acc', '—')}%",
            f"测试集：{metrics.get('test_acc', '—')}%",
            f"训练时间：{self.predictor.bundle.get('created_at', '—')}",
        ]
        messagebox.showinfo("关于", "\n".join(lines))

    def destroy(self) -> None:
        self.stop_event.set()
        super().destroy()


def _selftest(ckpt: Path, image: Path) -> int:
    app = CatDogApp(ckpt=None, autoload=False)
    app.withdraw()
    app.load_model_blocking(ckpt)
    app.show_image(image)
    result = app.predict_blocking(image)
    app.update()

    label = app.result_var.get()
    confidence = app.conf_var.get()
    print(f"[selftest] 预测结果: {label} / {confidence}")
    print(f"[selftest] 详情: {app.detail_var.get().replace(chr(10), ' | ')}")
    assert result.get("ok"), f"预测失败: {result.get('error')}"
    assert label in ("cat", "dog"), f"结果标签异常: {label}"
    assert "置信度" in confidence, f"置信度未刷新: {confidence}"
    print("[selftest] GUI 构建、模型加载、结果刷新 全部通过")
    app.destroy()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="猫狗分类图形界面")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--image", default="")
    args = parser.parse_args()

    enable_dpi_awareness()

    if args.selftest:
        ckpt = Path(args.ckpt) if args.ckpt else Path("models/best_resnet18.pth")
        if not args.image:
            raise SystemExit("--selftest 需要 --image 指定一张测试图片")
        return _selftest(ckpt, Path(args.image))

    app = CatDogApp(ckpt=args.ckpt or None)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
