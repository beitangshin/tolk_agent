from __future__ import annotations

import json
import threading
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .agent import ImageTranslationAgent
from .app_settings import load_app_settings, save_app_settings
from .config import Settings
from .config import load_settings
from .exporter import Exporter
from .main import build_ocr_engine
from .translator import DeepSeekTranslator


class TolkAgentApp:
    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._settings = load_settings()
        self._stored_settings = load_app_settings()
        self._selected_files: list[str] = []
        self._is_processing = False

        self._project_name = tk.StringVar(value=self._stored_settings.get("project_name", "translation_project"))
        self._api_key = tk.StringVar(value=self._stored_settings.get("deepseek_api_key", self._settings.deepseek_api_key or ""))
        self._output_dir = tk.StringVar(value=self._stored_settings.get("output_dir", str(self._settings.output_dir)))
        self._ocr_languages = tk.StringVar(
            value=self._stored_settings.get("ocr_languages", self._settings.ocr_languages)
        )
        self._status_text = tk.StringVar(value="PaddleOCR 已就绪，请选择图片，然后开始翻译。")
        self._output_text = tk.StringVar(value=f"输出目录：{self._output_dir.get()}")

        self._build_ui()
        self._bring_to_front()
        self._root.report_callback_exception = self._report_callback_exception

    def _build_ui(self) -> None:
        self._root.title("Tolk Agent")
        self._configure_window_size()
        self._root.configure(bg="#f3efe6")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f3efe6")
        style.configure("TLabel", background="#f3efe6", foreground="#1d2935", font=("Microsoft YaHei UI", 11))
        style.configure("Header.TLabel", font=("Microsoft YaHei UI", 24, "bold"), foreground="#13212c")
        style.configure("Sub.TLabel", font=("Microsoft YaHei UI", 11), foreground="#4f5d6b")
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 11, "bold"), padding=(14, 10))
        style.configure("Secondary.TButton", font=("Microsoft YaHei UI", 10), padding=(12, 8))
        style.configure("TEntry", padding=8)

        shell = self._build_scrollable_shell()

        hero = tk.Frame(shell, bg="#17324a", padx=28, pady=24)
        hero.pack(fill="x")
        tk.Label(
            hero,
            text="Tolk Agent",
            font=("Microsoft YaHei UI", 26, "bold"),
            fg="#f8f5ef",
            bg="#17324a",
        ).pack(anchor="w")
        tk.Label(
            hero,
            text="导入图片，用 PaddleOCR 识别文字，翻译成中文和英文，并生成独立排版文件。",
            font=("Microsoft YaHei UI", 11),
            fg="#d6e1ea",
            bg="#17324a",
        ).pack(anchor="w", pady=(8, 0))

        content = tk.Frame(shell, bg="#f3efe6")
        content.pack(fill="both", expand=True, pady=(18, 0))
        content.grid_columnconfigure(0, weight=3)
        content.grid_columnconfigure(1, weight=2)
        content.grid_rowconfigure(0, weight=1)

        left = tk.Frame(content, bg="#fcfaf6", highlightthickness=1, highlightbackground="#d5c8b7")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = tk.Frame(content, bg="#f7f1e7", highlightthickness=1, highlightbackground="#d5c8b7")
        right.grid(row=0, column=1, sticky="nsew")

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _configure_window_size(self) -> None:
        screen_width = self._root.winfo_screenwidth()
        screen_height = self._root.winfo_screenheight()
        width = min(1080, max(760, screen_width - 80))
        height = min(700, max(540, screen_height - 140))
        x = max(0, (screen_width - width) // 2)
        y = max(0, min(40, (screen_height - height) // 3))
        self._root.geometry(f"{width}x{height}+{x}+{y}")
        self._root.minsize(min(760, width), min(520, height))
        self._maximize_window()
        self._root.after(250, self._maximize_window)

    def _maximize_window(self) -> None:
        try:
            self._root.state("zoomed")
        except tk.TclError:
            try:
                self._root.attributes("-zoomed", True)
            except tk.TclError:
                pass

    def _build_scrollable_shell(self) -> tk.Frame:
        container = tk.Frame(self._root, bg="#f3efe6")
        container.pack(fill="both", expand=True)

        canvas = tk.Canvas(container, bg="#f3efe6", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        shell = tk.Frame(canvas, bg="#f3efe6", padx=24, pady=24)
        window_id = canvas.create_window((0, 0), window=shell, anchor="nw")

        def resize_shell(event: tk.Event[tk.Canvas]) -> None:
            canvas.itemconfigure(window_id, width=event.width)
            canvas.itemconfigure(window_id, height=max(event.height, shell.winfo_reqheight()))
            canvas.configure(scrollregion=canvas.bbox("all"))

        def update_scroll_region(_event: tk.Event[tk.Frame]) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def scroll_with_wheel(event: tk.Event[tk.Canvas]) -> None:
            if event.delta:
                canvas.yview_scroll(-1 * int(event.delta / 120), "units")

        canvas.bind("<Configure>", resize_shell)
        shell.bind("<Configure>", update_scroll_region)
        canvas.bind_all("<MouseWheel>", scroll_with_wheel)
        return shell

    def _report_callback_exception(
        self,
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: object,
    ) -> None:
        from tolk_agent.ui_entry import _log_exception_parts

        log_path = _log_exception_parts(exc_type, exc_value, exc_traceback)
        self._status_text.set("Application error. See log file.")
        messagebox.showerror("Tolk Agent Error", f"Unexpected error.\n\nSee log:\n{log_path}")

    def _bring_to_front(self) -> None:
        self._root.deiconify()
        self._root.lift()
        self._root.focus_force()
        self._root.attributes("-topmost", True)
        self._root.after(500, lambda: self._root.attributes("-topmost", False))

    def _build_left_panel(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg="#fcfaf6", padx=22, pady=22)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="翻译项目", style="Header.TLabel").pack(anchor="w")
        ttk.Label(frame, text="所有翻译结果会持续写入同一个项目，并输出中英文独立 PDF。", style="Sub.TLabel").pack(anchor="w", pady=(4, 18))

        ttk.Label(frame, text="项目名").pack(anchor="w")
        self._project_entry = ttk.Entry(frame, textvariable=self._project_name)
        self._project_entry.pack(fill="x", pady=(6, 16))

        ttk.Label(frame, text="DeepSeek API Key").pack(anchor="w")
        self._api_key_entry = ttk.Entry(frame, textvariable=self._api_key, show="*")
        self._api_key_entry.pack(fill="x", pady=(6, 16))

        ttk.Label(frame, text="输出目录").pack(anchor="w")
        output_row = tk.Frame(frame, bg="#fcfaf6")
        output_row.pack(fill="x", pady=(6, 16))
        ttk.Entry(output_row, textvariable=self._output_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(output_row, text="选择目录", style="Secondary.TButton", command=self._choose_output_dir).pack(
            side="left", padx=(10, 0)
        )

        ttk.Label(frame, text="OCR Language").pack(anchor="w")
        ttk.Entry(frame, textvariable=self._ocr_languages).pack(fill="x", pady=(6, 16))
        button_row = tk.Frame(frame, bg="#fcfaf6")
        button_row.pack(fill="x")
        ttk.Button(button_row, text="选择图片", style="Accent.TButton", command=self._choose_files).pack(side="left")
        ttk.Button(button_row, text="清空列表", style="Secondary.TButton", command=self._clear_files).pack(side="left", padx=(10, 0))
        ttk.Button(button_row, text="保存配置", style="Secondary.TButton", command=self._save_preferences).pack(
            side="left", padx=(10, 0)
        )
        ttk.Button(button_row, text="开始翻译并续写", style="Accent.TButton", command=self._start_processing).pack(
            side="right"
        )

        list_shell = tk.Frame(frame, bg="#fffdf9", highlightthickness=1, highlightbackground="#e4d7c8")
        list_shell.pack(fill="both", expand=True, pady=(18, 0))

        self._files_list = tk.Listbox(
            list_shell,
            bg="#fffdf9",
            fg="#22313c",
            selectbackground="#d8e7f1",
            font=("Consolas", 10),
            borderwidth=0,
            activestyle="none",
        )
        self._files_list.pack(fill="both", expand=True, padx=12, pady=12)

    def _build_right_panel(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg="#f7f1e7", padx=22, pady=22)
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text="状态", font=("Microsoft YaHei UI", 18, "bold"), fg="#1b2b38", bg="#f7f1e7").pack(anchor="w")
        ttk.Label(frame, textvariable=self._status_text, style="Sub.TLabel").pack(anchor="w", pady=(6, 18))

        info = tk.Frame(frame, bg="#eadfce", padx=16, pady=14)
        info.pack(fill="x")
        tk.Label(info, textvariable=self._output_text, font=("Microsoft YaHei UI", 10), fg="#263847", bg="#eadfce").pack(
            anchor="w"
        )
        tk.Label(
            info,
            text="每次翻译都会更新 Markdown、JSON、中文 PDF 和英文 PDF。",
            font=("Microsoft YaHei UI", 10),
            fg="#51616f",
            bg="#eadfce",
        ).pack(anchor="w", pady=(8, 0))

        tk.Label(frame, text="结果预览", font=("Microsoft YaHei UI", 18, "bold"), fg="#1b2b38", bg="#f7f1e7").pack(
            anchor="w", pady=(22, 10)
        )

        preview_shell = tk.Frame(frame, bg="#fffaf2", highlightthickness=1, highlightbackground="#d8cbb9")
        preview_shell.pack(fill="both", expand=True)

        self._preview = tk.Text(
            preview_shell,
            wrap="word",
            font=("Consolas", 10),
            bg="#fffaf2",
            fg="#22313c",
            borderwidth=0,
            padx=14,
            pady=14,
        )
        self._preview.pack(fill="both", expand=True)
        self._preview.insert(
            "1.0",
            "翻译完成后，这里会显示本次处理摘要以及输出文件位置。\n\n"
            "建议：\n"
            "- 项目名保持固定，例如 swedish_notes\n"
            "- API Key 可以直接在这个界面保存\n"
            "- 后续继续导入图片时仍使用同一个项目名\n"
            "- 系统会持续更新 output/<项目名>/<项目名>.md/.json，以及 _zh.pdf 和 _en.pdf\n",
        )
        self._preview.configure(state="disabled")

    def _choose_files(self) -> None:
        file_paths = filedialog.askopenfilenames(
            title="选择要翻译的图片",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                ("All Files", "*.*"),
            ],
        )
        if not file_paths:
            return
        self._selected_files = list(file_paths)
        self._refresh_file_list()
        self._status_text.set(f"已选择 {len(self._selected_files)} 张图片，准备翻译。")

    def _choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(title="选择输出目录")
        if not selected:
            return
        self._output_dir.set(selected)
        self._output_text.set(f"输出目录：{selected}")

    def _clear_files(self) -> None:
        self._selected_files = []
        self._refresh_file_list()
        self._status_text.set("图片列表已清空。")

    def _refresh_file_list(self) -> None:
        self._files_list.delete(0, tk.END)
        for item in self._selected_files:
            self._files_list.insert(tk.END, item)

    def _collect_settings(self) -> Settings:
        output_dir = Path(self._output_dir.get().strip() or str(self._settings.output_dir)).expanduser().resolve()
        api_key = self._api_key.get().strip() or None
        return replace(
            self._settings,
            deepseek_api_key=api_key,
            output_dir=output_dir,
            ocr_languages=self._ocr_languages.get().strip() or self._settings.ocr_languages,
            ocr_backend="paddle",
        )

    def _build_agent(self, settings: Settings) -> ImageTranslationAgent:
        return ImageTranslationAgent(
            settings=settings,
            ocr_engine=build_ocr_engine(settings),
            translator=DeepSeekTranslator(
                api_key=settings.deepseek_api_key or "",
                model=settings.deepseek_model,
                base_url=settings.deepseek_base_url,
                timeout_sec=settings.deepseek_timeout_sec,
                max_retries=settings.deepseek_max_retries,
            ),
            exporter=Exporter(),
        )

    def _save_preferences(self) -> None:
        settings_path = save_app_settings(
            {
                "project_name": self._project_name.get().strip(),
                "deepseek_api_key": self._api_key.get().strip(),
                "output_dir": self._output_dir.get().strip(),
                "ocr_languages": self._ocr_languages.get().strip(),
            }
        )
        self._status_text.set(f"配置已保存到 {settings_path}")

    def _start_processing(self) -> None:
        if self._is_processing:
            return
        if not self._selected_files:
            messagebox.showwarning("未选择图片", "请先选择至少一张图片。")
            return

        project_name = self._project_name.get().strip()
        if not project_name:
            messagebox.showwarning("项目名为空", "请填写项目名，后续会按这个名字持续追加文件。")
            return
        current_settings = self._collect_settings()
        if not current_settings.deepseek_api_key:
            messagebox.showerror("缺少配置", "请填写 DeepSeek API Key，或先点击保存配置。")
            return
        self._save_preferences()

        self._is_processing = True
        self._status_text.set("正在翻译中，请稍候...")
        worker = threading.Thread(
            target=self._process_files,
            args=(project_name, list(self._selected_files), current_settings),
            daemon=True,
        )
        worker.start()

    def _process_files(self, project_name: str, files: list[str], settings: Settings) -> None:
        try:
            agent = self._build_agent(settings)
            result = agent.process(files, bundle_name=project_name, append=True)
        except Exception as exc:
            message = self._format_worker_failure(exc)
            self._root.after(0, lambda message=message: self._handle_failure(message))
            return
        self._root.after(0, lambda: self._handle_success(result, settings))

    def _format_worker_failure(self, exc: Exception) -> str:
        message = str(exc) or exc.__class__.__name__
        try:
            from tolk_agent.ui_entry import _log_exception_parts

            log_path = _log_exception_parts(type(exc), exc, exc.__traceback__)
        except Exception:
            return message
        return f"{message}\n\nLog: {log_path}"

    def _handle_failure(self, message: str) -> None:
        self._is_processing = False
        self._status_text.set("翻译失败，请检查配置或图片内容。")
        messagebox.showerror("翻译失败", message)

    def _handle_success(self, result: dict[str, object], settings: Settings) -> None:
        self._is_processing = False
        output_files = result["output_files"]  # type: ignore[assignment]
        project_dir = output_files.get("project_dir", str(settings.output_dir))  # type: ignore[union-attr]
        total_documents = output_files.get("total_documents", "0")  # type: ignore[union-attr]
        self._status_text.set(
            f"本次完成 {result['processed_files']} 张，失败 {result['failed_files']} 张，项目累计 {total_documents} 条记录。"
        )
        self._output_text.set(
            f"输出目录：{project_dir}  |  项目文件：{result['bundle_name']}.md / .json / _zh.pdf / _en.pdf"
        )
        preview = json.dumps(result, ensure_ascii=False, indent=2)
        self._preview.configure(state="normal")
        self._preview.delete("1.0", tk.END)
        self._preview.insert("1.0", preview)
        self._preview.configure(state="disabled")
        messagebox.showinfo(
            "翻译完成",
            (
                f"本次完成 {result['processed_files']} 张，失败 {result['failed_files']} 张。\n"
                f"项目累计 {total_documents} 条记录。\n\n"
                f"输出文件夹：\n{project_dir}"
            ),
        )


def main() -> int:
    root = tk.Tk()
    TolkAgentApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
