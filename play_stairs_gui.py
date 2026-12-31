#!/usr/bin/env python3
"""Tkinter launcher for the WheelDog stairs policy viewer."""

from __future__ import annotations

import argparse
import os
import queue
import shlex
import signal
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ISAACLAB_DIR = Path.home() / "My_program" / "RL_Learning" / "IsaacLab"
EXPERIMENT_DIR = PROJECT_DIR / "logs" / "rsl_rl" / "wheel_dog_stairs_mjwarp"


def latest_checkpoint() -> str:
    """Return the newest local stairs checkpoint, if one is available."""
    checkpoints = EXPERIMENT_DIR.glob("*/model_*.pt")
    latest = max(checkpoints, key=lambda path: path.stat().st_mtime, default=None)
    return str(latest) if latest is not None else ""


class PlayStairsWindow:
    def __init__(self, root: tk.Tk, isaaclab_dir: str, extra_args: list[str]) -> None:
        self.root = root
        self.process: subprocess.Popen[str] | None = None
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.closing = False

        root.title("轮足犬 · 台阶策略回放")
        root.geometry("900x650")
        root.minsize(720, 520)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.isaaclab_dir = tk.StringVar(value=isaaclab_dir)
        self.checkpoint = tk.StringVar(value=latest_checkpoint())
        self.num_envs = tk.StringVar(value="1")
        self.extra_args = tk.StringVar(value=shlex.join(extra_args))
        self.status = tk.StringVar(value="就绪")

        self._build_ui()
        self.root.after(100, self._drain_output)

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.configure("Title.TLabel", font=("", 18, "bold"))
        style.configure("Hint.TLabel", foreground="#666666")

        container = ttk.Frame(self.root, padding=20)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(5, weight=1)

        ttk.Label(container, text="轮足犬台阶策略回放", style="Title.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
        ttk.Label(
            container,
            text="选择训练模型并启动 Isaac Lab 仿真。留空模型路径时使用训练配置中的默认检查点。",
            style="Hint.TLabel",
            wraplength=800,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(5, 18))

        ttk.Label(container, text="Isaac Lab 目录").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Entry(container, textvariable=self.isaaclab_dir).grid(
            row=2, column=1, sticky="ew", padx=(12, 8), pady=5
        )
        ttk.Button(container, text="浏览…", command=self._browse_isaaclab).grid(row=2, column=2, pady=5)

        ttk.Label(container, text="模型检查点").grid(row=3, column=0, sticky="w", pady=5)
        ttk.Entry(container, textvariable=self.checkpoint).grid(
            row=3, column=1, sticky="ew", padx=(12, 8), pady=5
        )
        ttk.Button(container, text="选择模型…", command=self._browse_checkpoint).grid(
            row=3, column=2, pady=5
        )

        options = ttk.Frame(container)
        options.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(5, 12))
        ttk.Label(options, text="并行环境数").pack(side=tk.LEFT)
        ttk.Entry(options, textvariable=self.num_envs, width=8).pack(side=tk.LEFT, padx=(10, 24))
        ttk.Label(options, text="额外参数").pack(side=tk.LEFT)
        ttk.Entry(options, textvariable=self.extra_args).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        log_frame = ttk.LabelFrame(container, text="运行日志", padding=8)
        log_frame.grid(row=5, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log = tk.Text(log_frame, wrap=tk.WORD, state=tk.DISABLED, font=("monospace", 9))
        self.log.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scrollbar.set)

        footer = ttk.Frame(container)
        footer.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        ttk.Label(footer, textvariable=self.status).pack(side=tk.LEFT)
        self.stop_button = ttk.Button(footer, text="停止", command=self.stop, state=tk.DISABLED)
        self.stop_button.pack(side=tk.RIGHT)
        self.start_button = ttk.Button(footer, text="启动仿真", command=self.start)
        self.start_button.pack(side=tk.RIGHT, padx=(0, 8))

    def _browse_isaaclab(self) -> None:
        selected = filedialog.askdirectory(
            title="选择 Isaac Lab 目录",
            initialdir=self.isaaclab_dir.get() or str(DEFAULT_ISAACLAB_DIR),
        )
        if selected:
            self.isaaclab_dir.set(selected)

    def _browse_checkpoint(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择 RSL-RL 检查点",
            initialdir=str(EXPERIMENT_DIR) if EXPERIMENT_DIR.is_dir() else str(PROJECT_DIR),
            filetypes=(("PyTorch 检查点", "*.pt"), ("所有文件", "*")),
        )
        if selected:
            self.checkpoint.set(selected)

    def _append_log(self, text: str) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return

        isaaclab_dir = Path(self.isaaclab_dir.get()).expanduser()
        python = isaaclab_dir / ".venv" / "bin" / "python"
        play_script = isaaclab_dir / "scripts" / "reinforcement_learning" / "play.py"
        if not python.is_file() or not os.access(python, os.X_OK):
            messagebox.showerror("无法启动", f"找不到可执行的 Isaac Lab Python：\n{python}")
            return
        if not play_script.is_file():
            messagebox.showerror("无法启动", f"找不到回放脚本：\n{play_script}")
            return

        try:
            num_envs = int(self.num_envs.get())
            if num_envs < 1:
                raise ValueError
            extra_args = shlex.split(self.extra_args.get())
        except ValueError:
            messagebox.showerror("参数错误", "并行环境数必须是大于 0 的整数，额外参数也必须使用正确的引号。")
            return

        checkpoint = self.checkpoint.get().strip()
        if checkpoint and not Path(checkpoint).expanduser().is_file():
            messagebox.showerror("模型不存在", f"找不到检查点文件：\n{checkpoint}")
            return

        command = [
            str(python),
            str(play_script),
            "--rl_library",
            "rsl_rl",
            "--task",
            "IsaacContrib-Velocity-Stairs-SimDog-v0",
            "--external_callback",
            "sim_wheel_dog_task.register_stairs",
            "--viz",
            "newton_gl",
            "--num_envs",
            str(num_envs),
        ]
        if checkpoint:
            command.extend(("--checkpoint", str(Path(checkpoint).expanduser())))
        command.extend(extra_args)

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{PROJECT_DIR}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self.process = subprocess.Popen(
                command,
                cwd=PROJECT_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as error:
            messagebox.showerror("启动失败", str(error))
            return

        self._append_log(f"$ {shlex.join(command)}\n\n")
        self.status.set("仿真运行中")
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        threading.Thread(target=self._read_process_output, args=(self.process,), daemon=True).start()

    def _read_process_output(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            self.output_queue.put(line)
        return_code = process.wait()
        self.output_queue.put(f"\n[回放进程已退出，退出码：{return_code}]\n")

    def _drain_output(self) -> None:
        while True:
            try:
                self._append_log(self.output_queue.get_nowait())
            except queue.Empty:
                break

        if self.process is not None and self.process.poll() is not None:
            self.process = None
            self.start_button.configure(state=tk.NORMAL)
            self.stop_button.configure(state=tk.DISABLED)
            self.status.set("已结束")

        if self.closing:
            if self.process is None:
                self.root.destroy()
                return
            if self.process.poll() is not None:
                self.process = None
                self.root.destroy()
                return
        self.root.after(100, self._drain_output)

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        self.status.set("正在停止仿真…")
        self.stop_button.configure(state=tk.DISABLED)

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.closing = True
            self.stop()
            return
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="轮足犬台阶策略回放图形启动器")
    parser.add_argument("--isaaclab-dir", default=str(DEFAULT_ISAACLAB_DIR))
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--checkpoint")
    args, extra_args = parser.parse_known_args()

    root = tk.Tk()
    window = PlayStairsWindow(root, args.isaaclab_dir, extra_args)
    window.num_envs.set(str(args.num_envs))
    if args.checkpoint:
        window.checkpoint.set(args.checkpoint)
    root.mainloop()


if __name__ == "__main__":
    main()
