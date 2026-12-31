# -*- coding: utf-8 -*-
import os
from typing import List, Set

# ==================== 配置项 ====================
# 需要遍历的目标目录，默认为当前脚本所在的目录
TARGET_DIR: str = "."

# 输出的汇总文件名
OUTPUT_FILE: str = "project_summary.txt"

# 排除的文件夹名称（避免读入虚拟环境、第三方库和缓存）
EXCLUDE_DIRS: Set[str] = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    ".idea",
    ".vscode",
    "node_modules",
    "dist",
    "build",
    "cache",  # 排除本地运行产生的缓存
    ".pytest_cache",
}

# 排除的文件名称（包含脚本自身和输出文件）
EXCLUDE_FILES: Set[str] = {
    OUTPUT_FILE,
    "summarize_project.py",  # 排除自身
    ".DS_Store",
    "thumbs.db",
}

# 允许收集并读取的文件后缀（可根据项目需要调整）
ALLOWED_EXTENSIONS: Set[str] = {
    ".py",
    ".js",
    ".json",
    ".sh",
    ".yaml",
    ".yml",
    ".ini",
    ".sql",
    ".md",
    ".html",
    ".css",
}
# ===============================================


def generate_tree(dir_path: str, prefix: str = "", is_root: bool = True) -> str:
    """
    递归生成目录树结构（过滤排除的目录和文件）
    """
    if is_root:
        root_name = os.path.basename(os.path.abspath(dir_path)) or "Root"
        tree_str = f"{root_name}/\n"
    else:
        tree_str = ""

    try:
        entries = sorted(os.scandir(dir_path), key=lambda e: (not e.is_dir(), e.name))
    except Exception as e:
        return f"{prefix}[读取失败: {e}]\n"

    # 过滤掉排除的目录和文件
    filtered_entries = []
    for entry in entries:
        if entry.is_dir():
            if entry.name not in EXCLUDE_DIRS:
                filtered_entries.append(entry)
        elif entry.is_file():
            if entry.name not in EXCLUDE_FILES:
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in ALLOWED_EXTENSIONS:
                    filtered_entries.append(entry)

    count = len(filtered_entries)
    for i, entry in enumerate(filtered_entries):
        is_last = i == count - 1
        connector = "└── " if is_last else "├── "
        
        if entry.is_dir():
            tree_str += f"{prefix}{connector}{entry.name}/\n"
            new_prefix = prefix + ("    " if is_last else "│   ")
            tree_str += generate_tree(entry.path, new_prefix, is_root=False)
        else:
            tree_str += f"{prefix}{connector}{entry.name}\n"

    return tree_str


def collect_file_contents(dir_path: str) -> List[tuple]:
    """
    收集符合条件的文件路径及内容
    """
    file_list = []
    for root, dirs, files in os.walk(dir_path):
        # 排除不需要的目录
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        for file in sorted(files):
            if file in EXCLUDE_FILES:
                continue

            ext = os.path.splitext(file)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                continue

            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, dir_path)

            try:
                # 使用 utf-8 编码读取，不可读的字符替换为替代字符，防止因编码报错中断
                with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                file_list.append((rel_path, content))
            except Exception as e:
                print(f"[警告] 无法读取文件 {rel_path}: {e}")

    return file_list


def main():
    abs_target_dir = os.path.abspath(TARGET_DIR)
    print(f"开始扫描目录: {abs_target_dir}")

    # 1. 生成树状结构
    print("正在生成项目结构树...")
    tree_content = generate_tree(abs_target_dir)

    # 2. 收集文件内容
    print("正在读取代码文件...")
    files_data = collect_file_contents(abs_target_dir)

    # 3. 写入汇总文件
    print(f"正在写入汇总文件: {OUTPUT_FILE} ...")
    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
            # 写入头部目录结构
            out.write("================================================================================\n")
            out.write("                           项目目录结构 (PROJECT DIRECTORY TREE)                 \n")
            out.write("================================================================================\n\n")
            out.write(tree_content)
            out.write("\n\n")

            # 写入具体代码内容
            out.write("================================================================================\n")
            out.write("                           项目代码内容 (PROJECT FILE CONTENTS)                 \n")
            out.write("================================================================================\n\n")

            for rel_path, content in files_data:
                out.write("================================================================================\n")
                out.write(f"FILE: {rel_path}\n")
                out.write("================================================================================\n")
                out.write(content)
                out.write("\n\n")

        print(f"完成！汇总内容已保存至: {os.path.abspath(OUTPUT_FILE)}")
    except Exception as e:
        print(f"[错误] 写入文件失败: {e}")


if __name__ == "__main__":
    main()