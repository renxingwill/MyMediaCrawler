import os

# 定义输出的文件名
OUTPUT_FILE = "merged_code_only.txt"

# 默认忽略的系统、缓存以及文档说明目录
IGNORE_DIRS = {
    '.git', '.idea', '.vscode', '__pycache__', 
    'venv', '.venv', 'node_modules', 'docs','test','tests'
}
# 忽略合并脚本自身和输出文件
IGNORE_FILES = {OUTPUT_FILE, 'merge_code.py'}

# 排除的其他平台关键字（仅保留抖音和小红书相关内容）
EXCLUDED_PLATFORMS = {'bilibili', 'kuaishou', 'tieba', 'weibo', 'zhihu', 'baidu_tieba'}

# 仅允许代码类文件（排除 .md, .txt 等说明文件）
ALLOWED_EXTENSIONS = {'.py', '.js'}

def should_exclude(path: str) -> bool:
    """
    判断路径是否需要排除
    """
    parts = path.split(os.sep)
    for part in parts:
        # 检查是否属于忽略的目录或文件
        if part in IGNORE_DIRS or part in IGNORE_FILES:
            return True
        
        # 检查是否包含需要排除的平台关键字
        part_lower = part.lower()
        if any(platform in part_lower for platform in EXCLUDED_PLATFORMS):
            return True
    return False

def build_tree_and_collect_files(dir_path, prefix=""):
    """
    递归构建目录树并收集符合条件的代码文件路径
    """
    tree_str = ""
    file_paths = []

    try:
        items = sorted(os.listdir(dir_path))
    except PermissionError:
        return tree_str, file_paths

    # 过滤出不需要排除的子项
    filtered_items = []
    for item in items:
        full_path = os.path.join(dir_path, item)
        if not should_exclude(full_path):
            # 如果是文件，还需要检查后缀是否为代码文件
            if os.path.isfile(full_path):
                ext = os.path.splitext(item)[1].lower()
                if ext in ALLOWED_EXTENSIONS:
                    filtered_items.append(item)
            else:
                filtered_items.append(item)

    # 再次过滤，避免在树中显示空的目录（其下没有符合条件的代码文件）
    temp_items = []
    for item in filtered_items:
        full_path = os.path.join(dir_path, item)
        if os.path.isdir(full_path):
            _, sub_files = build_tree_and_collect_files(full_path)
            if sub_files:  # 只有当子目录含有代码文件时才保留该目录
                temp_items.append(item)
        else:
            temp_items.append(item)
    filtered_items = temp_items

    for i, item in enumerate(filtered_items):
        full_path = os.path.join(dir_path, item)
        is_last = (i == len(filtered_items) - 1)
        connector = "└── " if is_last else "├── "

        if os.path.isdir(full_path):
            tree_str += f"{prefix}{connector}{item}/\n"
            next_prefix = prefix + ("    " if is_last else "│   ")
            sub_tree, sub_files = build_tree_and_collect_files(full_path, next_prefix)
            tree_str += sub_tree
            file_paths.extend(sub_files)
        else:
            tree_str += f"{prefix}{connector}{item}\n"
            file_paths.append(full_path)

    return tree_str, file_paths

def main():
    root_dir = os.path.abspath(".")
    root_name = os.path.basename(root_dir)

    print("正在扫描目录并提取代码文件...")
    tree_header = f"{root_name}/\n"
    tree_body, file_list = build_tree_and_collect_files(root_dir)
    full_tree = tree_header + tree_body

    print(f"正在写入合并文件: {OUTPUT_FILE} ...")
    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            # 1. 写入目录结构
            f.write("============================================================================\n")
            f.write("项目代码目录结构 (已过滤非代码文件及非指定平台)\n")
            f.write("============================================================================\n")
            f.write(full_tree)
            f.write("\n\n")

            # 2. 写入代码内容
            for file_path in file_list:
                relative_path = os.path.relpath(file_path, root_dir)
                f.write("============================================================================\n")
                f.write(f"File: {relative_path}\n")
                f.write("============================================================================\n")
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as src_file:
                        content = src_file.read()
                        f.write(content)
                except Exception as e:
                    f.write(f"[无法读取文件内容: {e}]\n")
                f.write("\n\n")
        
        print(f"合并完成。结果已保存至: {OUTPUT_FILE}")
    except Exception as e:
        print(f"写入合并文件时遇到错误: {e}")

if __name__ == "__main__":
    main()