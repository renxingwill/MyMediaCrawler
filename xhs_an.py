import os
import sys
import json
import time
import subprocess
import urllib.request
from pathlib import Path
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from openai import OpenAI

# ======================================================================
# --- 0. 环境与依赖初始化 ---
# ======================================================================

try:
    import torch
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
except ImportError:
    print("错误: 未找到 'funasr' 或 'torch'。请先安装: pip install funasr torch modelscope")
    sys.exit(1)

try:
    import easyocr
except ImportError:
    print("错误: 未找到 'easyocr'。请先安装: pip install easyocr")
    sys.exit(1)

# 设置当前工作目录为脚本所在目录
try:
    script_path = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_path = os.getcwd()

os.chdir(script_path)
load_dotenv()

# ======================================================================
# --- 1. 全局路径与配置区域 ---
# ======================================================================

# 输入的本地小红书 JSONL 绝对路径
COMMENTS_JSONL_PATH = Path(r"C:\lzj\video\MediaCrawler\data\xhs\jsonl\search_comments_2026-06-15.jsonl")
CONTENTS_JSONL_PATH = Path(r"C:\lzj\video\MediaCrawler\data\xhs\jsonl\search_contents_2026-06-15.jsonl")

# 结果保存的输出目录（保存至 CONTENTS_JSONL_PATH 的父目录下）
OUTPUT_DIR = CONTENTS_JSONL_PATH.parent / f"{CONTENTS_JSONL_PATH.stem}_extracted_data"
OUTPUT_DIR.mkdir(exist_ok=True)

# 临时资源保存目录
TEMP_AUDIO_DIR = Path(script_path) / "temp_audio"
TEMP_AUDIO_DIR.mkdir(exist_ok=True)
TEMP_IMAGE_DIR = Path(script_path) / "temp_images"
TEMP_IMAGE_DIR.mkdir(exist_ok=True)

# 过滤阈值配置
MIN_NOTE_LIKES = 5000            # 笔记点赞数
MIN_PARENT_COMMENT_LIKES = 100  # 一级评论点赞数
MIN_SUB_COMMENT_LIKES = 50       # 二级评论点赞数
MAX_AGE_YEARS = 5                # 过滤笔记的最大年限

# ASR 模型缓存配置
MODEL_CACHE_DIR = Path("C:/models")

# 大模型 API 配置
api_key = os.getenv("API_KEY1")
base_url = os.getenv("BASE_URL_LOCAL")
chat_model = os.getenv("CHAT_MODEL")

if not all([api_key, base_url, chat_model]):
    print("错误：请检查 .env 配置文件中的 API 凭证。")
    sys.exit(1)

client = OpenAI(api_key=api_key, base_url=base_url)

# ======================================================================
# --- 2. 辅助工具函数 ---
# ======================================================================

def format_bj_date(ts):
    """将 Unix 时间戳（支持秒级或毫秒级）转换为北京时间 YYYYMMDD 格式"""
    if not ts:
        return "未知时间"
    try:
        ts = float(ts)
        # 兼容毫秒级时间戳
        if ts > 1e11:
            ts = ts / 1000
        tz_bj = timezone(timedelta(hours=8))
        return datetime.fromtimestamp(int(ts), tz=tz_bj).strftime("%Y%m%d")
    except Exception:
        return "时间格式错误"

def parse_count(val, default=0):
    """安全地将包含 '万'、'k' 或小数点的数值字符串或纯数值转换为整数"""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return int(val)
    val_str = str(val).strip()
    if not val_str:
        return default
    try:
        val_str_lower = val_str.lower()
        if '万' in val_str_lower:
            num = val_str_lower.replace('万', '').strip()
            return int(float(num) * 10000)
        elif 'k' in val_str_lower:
            num = val_str_lower.replace('k', '').strip()
            return int(float(num) * 1000)
        
        # 去除非数字和小数点
        cleaned = "".join(c for c in val_str if c.isdigit() or c == '.')
        if not cleaned:
            return default
        if '.' in cleaned:
            return int(float(cleaned))
        return int(cleaned)
    except Exception:
        return default

def safe_int(val, default=0):
    """安全地将普通字段转换为纯整数"""
    if val is None:
        return default
    try:
        s = "".join(c for c in str(val) if c.isdigit())
        return int(s) if s else default
    except ValueError:
        return default

def download_file(url: str, dest_path: Path) -> bool:
    """下载媒体资源"""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response, open(dest_path, "wb") as out_file:
            out_file.write(response.read())
        return True
    except Exception as e:
        print(f"   -> [下载失败] URL: {url} | 原因: {e}")
        return False

def extract_audio(video_path: Path) -> Path:
    """从视频中提取单声道音频"""
    temp_audio = video_path.with_suffix('.temp.wav')
    try:
        command = [
            'ffmpeg', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
            str(temp_audio), '-y', '-loglevel', 'quiet'
        ]
        subprocess.run(command, check=True)
        return temp_audio
    except Exception as e:
        print(f"   -> [FFmpeg 提取失败] 原因: {e}")
        if temp_audio.exists():
            os.remove(temp_audio)
        return None

# ======================================================================
# --- 3. 核心数据解析与过滤流程 ---
# ======================================================================

def parse_and_filter_local_files():
    """解析指定目录下的小红书 contents 与 comments 文件，并进行条件过滤"""
    if not CONTENTS_JSONL_PATH.exists():
        print(f"错误：未找到内容文件: {CONTENTS_JSONL_PATH}")
        sys.exit(1)
    if not COMMENTS_JSONL_PATH.exists():
        print(f"错误：未找到评论文件: {COMMENTS_JSONL_PATH}")
        sys.exit(1)

    filtered_notes = {}
    all_l1_comments = {}  # 用于临时记录所有一级评论的内容，供未达标的一级回复追溯
    now_ts = time.time()
    max_age_sec = MAX_AGE_YEARS * 365 * 24 * 3600

    print("开始读取小红书笔记数据...")
    with open(CONTENTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                nid = item.get("note_id")
                
                # 获取时间并兼容毫秒级
                raw_time = safe_int(item.get("time", 0))
                create_time = raw_time / 1000 if raw_time > 1e11 else raw_time
                
                liked_count = parse_count(item.get("liked_count", 0))

                is_within_time = (now_ts - create_time) <= max_age_sec
                is_liked_enough = liked_count > MIN_NOTE_LIKES

                if is_liked_enough:
                    if is_within_time:
                        # 合并标题和正文描述
                        title_text = item.get("title", "").strip()
                        desc_text = item.get("desc", "").strip()
                        full_content = f"【标题】: {title_text}\n【正文】: {desc_text}"

                        filtered_notes[nid] = {
                            "note_id": nid,
                            "type": item.get("type", "normal"),
                            "title": title_text,
                            "full_content": full_content,
                            "liked_count": liked_count,
                            "collected_count": parse_count(item.get("collected_count", 0)),
                            "comment_count": parse_count(item.get("comment_count", 0)),
                            "share_count": parse_count(item.get("share_count", 0)),
                            "create_time": format_bj_date(create_time),
                            "image_list": item.get("image_list", ""),
                            "video_url": item.get("video_url", ""),
                            "comments": [],
                            "transcript": "",
                            "ocr_text": ""
                        }
                    else:
                        print(f" -> 笔记 [{item.get('title')[:15]}...] 因发布时间超过 {MAX_AGE_YEARS} 年被过滤")
            except Exception as e:
                print(f"解析笔记行 {idx} 失败: {e}")

    print(f"初步筛选出符合条件的笔记数量: {len(filtered_notes)}")

    print("开始读取并匹配评论数据...")
    with open(COMMENTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                c_item = json.loads(line)
                nid = c_item.get("note_id")
                
                if nid in filtered_notes:
                    # 标准化判定一级/二级回复。如 parent_comment_id 为 0、"0"、空或 None 均视作一级评论
                    parent_id_raw = c_item.get("parent_comment_id")
                    if parent_id_raw is None or str(parent_id_raw).strip() in ("0", "", "None"):
                        parent_id = "0"
                    else:
                        parent_id = str(parent_id_raw).strip()

                    like_count = parse_count(c_item.get("like_count", 0))
                    raw_c_time = safe_int(c_item.get("create_time", 0))
                    c_time = raw_c_time / 1000 if raw_c_time > 1e11 else raw_c_time
                    
                    sub_comment_count = parse_count(c_item.get("sub_comment_count", 0))
                    formatted_c_time = format_bj_date(c_time)

                    # 一级评论过滤与记录
                    if parent_id == "0":
                        c_id = c_item.get("comment_id")
                        all_l1_comments[c_id] = {
                            "content": c_item.get("content", "").strip(),
                            "like_count": like_count
                        }

                        if like_count > MIN_PARENT_COMMENT_LIKES:
                            filtered_notes[nid]["comments"].append({
                                "comment_id": c_id,
                                "parent_id": parent_id,
                                "content": c_item.get("content", "").strip(),
                                "like_count": like_count,
                                "sub_comment_count": sub_comment_count,
                                "ip_location": c_item.get("ip_location") or "未知",
                                "create_time": formatted_c_time,
                                "level": 1
                            })
                    # 二级评论过滤
                    else:
                        if like_count > MIN_SUB_COMMENT_LIKES:
                            filtered_notes[nid]["comments"].append({
                                "comment_id": c_item.get("comment_id"),
                                "parent_id": parent_id,
                                "content": c_item.get("content", "").strip(),
                                "like_count": like_count,
                                "sub_comment_count": sub_comment_count,
                                "ip_location": c_item.get("ip_location") or "未知",
                                "create_time": formatted_c_time,
                                "level": 2
                            })
            except Exception as e:
                print(f"解析评论行 {idx} 失败: {e}")

    # 后处理：遍历所有过滤后的二级评论，补充它的一级评论上下文
    for nid, ndata in filtered_notes.items():
        for comment in ndata["comments"]:
            if comment["level"] == 2:
                p_id = comment["parent_id"]
                p_info = all_l1_comments.get(p_id)
                if p_info:
                    comment["parent_content"] = p_info["content"]
                    comment["parent_like_count"] = p_info["like_count"]
                else:
                    comment["parent_content"] = "（未抓取到原一级评论内容）"
                    comment["parent_like_count"] = 0

    return filtered_notes

# ======================================================================
# --- 4. OCR 提取流程 (小红书图文核心) ---
# ======================================================================

def process_image_ocr(filtered_notes: dict):
    """使用 EasyOCR 进行笔记图片的文字内容识别"""
    if not filtered_notes:
        return

    has_images = any(v.get("image_list") for v in filtered_notes.values())
    if not has_images:
        print("未检测到包含图片的笔记，跳过 OCR 阶段。")
        return

    print("正在初始化 EasyOCR 模型 (CPU 运行)...")
    try:
        # 初始化 EasyOCR，支持简体中文与英文识别
        reader = easyocr.Reader(['ch_sim', 'en'], gpu=torch.cuda.is_available())
    except Exception as e:
        print(f"OCR 模型加载失败: {e}")
        return

    for idx, (nid, ndata) in enumerate(filtered_notes.items(), 1):
        image_urls_str = ndata.get("image_list", "")
        if not image_urls_str:
            continue

        # 解析以逗号分隔的图片链接
        urls = [url.strip() for url in image_urls_str.split(",") if url.strip()]
        if not urls:
            continue

        print(f"\n[{idx}/{len(filtered_notes)}] 正在处理笔记图片 OCR: {ndata['title'][:15]}...")
        ocr_results = []
        
        # 限制每篇笔记最多处理 3 张图片，防止耗时过长
        for img_idx, url in enumerate(urls[:3], 1):
            dest_file = TEMP_IMAGE_DIR / f"{nid}_{img_idx}.webp"
            if download_file(url, dest_file):
                try:
                    result = reader.readtext(str(dest_file), detail=0)
                    if result:
                        text_content = " ".join(result).strip()
                        if text_content:
                            ocr_results.append(f"[图片#{img_idx}]: {text_content}")
                except Exception as ocr_err:
                    print(f"   -> [OCR 解析失败] 索引: {img_idx} | 原因: {ocr_err}")
                finally:
                    if dest_file.exists():
                        os.remove(dest_file)
        
        if ocr_results:
            ndata["ocr_text"] = "\n".join(ocr_results)
            print(f"   -> OCR 提取文字片段: {ndata['ocr_text'][:40]}...")
        else:
            ndata["ocr_text"] = ""

# ======================================================================
# --- 5. ASR 转写流程 ---
# ======================================================================

def load_asr_model():
    print("正在初始化 SenseVoiceSmall ASR 模型...")
    os.environ.setdefault("MODELSCOPE_HOME", str(MODEL_CACHE_DIR))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoModel(
        model="iic/SenseVoiceSmall",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=device,
        disable_update=True,
        log_level="ERROR"
    )

def process_audio_transcription(filtered_notes: dict):
    if not filtered_notes:
        return

    has_video_targets = any(v.get("video_url") for v in filtered_notes.values())
    if not has_video_targets:
        print("未检测到含有视频的笔记，跳过 ASR 语音识别。")
        return

    model = load_asr_model()

    for idx, (nid, ndata) in enumerate(filtered_notes.items(), 1):
        if not ndata.get("video_url"):
            continue

        print(f"\n[{idx}/{len(filtered_notes)}] 正在处理视频笔记: {ndata['title'][:20]}...")
        audio_path = None
        temp_video_path = None

        dest_video = TEMP_AUDIO_DIR / f"{nid}.mp4"
        if download_file(ndata["video_url"], dest_video):
            temp_video_path = dest_video
            audio_path = extract_audio(dest_video)

        if audio_path and audio_path.exists():
            try:
                print("   -> 开始 ASR 语音识别...")
                res = model.generate(
                    input=str(audio_path),
                    cache={},
                    language="auto",
                    use_itn=True,
                    batch_size_s=60,
                    merge_vad=True
                )
                transcript_text = rich_transcription_postprocess(res[0]["text"])
                ndata["transcript"] = transcript_text
                print(f"   -> 识别内容: {transcript_text[:40]}...")
            except Exception as e:
                print(f"   -> [语音转写失败] 原因: {e}")
            finally:
                if audio_path.exists():
                    os.remove(audio_path)
                if temp_video_path and temp_video_path.exists():
                    os.remove(temp_video_path)
        else:
            print("   -> 无法下载视频或提取音频失败。")

# ======================================================================
# --- 6. 商业模式分析 (LLM) ---
# ======================================================================

def analyze_with_llm(filtered_notes: dict):
    data_summary = ""
    for idx, (nid, ndata) in enumerate(filtered_notes.items(), 1):
        data_summary += f"### 小红书笔记样本 #{idx}\n"
        data_summary += f"- 笔记ID: {nid}\n"
        data_summary += f"- 笔记类型: {ndata.get('type', 'normal')}\n"
        data_summary += f"- 发布时间: {ndata.get('create_time', '未知时间')}\n"
        data_summary += f"- 标题与内容正文:\n{ndata['full_content']}\n"
        data_summary += f"- 点赞量: {ndata['liked_count']} | 收藏量: {ndata.get('collected_count', 0)} | 评论总数: {ndata['comment_count']} | 分享量: {ndata.get('share_count', 0)}\n"
        
        # 仅在存在 OCR 文本时拼接到大模型上下文
        if ndata.get("ocr_text"):
            data_summary += f"- 笔记图片提取文字 (OCR):\n{ndata['ocr_text']}\n"
        
        # 仅在存在转录文本时拼接
        if ndata.get("transcript"):
            data_summary += f"- 视频语音识别文本: {ndata['transcript']}\n"
            
        data_summary += f"- 符合筛选条件的高赞评论:\n"
        if ndata["comments"]:
            l1_comments = [c for c in ndata["comments"] if c["level"] == 1]
            l2_comments = [c for c in ndata["comments"] if c["level"] == 2]
            printed_l2_ids = set()

            # 嵌套循环展现
            for l1 in l1_comments:
                data_summary += f"  * [一级高赞][时间:{l1.get('create_time', '未知时间')}][来自:{l1['ip_location']}][赞同数:{l1['like_count']}][子评论数:{l1.get('sub_comment_count', 0)}]: {l1['content']}\n"
                for l2 in l2_comments:
                    if str(l2["parent_id"]) == str(l1["comment_id"]):
                        data_summary += f"    └─ [二级回复][时间:{l2.get('create_time', '未知时间')}][来自:{l2['ip_location']}][赞同数:{l2['like_count']}][子评论数:{l2.get('sub_comment_count', 0)}]: {l2['content']}\n"
                        printed_l2_ids.add(l2["comment_id"])

            # 兼容输出未达标的一级回复对应的二级高赞评论
            for l2 in l2_comments:
                if l2["comment_id"] not in printed_l2_ids:
                    p_content = l2.get("parent_content", "未知")
                    p_likes = l2.get("parent_like_count", 0)
                    data_summary += f"  * [二级回复(原一级未达标)][时间:{l2.get('create_time', '未知时间')}][来自:{l2['ip_location']}][赞同数:{l2['like_count']}][子评论数:{l2.get('sub_comment_count', 0)}]: {l2['content']} | [关联原一级评论(赞:{p_likes}): {p_content}]\n"
        else:
            data_summary += "  * （无符合条件的筛选评论）\n"
        data_summary += "\n"

    # 保存解析后的数据备份
    raw_output_path = OUTPUT_DIR / "final_extracted_data.json"
    raw_output_path.write_text(json.dumps(filtered_notes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[数据备份] 原始解析数据已写入: {raw_output_path.name}")
    
    llm_payload_path = OUTPUT_DIR / "llm_input_data.txt"
    llm_payload_path.write_text(data_summary, encoding="utf-8")
    print(f"[数据备份] 发送至大模型的文本数据已保存至: {llm_payload_path.name}")

    system_prompt = """
# 角色
您是一位擅长数据化洞察的商业分析师，能敏锐地从用户使用反馈和互动评论中，归纳用户的真实痛点、产品需求，进而梳理出可行商业模式。

# 任务目标
请基于我提供给您的小红书笔记正文（含图文、视频转录、图片OCR提取的文字内容）、热门评论以及交互数据（包含点赞、收藏、分享、子评论等关键指标），撰写一份结构化、有理有据的“用户需求与商业机会洞察报告”。

# 报告结构要求
请根据以下模块输出分析结果：
1. **核心痛点与需求挖掘**：分析数据中暴露出了哪些普遍存在的痛点（例如，工具易用性、特定人际交往场景、副业落地的困难、信息差）。
2. **目标群体画像描绘**：受这些痛点困扰的人群具有怎样的群体特征和行为取向。
3. **商业变现路径与产品设想**：
   - 针对上述需求，建议开发或改进何种形态的产品/服务（如特定功能小程序、社群服务、技能培训、提效工具）？
   - 建议采取何种商业变现机制（如付费订阅、内置广告、会员制等）。
4. **决策与判断依据**：
   - 请指出支持您上述推论的具体数据证据（需结合收藏、点赞、高赞评论中用户的实际反馈来论述）。
5. **合规、技术与竞争风险防范**：指出在落地这些想法时可能会面临的具体挑战。

# 约束条件
- 语气保持严谨、客观，观点需紧扣所提供的数据，不包含脱离上下文的空泛分析。
"""

    print("正在提交数据至大模型进行商业模式分析...")
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"以下是经过筛选的小红书图文与视频数据（包含完备的赞同、收藏、分享、子评论指标，以及图片 OCR、视频转录文本）：\n\n{data_summary}"}
            ],
            model=chat_model,
            temperature=0.2,
        )
        report = response.choices[0].message.content
        
        # 将分析报告写入 Markdown
        report_path = OUTPUT_DIR / "business_insight_report.md"
        report_path.write_text(report, encoding="utf-8")
        print(f"[业务报告] 商业洞察分析已成功输出至: {report_path.name}")
    except Exception as e:
        print(f"[错误] 调用模型接口失败: {e}")

# ======================================================================
# --- 7. 运行入口 ---
# ======================================================================

if __name__ == "__main__":
    print("=" * 60)
    print(" 小红书数据分析、图片OCR与音转写工具 ".center(40, "="))
    print(f" 当前工作目录: {script_path}")
    print("=" * 60)

    # 定义备份数据路径
    cache_file = OUTPUT_DIR / "final_extracted_data.json"

    # 检查历史过滤与转写数据是否存在
    if cache_file.exists():
        print(f"[缓存提示] 检测到已存在历史解析文件 {cache_file.name}。")
        print("   -> 正在跳过文件解析、OCR与语音识别阶段，直接加载并运行大模型商业逻辑分析...")
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                note_data = json.load(f)
            # 直接进入大模型分析
            analyze_with_llm(note_data)
        except Exception as e:
            print(f"[错误] 加载本地缓存数据失败: {e}，将重新执行完整解析流程。")
            cache_file = None

    # 若无缓存或缓存加载失败，执行完整流程
    if not cache_file or not cache_file.exists():
        # 1. 过滤本地 JSONL 文件
        note_data = parse_and_filter_local_files()

        if note_data:
            # 2. 对图文笔记进行图片 OCR 文字提取
            process_image_ocr(note_data)

            # 3. 对视频笔记进行 ASR 音频转写
            process_audio_transcription(note_data)

            # 4. 大模型商业逻辑分析并输出本地文件
            analyze_with_llm(note_data)
        else:
            print("未筛选到任何符合条件的笔记数据，请根据需要调整 MAX_AGE_YEARS 或点赞阈值。")

    print("\n" + "=" * 60)
    print(" 完成处理 ".center(52, "="))
    print("=" * 60)