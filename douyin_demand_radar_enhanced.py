import os
import sys
import json
import time
import subprocess
import urllib.request
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone, timedelta  # 用于处理时区及时间格式化
from dotenv import load_dotenv
from openai import OpenAI
import re   # 用于正则清洗 normalize_text 和 JSON 块提取
import csv  # 用于写入 CSV 格式文件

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
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
except ImportError:
    print("错误: 未找到 'sentence_transformers' 或 'scikit-learn'。请先安装: pip install sentence-transformers scikit-learn")
    sys.exit(1)

# 设置当前工作目录为脚本所在目录
try:
    script_path = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_path = os.getcwd()

os.chdir(script_path)
load_dotenv()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# ======================================================================
# --- 1. 全局路径与配置区域 ---
# ======================================================================

# 平台配置选择，可选值: "bili" 或 "dy"。
# 默认使用 "auto"：根据文件路径名中是否包含 "bili" 自动判定
PLATFORM_CONFIG = "dy" 

# 抖音路径配置
DY_COMMENTS_PATH = Path(r"C:\lzj\video\MediaCrawler\data\douyin\jsonl\search_comments_2026-08-21.jsonl")
DY_CONTENTS_PATH = Path(r"C:\lzj\video\MediaCrawler\data\douyin\jsonl\search_contents_2026-08-21.jsonl")

# Bilibili 路径配置
BILI_COMMENTS_PATH = Path(r"C:\lzj\video\MediaCrawler\data\bili\jsonl\search_comments_2026-08-14.jsonl")
BILI_CONTENTS_PATH = Path(r"C:\lzj\video\MediaCrawler\data\bili\jsonl\search_contents_2026-08-14.jsonl")

# 确定当前运行的平台与对应路径
def detect_platform():
    if PLATFORM_CONFIG == "bili":
        return "bili", BILI_COMMENTS_PATH, BILI_CONTENTS_PATH
    elif PLATFORM_CONFIG == "dy":
        return "dy", DY_COMMENTS_PATH, DY_CONTENTS_PATH
    else:
        # 自动探测
        if "bili" in str(BILI_CONTENTS_PATH).lower():
            return "bili", BILI_COMMENTS_PATH, BILI_CONTENTS_PATH
        return "dy", DY_COMMENTS_PATH, DY_CONTENTS_PATH

PLATFORM, COMMENTS_JSONL_PATH, CONTENTS_JSONL_PATH = detect_platform()

print(f"当前分析平台已确定为: {PLATFORM.upper()}")
print(f"正在读取评论路径: {COMMENTS_JSONL_PATH}")
print(f"正在读取内容路径: {CONTENTS_JSONL_PATH}")

# 结果保存的输出目录（加入 PLATFORM 前缀，自动区分 bili 和 dy 文件夹）
OUTPUT_DIR = Path(script_path) / f"{PLATFORM}_{CONTENTS_JSONL_PATH.stem}_extracted_data"
OUTPUT_DIR.mkdir(exist_ok=True)

# 临时音频保存目录（同样加入前缀，避免多任务运行时冲突）
TEMP_AUDIO_DIR = Path(script_path) / f"temp_audio_{PLATFORM}"
TEMP_AUDIO_DIR.mkdir(exist_ok=True)

# 需求雷达输出子目录（保持不变）
DEMAND_DIR = OUTPUT_DIR / "demand_radar"
DEMAND_DIR.mkdir(exist_ok=True)

# 过滤阈值配置
MIN_VIDEO_LIKES = 30000          # 视频点赞数大于 3 万
MIN_PARENT_COMMENT_LIKES = 200  # 一级评论点赞数大于 200
MIN_SUB_COMMENT_LIKES = 100      # 二级评论点赞数大于 100
MAX_AGE_YEARS = 5                # 过滤视频的最大年限

# ASR 模型缓存配置
MODEL_CACHE_DIR = Path("C:/models")

# 大模型 API 配置与分包限制
api_key = os.getenv("API_KEY1")
base_url = os.getenv("BASE_URL_LOCAL")
chat_model = os.getenv("CHAT_MODEL") or os.getenv("CHAT_MODEL")

if not all([api_key, base_url, chat_model]):
    print("错误：请检查 .env 配置文件中的 API 凭证。")
    sys.exit(1)

client = OpenAI(api_key=api_key, base_url=base_url)

# 动态分包阈值控制
MAX_TOKENS_PER_CHUNK = 40000     # 每个 LLM 批次处理的安全 Token 阈值
TOP_COMMENT_PER_VIDEO = 5        # 每条视频保留的典型一级评论数
TOP_SUBCOMMENT_PER_L1 = 3        # 每条一级评论保留的典型二级评论数

# 兜底规则匹配关键词
PAIN_KEYWORDS = [
    "太麻烦", "求推荐", "有没有工具", "怎么办", "跪求", "求方法", "自动", "批量", "模板",
    "省时间", "一键", "效率", "太累", "崩溃", "手工", "重复", "整理", "汇总", "复用", "生成"
]

PAY_SIGNAL_KEYWORDS = [
    "愿意买", "多少钱", "付费", "收费", "订阅", "会员", "有没有现成的", "哪里有",
    "能不能出一个", "想要一个", "求软件", "求工具", "能卖吗", "商业化"
]

# ======================================================================
# --- 2. 辅助工具函数 ---
# ======================================================================

def format_bj_date(ts):
    """将 Unix 时间戳转换为北京时间 YYYYMMDD 格式"""
    if not ts:
        return "未知时间"
    try:
        tz_bj = timezone(timedelta(hours=8))
        return datetime.fromtimestamp(int(ts), tz=tz_bj).strftime("%Y%m%d")
    except Exception:
        return "时间格式错误"

def safe_int(val, default=0):
    """安全地将字段转换为整数"""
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

def normalize_text(text: str) -> str:
    """基础文本清洗：去空白，避免空值报错"""
    return re.sub(r"\s+", " ", (text or "")).strip()

def count_keyword_hits(text: str, keywords: list[str]) -> int:
    """统计关键词命中数"""
    t = normalize_text(text)
    return sum(1 for k in keywords if k and k in t)

def estimate_tokens(text: str, model_name: str) -> int:
    """估算文本占用的 Token 数量"""
    try:
        import tiktoken
        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except ImportError:
        # 备用方案：中文混排场景下，字符长度乘以保守系数作估算
        return int(len(text) * 1.5)

def extract_json_block(text: str):
    """从模型输出中稳健解析 JSON 对象/数组"""
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    code_block_match = re.search(r"```json\s*(.*?)```", text, re.S | re.I)
    if code_block_match:
        block = code_block_match.group(1).strip()
        try:
            return json.loads(block)
        except Exception:
            pass

    start_candidates = [i for i in [text.find("{"), text.find("[")] if i != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)
    end_obj = text.rfind("}")
    end_arr = text.rfind("]")
    end = max(end_obj, end_arr)
    if end <= start:
        return None

    fragment = text[start:end + 1]
    try:
        return json.loads(fragment)
    except Exception:
        return None

# ======================================================================
# --- 3. 核心数据解析与过滤流程 ---
# ======================================================================

def parse_and_filter_local_files() -> dict:
    """解析指定目录下的 contents 与 comments 文件，并进行多维条件过滤与上下文补全"""
    if not CONTENTS_JSONL_PATH.exists():
        print(f"错误：未找到视频内容文件: {CONTENTS_JSONL_PATH}")
        sys.exit(1)
    if not COMMENTS_JSONL_PATH.exists():
        print(f"错误：未找到视频评论文件: {COMMENTS_JSONL_PATH}")
        sys.exit(1)

    # 识别当前读取的文件是否属于 B站
    is_bili = (PLATFORM == "bili")

    filtered_videos = {}
    all_l1_comments = {}  # 用于临时记录所有一级评论的内容
    now_ts = time.time()
    max_age_sec = MAX_AGE_YEARS * 365 * 24 * 3600

    print("开始读取视频内容数据...")
    with open(CONTENTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                
                # 兼容性字段映射：如果是 B站 数据，则映射为程序通用的抖音字段名
                if is_bili:
                    aid = item.get("video_id")
                    title = item.get("title", "").strip()
                    liked_count = safe_int(item.get("liked_count", 0))
                    collected_count = safe_int(item.get("video_favorite_count", 0))
                    comment_count = safe_int(item.get("video_comment", 0))
                    share_count = safe_int(item.get("video_share_count", 0))
                    music_download_url = ""  # B站无直链音频字段
                    video_download_url = item.get("video_url", "")  # B站视频落地页URL
                else:
                    aid = item.get("aweme_id")
                    title = item.get("title", "").strip()
                    liked_count = safe_int(item.get("liked_count", 0))
                    collected_count = safe_int(item.get("collected_count", 0))
                    comment_count = safe_int(item.get("comment_count", 0))
                    share_count = safe_int(item.get("share_count", 0))
                    music_download_url = item.get("music_download_url", "")
                    video_download_url = item.get("video_download_url", "")

                create_time = safe_int(item.get("create_time", 0))
                is_within_time = (now_ts - create_time) <= max_age_sec
                is_liked_enough = liked_count > MIN_VIDEO_LIKES

                if is_liked_enough:
                    if is_within_time:
                        filtered_videos[aid] = {
                            "aweme_id": aid,
                            "title": title,
                            "liked_count": liked_count,
                            "collected_count": collected_count,
                            "comment_count": comment_count,
                            "share_count": share_count,
                            "create_time": format_bj_date(create_time),
                            "music_download_url": music_download_url,
                            "video_download_url": video_download_url,
                            "comments": [],
                            "transcript": ""
                        }
                    else:
                        print(f" -> 视频 [{title[:15]}...] 因发布时间超过 {MAX_AGE_YEARS} 年被过滤")
            except Exception as e:
                print(f"解析视频行 {idx} 失败: {e}")

    print(f"初步筛选出符合条件的视频数量: {len(filtered_videos)}")

    print("开始读取并匹配评论数据...")
    with open(COMMENTS_JSONL_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                c_item = json.loads(line)
                
                # 兼容性字段映射：关联对应的视频ID
                aid = c_item.get("video_id") if is_bili else c_item.get("aweme_id")
                
                if aid in filtered_videos:
                    parent_id = str(c_item.get("parent_comment_id", "0"))
                    like_count = safe_int(c_item.get("like_count", 0))
                    c_time = safe_int(c_item.get("create_time", 0))
                    sub_comment_count = safe_int(c_item.get("sub_comment_count", 0))
                    formatted_c_time = format_bj_date(c_time)
                    # Bilibili 评论不含 ip_location 字段，采用未知兜底
                    ip_location = c_item.get("ip_location", "未知") if not is_bili else "未知"

                    # 统一判定父级节点
                    if parent_id in ("0", "", "None", None):
                        parent_id = "0"
                        c_id = str(c_item.get("comment_id"))
                        all_l1_comments[c_id] = {
                            "content": c_item.get("content", "").strip(),
                            "like_count": like_count
                        }

                        if like_count > MIN_PARENT_COMMENT_LIKES:
                            filtered_videos[aid]["comments"].append({
                                "comment_id": c_id,
                                "parent_id": parent_id,
                                "content": c_item.get("content", "").strip(),
                                "like_count": like_count,
                                "sub_comment_count": sub_comment_count,
                                "ip_location": ip_location,
                                "create_time": formatted_c_time,
                                "level": 1
                            })
                    else:
                        if like_count > MIN_SUB_COMMENT_LIKES:
                            filtered_videos[aid]["comments"].append({
                                "comment_id": str(c_item.get("comment_id")),
                                "parent_id": parent_id,
                                "content": c_item.get("content", "").strip(),
                                "like_count": like_count,
                                "sub_comment_count": sub_comment_count,
                                "ip_location": ip_location,
                                "create_time": formatted_c_time,
                                "level": 2
                            })
            except Exception as e:
                print(f"解析评论行 {idx} 失败: {e}")

    # 后处理：遍历二级回复，回溯补齐其对应的一级评论内容（保持不变）
    for aid, vdata in filtered_videos.items():
        for comment in vdata["comments"]:
            if comment["level"] == 2:
                p_id = comment["parent_id"]
                p_info = all_l1_comments.get(p_id)
                if p_info:
                    comment["parent_content"] = p_info["content"]
                    comment["parent_like_count"] = p_info["like_count"]
                else:
                    comment["parent_content"] = "（未抓取到原一级评论内容）"
                    comment["parent_like_count"] = 0

    return filtered_videos

# ======================================================================
# --- 4. ASR 转写流程 ---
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

def process_audio_transcription(filtered_videos: dict):
    if not filtered_videos:
        return

    has_download_targets = any(v["music_download_url"] or v["video_download_url"] for v in filtered_videos.values())
    if not has_download_targets:
        print("未检测到有效媒体下载链接，跳过 ASR 阶段。")
        return

    model = load_asr_model()

    for idx, (aid, vdata) in enumerate(filtered_videos.items(), 1):
        print(f"\n[{idx}/{len(filtered_videos)}] 正在处理视频: {vdata['title'][:20]}...")
        audio_path = None
        temp_video_path = None

        if vdata["music_download_url"]:
            dest_file = TEMP_AUDIO_DIR / f"{aid}.mp3"
            if download_file(vdata["music_download_url"], dest_file):
                audio_path = dest_file
        
        if not audio_path and vdata["video_download_url"]:
            dest_video = TEMP_AUDIO_DIR / f"{aid}.mp4"
            if download_file(vdata["video_download_url"], dest_video):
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
                vdata["transcript"] = transcript_text
                print(f"   -> 识别内容: {transcript_text[:40]}...")
            except Exception as e:
                print(f"   -> [识别失败] 原因: {e}")
            finally:
                if audio_path.exists():
                    os.remove(audio_path)
                if temp_video_path and temp_video_path.exists():
                    os.remove(temp_video_path)
        else:
            print("   -> 无法下载媒体资源或转码失败，跳过音频识别。")

# ======================================================================
# --- 5. 语义聚类工具 ---
# ======================================================================

def cluster_and_sort_videos(video_data: dict, n_clusters: int = 3) -> dict:
    """利用本地 SentenceTransformer 模型对过滤文本执行语义聚类与逻辑排序"""
    if not video_data:
        return video_data

    aids = list(video_data.keys())
    corpus = []
    
    for aid in aids:
        v = video_data[aid]
        # 优先使用 ASR 文本，无 ASR 则使用视频标题兜底聚类
        text = v.get("transcript", "").strip() or v.get("title", "").strip()
        corpus.append(text)

    actual_clusters = min(n_clusters, len(aids))
    if actual_clusters < 2:
        print("样本总数过少，跳过语义聚类，默认归为类 0")
        for aid in aids:
            video_data[aid]["cluster_category"] = 0
        return video_data

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"正在加载轻量级中文嵌入模型 BAAI/bge-small-zh-v1.5 (计算设备: {device.upper()})...")
        
        from modelscope import snapshot_download
        model_dir = snapshot_download('BAAI/bge-small-zh-v1.5', cache_dir=str(MODEL_CACHE_DIR))
        model = SentenceTransformer(model_dir, device=device)
        
        print(f"正在为 {len(corpus)} 个样本生成文本向量特征...")
        embeddings = model.encode(corpus, show_progress_bar=False, normalize_embeddings=True)
        
        print(f"正在调用 KMeans 算法进行聚类分组 (K={actual_clusters})...")
        kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        for idx, aid in enumerate(aids):
            video_data[aid]["cluster_category"] = int(labels[idx])
            
        sorted_video_data = dict(
            sorted(video_data.items(), key=lambda item: item[1].get("cluster_category", 0))
        )
        
        category_counts = {}
        for aid, item in sorted_video_data.items():
            cat = item["cluster_category"]
            category_counts[cat] = category_counts.get(cat, 0) + 1
        print(f"   -> 聚类重排完成。类群分布: {category_counts}")
        return sorted_video_data

    except Exception as e:
        print(f"[警告] 本地 ASR 向量聚类执行失败，原因: {e}。将保持原始顺序。")
        for aid in aids:
            video_data[aid]["cluster_category"] = 0
        return video_data

# ======================================================================
# --- 6. 数据精炼与文本打包分包 ---
# ======================================================================

# 找到 build_video_brief 函数，修改为以下内容：
def build_video_brief(vdata: dict, s_idx: int = None) -> str:
    """将单个视频数据拼装成一段可供 LLM 深度阅读的结构化事实文本"""
    parts = []
    # 如果传入了序号，则显式展示在标题栏，方便 LLM 引用和人类对照
    prefix = f"样本 #{s_idx} | " if s_idx is not None else ""
    
    parts.append(f"### {prefix}视频ID: {vdata.get('aweme_id')} (属于聚类群: {vdata.get('cluster_category', 0)})")
    parts.append(f"标题/描述: {vdata.get('title', '')}")
    parts.append(f"发布时间: {vdata.get('create_time', '未知时间')}")
    parts.append(f"互动表现: 点赞: {vdata.get('liked_count', 0)} | 收藏: {vdata.get('collected_count', 0)} | 评论: {vdata.get('comment_count', 0)} | 分享: {vdata.get('share_count', 0)}")
    
    if vdata.get("transcript"):
        parts.append(f"语音转录文本(ASR): {vdata['transcript']}")
    
    comments = vdata.get("comments", [])
    if comments:
        parts.append("精选高赞反馈:")
        l1_comments = [c for c in comments if c.get("level") == 1]
        l2_comments = [c for c in comments if c.get("level") == 2]
        
        for l1 in l1_comments[:TOP_COMMENT_PER_VIDEO]:
            parts.append(f"  * [一级评论]赞同数({l1.get('like_count', 0)}): {l1.get('content', '')}")
            child = [c for c in l2_comments if str(c.get("parent_id")) == str(l1.get("comment_id"))]
            for l2 in child[:TOP_SUBCOMMENT_PER_L1]:
                parts.append(f"    └─ [二级回复]赞同数({l2.get('like_count', 0)}): {l2.get('content', '')}")
                
        for l2 in l2_comments:
            is_orphaned = not any(str(l1.get("comment_id")) == str(l2.get("parent_id")) for l1 in l1_comments)
            if is_orphaned:
                p_content = l2.get("parent_content", "未知")
                p_likes = l2.get("parent_like_count", 0)
                parts.append(f"  * [二级回复(关联原低赞一级)][赞同:{l2.get('like_count', 0)}]: {l2.get('content')} | [关联原级(赞 {p_likes}): {p_content}]")
    else:
        parts.append("  * （暂无高赞重点交互评论）")
    
    parts.append("")
    return "\n".join(parts)

def shard_videos_into_chunks(video_data: dict, model_name: str) -> list[list[dict]]:
    """核心算法：依据 Token 体积将所有聚类后的视频数据拆分成不超标的批次(Chunks)"""
    chunks = []
    current_chunk = []
    
    # 模拟基础 Prompt 所占的大小作为初始偏移量
    current_chunk_tokens = 2000 
    
    for aid, vdata in video_data.items():
        brief_text = build_video_brief(vdata)
        brief_tokens = estimate_tokens(brief_text, model_name)
        
        # 若单条极其庞大，做安全截断
        if brief_tokens > MAX_TOKENS_PER_CHUNK - 2000:
            brief_text = brief_text[:int(len(brief_text)*0.6)] + "\n...[由于Token超限进行了末端截断]..."
            brief_tokens = estimate_tokens(brief_text, model_name)

        if current_chunk_tokens + brief_tokens > MAX_TOKENS_PER_CHUNK:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = [vdata]
            current_chunk_tokens = 2000 + brief_tokens
        else:
            current_chunk.append(vdata)
            current_chunk_tokens += brief_tokens

    if current_chunk:
        chunks.append(current_chunk)
        
    return chunks

# ======================================================================
# --- 7. 需求雷达生成引擎（含大模型与规则兜底） ---
# ======================================================================

def rule_based_demand_backup(video_chunk: list[dict]) -> list[dict]:
    """兜底机制：当 LLM 解析出错或响应超时，通过本地规则快速分析产生候补机会列表"""
    buckets = defaultdict(lambda: {
        "cluster_name": "",
        "user_type": "通用网民",
        "pain_point": "",
        "current_workaround": "",
        "desired_outcome": "",
        "software_direction": "",
        "pay_signal": 0,
        "urgency": 0,
        "frequency": 0,
        "software_fit": 0,
        "evidence": [],
        "score": 0,
    })

    keyword_to_cluster = {
        "脚本": "脚本生成与提效",
        "封面": "自动化视觉/封面生成",
        "标题": "爆款标题优化器",
        "剪辑": "自动化音视频编辑",
        "表格": "数据整理与报表生成",
        "私信": "智能私信自动回复",
        "批量": "批量内容操作与分发",
        "回复": "评论区智能监控与回复",
        "效率": "高频搬砖提效方案"
    }

    for vdata in video_chunk:
        brief_text = build_video_brief(vdata)
        detected_category = "日常高频痛点"
        for k, name in keyword_to_cluster.items():
            if k in brief_text:
                detected_category = name
                break
                
        bucket = buckets[detected_category]
        bucket["cluster_name"] = detected_category
        bucket["frequency"] += 1
        bucket["software_fit"] = max(bucket["software_fit"], 7)
        bucket["urgency"] = max(bucket["urgency"], min(10, count_keyword_hits(brief_text, PAIN_KEYWORDS) + 4))
        bucket["pay_signal"] = max(bucket["pay_signal"], min(10, count_keyword_hits(brief_text, PAY_SIGNAL_KEYWORDS) + 3))
        bucket["evidence"].append({
            "title": vdata.get("title", "")[:40],
            "evidence": brief_text[:300]
        })

    results = []
    for cluster, item in buckets.items():
        base_pain = min(10, 5 + item["frequency"])
        # 使用旧版经典复合评估得分
        score = round(0.25 * base_pain + 0.20 * item["frequency"] + 0.15 * item["urgency"] + 0.20 * item["software_fit"] + 0.10 * item["pay_signal"] + 0.10 * 5, 2)
        item["pain_point"] = "该场景下人工操作繁琐，反复遭遇效率瓶颈，亟需自动化、批量化工具替代。"
        item["current_workaround"] = "依靠纯人工复制粘贴、手动收集汇总、机械性回复互动。"
        item["desired_outcome"] = "一键式自动化产出、批量多线程处理、解放人工劳动力。"
        item["software_direction"] = f"垂直场景下专用的 AI 轻量工具/小程序"
        item["score"] = score * 10 # 换算到 100 分制
        item["evidence"] = item["evidence"][:3]
        results.append(item)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results

def extract_structured_demands(video_chunk: list[dict], chunk_idx: int) -> list[dict]:
    """调用大模型，对当前特定批次的语义高内聚样本展开结构化机会分析"""
    context_text = ""
    for idx, v in enumerate(video_chunk, 1):
        # 传入 idx 使得需求雷达部分的输入也带有明确的“样本 #idx”标志
        context_text += build_video_brief(v, idx) + "\n"

    system_prompt = """
# 角色
你是一名资深产品经理 + 商业分析师，擅长从短视频内容和评论中提炼真实需求，并判断是否适合做成软件产品。

# 任务
请基于我提供的抖音内容、转写文本、高赞评论，挖掘具有商业价值和高变现度的用户痛点，梳理出结构化、可商业化的软件机会。

# 输出要求
必须只输出一个标准的 JSON 数组（不用任何包裹，也不需要额外注释或说明），数组中的每个元素代表一个具体的“需求机会”，且必须精确包含以下英文字段：
- cluster_name: 需求分类名称（如：短视频智能剪辑脚本生成）
- user_type: 目标用户群体画像
- pain_point: 用户核心痛点痛在何处
- current_workaround: 用户的当前替代方案
- desired_outcome: 用户期望得到的省心结果
- software_direction: 推荐的落地软件开发方向
- pay_signal: 付费意愿与付费信号分值（1~10 整数）
- urgency: 需求迫切度评分（1~10 整数）
- frequency: 遭遇该痛点的高频度（1~10 整数）
- software_fit: 软件化与AI自动化适配性（1~10 整数）
- score: 综合商业开发价值总评分（1~100 整数）
- evidence: 证据列表，其必须是一个数组，里面每个对象包含 'title'（视频标题）和 'evidence'（具体评论、ASR原文或对应痛点的事实片段）

# 商业权重评判规则
综合分 score 偏好满足以下指标：
1. 评论区出现明显的“求工具、求推荐、怎么收费、愿意买”等强烈付费信号。
2. 痛点场景涉及极其枯燥的手工重复劳动。
"""

    print(f"正在分析批次 [{chunk_idx}] 结构化需求雷达...")
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"以下是第 {chunk_idx} 部分抖音用户样本与精选反馈评论，请提取：\n\n{context_text}"}
            ],
            model=chat_model,
            temperature=0.2,
        )
        content = response.choices[0].message.content
        parsed = extract_json_block(content)
        
        if isinstance(parsed, dict):
            parsed = parsed.get("items") or parsed.get("data") or parsed.get("results") or []
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("解析失败，未获得规范的 JSON 机会数组")
            
        return parsed
    except Exception as e:
        print(f"   -> [警告] 大模型批次 [{chunk_idx}] 需求挖掘失败，自动启用规则版本地兜底。原因: {e}")
        return rule_based_demand_backup(video_chunk)

# ======================================================================
# --- 8. 全局报告汇总与输出 ---
# ======================================================================

def generate_business_insight_report(video_chunk: list[dict], chunk_idx: int) -> str:
    """调用大模型，针对该语义聚类批次进行深度的定性商业洞察研判"""
    context_text = ""
    for idx, v in enumerate(video_chunk, 1):
        context_text += f"### 样本 #{idx}\n" + build_video_brief(v) + "\n"

    system_prompt = """
# 角色
您是一位擅长数据化洞察的商业分析师，能敏锐地从用户使用反馈和互动评论中，归纳用户的真实痛点、产品需求，进而梳理出可行商业模式。

# 任务目标
请基于我提供给您的短视频转录内容、热门评论以及交互数据，撰写一份结构化、有理有据的“用户需求与商业机会洞察报告”。

# 报告结构要求
请根据以下模块输出分析结果：
1. **核心痛点与需求挖掘**：深度剖析本批次语境中暴露的强痛点。
2. **目标群体画像描绘**：这些痛点困扰的人群具有怎样的群体特征和行为取向。
3. **商业变现路径与产品设想**：建议落地为什么形态的产品，及建议采取何种商业变现机制。
4. **决策与判断依据**：指出支持您上述推论的具体数据证据与典型高赞反馈评论（请具体指明）。
5. **合规、技术与竞争风险防范**：指明后续开发实施中可能面临的具体硬性挑战。

# 约束条件
语气保持严谨、客观，观点需紧扣所提供的数据事实。
"""
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"以下是已完成聚类的抖音短视频与反馈数据集（第 {chunk_idx} 部分）：\n\n{context_text}"}
            ],
            model=chat_model,
            temperature=0.2,
        )
        content = response.choices[0].message.content
        # 确保当 API 返回 None 时，转换为提示性字符串
        return content if content is not None else f"（警告：第 {chunk_idx} 批次大模型未返回有效内容，可能是由于安全策略或接口异常）"
    except Exception as e:
        return f"\n### 第 {chunk_idx} 批次商业洞察分析失败\n失败原因: {e}\n"

def save_and_merge_demands(all_demands: list[dict]):
    """全局合并、去重、重排，并以 .json、.csv 和 .md 三种格式输出最终的需求机会总表"""
    if not all_demands:
        print("[警告] 未收集到任何需求雷达机会数据。")
        return

    # 全局根据综合分 score 排序
    all_demands.sort(key=lambda x: safe_int(x.get("score"), 0), reverse=True)

    # 1. 写入全局汇总 JSON
    json_path = DEMAND_DIR / "demand_opportunities_consolidated.json"
    json_path.write_text(json.dumps(all_demands, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. 写入全局汇总 Markdown
    md_lines = [
        "# 全局汇总：需求雷达挖掘机会总表",
        "",
        "| 排名 | 需求簇名称 | 核心用户群体 | 商业评估总分 | 推荐软件产品形态 | 核心痛点表现 |",
        "| :---: | :--- | :--- | :---: | :--- | :--- |"
    ]
    for idx, item in enumerate(all_demands, 1):
        md_lines.append(
            f"| {idx} | {item.get('cluster_name', '未命名')} | {item.get('user_type', '通用用户')} | "
            f"**{item.get('score', 0)}** | {item.get('software_direction', '')} | {item.get('pain_point', '')[:30]}... |"
        )
    md_lines.append("\n\n## 各需求细节拆解")
    for idx, item in enumerate(all_demands, 1):
        md_lines.append(f"### {idx}. {item.get('cluster_name', '未命名')}")
        md_lines.append(f"- **目标画像**: {item.get('user_type', '')}")
        md_lines.append(f"- **核心痛点**: {item.get('pain_point', '')}")
        md_lines.append(f"- **当前折中方案**: {item.get('current_workaround', '')}")
        md_lines.append(f"- **期望省心结果**: {item.get('desired_outcome', '')}")
        md_lines.append(f"- **软件开发方向**: {item.get('software_direction', '')}")
        md_lines.append(f"- **度量细节**: 付费信号(1-10): {item.get('pay_signal',0)} | 迫切程度(1-10): {item.get('urgency',0)} | 遭遇频次(1-10): {item.get('frequency',0)} | 软件适配性(1-10): {item.get('software_fit',0)}")
        evidence_list = item.get("evidence", [])
        if evidence_list:
            md_lines.append("- **原始证据源指引**:")
            for ev in evidence_list[:3]:
                md_lines.append(f"  - *{ev.get('title','')}* : {ev.get('evidence','')[:150]}")
        md_lines.append("\n" + "-"*40)

    md_path = DEMAND_DIR / "demand_opportunities_consolidated.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 3. 写入全局汇总 CSV
    csv_path = DEMAND_DIR / "demand_opportunities_consolidated.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "cluster_name", "user_type", "score", "pain_point", 
            "current_workaround", "desired_outcome", "software_direction", 
            "pay_signal", "urgency", "frequency", "software_fit"
        ])
        for idx, item in enumerate(all_demands, 1):
            writer.writerow([
                idx,
                item.get("cluster_name", ""),
                item.get("user_type", ""),
                item.get("score", 0),
                item.get("pain_point", ""),
                item.get("current_workaround", ""),
                item.get("desired_outcome", ""),
                item.get("software_direction", ""),
                item.get("pay_signal", 0),
                item.get("urgency", 0),
                item.get("frequency", 0),
                item.get("software_fit", 0)
            ])

    print(f"\n[需求雷达] 成功合并生成最终分析结果文件:")
    print(f"   -> JSON 总表: {json_path.name}")
    print(f"   -> Markdown 总表: {md_path.name}")
    print(f"   -> CSV 总表: {csv_path.name}")

# ======================================================================
# --- 9. 主控流水线 ---
# ======================================================================

def run_analytical_pipeline(video_data: dict):
    """主控流程：执行语义聚类 -> 分包 -> 双轨分析（需求雷达+商业报告）-> 合并汇编"""
    # 1. 语义聚类与逻辑排序（默认聚为 3 类）
    video_data = cluster_and_sort_videos(video_data, n_clusters=3)

    # 2. 备份底层标记数据
    raw_output_path = OUTPUT_DIR / "final_extracted_data.json"
    raw_output_path.write_text(json.dumps(video_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[数据备份] 原始提取数据（含本地聚类标记）已写入本地文件: {raw_output_path.name}")

    # 3. 按 Token 大小进行安全拆分
    chunks = shard_videos_into_chunks(video_data, chat_model)
    total_chunks = len(chunks)
    print(f"[数据分包] 全局有效数据已被安全拆分为 {total_chunks} 个独立执行批次。")

    all_demand_list = []
    business_reports = []
    all_input_payloads = []  # 新增：用于收集所有分包内容的列表

    # 4. 双轨循环运行各批次
    for idx, chunk in enumerate(chunks, 1):
        print(f"\n=== 开始处理批次 [{idx}/{total_chunks}] ===")
        
        # 备份该分包的输入原文
        chunk_briefs = []
        for s_idx, v in enumerate(chunk, 1):  
            chunk_briefs.append(build_video_brief(v, s_idx))
        chunk_payload_text = "\n".join(chunk_briefs)
        
        # 新增：将当前分包内容附带明显的分隔标记，保存到全局列表中
        chunk_header = f"==================================================\n=== LLM INPUT DATA PART {idx}/{total_chunks} ===\n=================================================="
        all_input_payloads.append(f"{chunk_header}\n{chunk_payload_text}")

        payload_backup_path = OUTPUT_DIR / f"llm_input_data_part_{idx}.txt"
        payload_backup_path.write_text(chunk_payload_text, encoding="utf-8")

        # 轨道 A: 提取结构化需求机会
        demands = extract_structured_demands(chunk, idx)
        all_demand_list.extend(demands)

        # 轨道 B: 产出叙事性商业深度洞察报告
        report = generate_business_insight_report(chunk, idx)
        if report is None:
            report = f"（第 {idx} 批次商业洞察报告内容为空）"
        part_report_path = OUTPUT_DIR / f"business_insight_report_part_{idx}.md"
        part_report_path.write_text(report, encoding="utf-8")
        
        business_reports.append(f"# 商业机会洞察分批报告 (批次 {idx}/{total_chunks})\n\n{report}\n\n---\n\n")

    # 新增：循环结束后，将收集到的所有分包内容写入一个总的 txt 文件
    if all_input_payloads:
        consolidated_input_path = OUTPUT_DIR / "llm_input_data_all_consolidated.txt"
        consolidated_input_path.write_text("\n\n\n".join(all_input_payloads), encoding="utf-8")
        print(f"[数据备份] 全批次输入数据已合并输出至: {consolidated_input_path.name}")

    # 5. 全局汇总写入本地
    save_and_merge_demands(all_demand_list)

    if business_reports:
        consolidated_report_path = OUTPUT_DIR / "business_insight_report.md"
        consolidated_report_path.write_text("".join(business_reports), encoding="utf-8")
        print(f"[业务报告] 全批次叙事性商业报告已合并输出至: {consolidated_report_path.name}")


if __name__ == "__main__":
    print("=" * 60)
    print(" 抖音指定数据分析与转写（聚类分包雷达增强版） ".center(40, "="))
    print(f" 当前工作目录: {script_path}")
    print("=" * 60)

    cache_file = OUTPUT_DIR / "final_extracted_data.json"

    if cache_file.exists():
        print(f"[缓存提示] 检测到已存在历史解析文件 {cache_file.name}。")
        print("   -> 正在跳过文件解析与 ASR 阶段，直接载入本地数据重新执行高维分析...")
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                video_data = json.load(f)
            run_analytical_pipeline(video_data)
        except Exception as e:
            print(f"[错误] 加载本地缓存数据失败: {e}，将重新执行完整解析流程。")
            cache_file = None

    if not cache_file or not cache_file.exists():
        video_data = parse_and_filter_local_files()

        if video_data:
            # 运行语音转写
            process_audio_transcription(video_data)
            # 运行语义聚类与双轨汇总
            run_analytical_pipeline(video_data)
        else:
            print("未筛选到任何符合条件（时间/赞数）的数据，请确认本地 JSONL 内容并按需降低过滤阀门配置。")

    print("\n" + "=" * 60)
    print(" 任务处理完成 ".center(52, "="))
    print("=" * 60)