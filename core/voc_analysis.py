"""Extract auditable topic mentions from review snapshots, without inferring sentiment."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import combinations
from typing import Any

from core.env import LocalIsolatedEnv
from core.schemas import EvidenceRecord

TOPICS = {
    "续航": "续航|掉电|耗电|电量|待机|费电|省电|补电|电池不耐用",
    "发热": "发热|发烫|烫手|温控|过热|热得快",
    "流畅度": "掉帧|卡顿|卡死|流畅|稳帧|降帧|会卡|闪退",
    "屏幕": "屏幕|护眼|伤眼|频闪|刺眼|亮度|眼干",
    "影像": "拍照|相机|影像|夜景|像素|自拍|录像",
    "手感": "厚重|轻薄|手感|坠手|太重|硌手|握持",
    "充电": "快充|充电|充得慢|充得快",
    "系统升级": "升级|更新后|内测版|OTA",
    "信号": "信号|断流|断连|断网|掉线",
    "防水": "防水|进水",
    "价格": "性价比|降价|太贵|划算|价格|便宜",
    "音质": "音质|扬声器|外放|听筒",
}
ISSUES = {
    "续航下降": r"续航(?:严重|明显|非常|太|很|不太|不是太)?(?:下滑|下降|倒退|崩了|差|不行|拉胯|短)|掉电(?:很|太|非常)?快|电池不耐用",
    "发热烫手": r"烫手|发热(?:严重|明显)|发烫严重|热得快",
    "卡顿掉帧": r"卡顿|掉帧|卡死|闪退",
    "屏幕不适": r"伤眼|刺眼|眼干|辣眼睛",
    "信号不稳": r"断流|断连|掉线|信号(?:很|太)?差",
    "机身偏重": r"太重|太厚|坠手|硌手",
}
ISSUE_PATTERNS = {name: re.compile(pattern) for name, pattern in ISSUES.items()}


def _issue_hit(pattern: re.Pattern[str], line: str) -> bool:
    for hit in pattern.finditer(line):
        prefix = line[max(0, hit.start() - 8) : hit.start()]
        if not re.search(
            r"(?:不|没|无|未|避免|解决|改善|缓解|告别|修复)[^，。！？、；]{0,6}$",
            prefix,
        ) and not re.search(r"没有|并未|不存在|[?？]", line[hit.end() : hit.end() + 8]):
            return True
    return False


PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in TOPICS.items()}
LIKES = re.compile(
    r"(?:点赞|获赞|赞)\s*[:：]?\s*(\d+)(?![\d.万千kK])|(?<![\d.:：,，])(\d+)\s*个?赞"
)
EXPERIENCE = re.compile(
    "我|用着|用了|使用|到手|感觉|体验|太|很|严重|明显|不错|一般|不行|好差|不耐|烫手|下滑|拉胯|失望|给力|喜欢|满意|难受|受不了|经常|容易|不推荐|真香|崩了|难用|好用|还行|没有|不发热"
)


def _samples(raw: str) -> Iterator[tuple[str, int | None]]:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines or re.search(
        "评测室|深度评测|体验评测|全面解析|报价_图片_参数", lines[0]
    ):
        return
    if (
        len(lines) > 2
        and lines[0] == lines[1]
        and len(lines[0]) > 12
        and not lines[0].startswith("[author:")
    ):
        lines = lines[2:]
    # ZOL groups pros and cons before a single publication timestamp.
    grouped = any(line.startswith("发表于：") for line in lines)
    pending: list[str] = []
    for line in lines:
        if grouped and line.startswith("发表于："):
            if pending:
                yield "\n".join(pending), _likes(line)
                pending.clear()
            continue
        author = re.match(r"^\[author:[^\]]+\]\s*", line)
        if author:
            line = line[author.end() :].strip()
        if not author and re.search(
            "用户反馈|用户反映|修复.{0,16}问题|建议用户|部分游戏场景|新闻资讯|网传|评测室|深度体验将",
            line,
        ):
            continue
        if not line or line.startswith(("#", "http", "【", "产品库", "登录")):
            continue
        if not (
            author
            or line.startswith(("优点：", "缺点："))
            or (
                len(line) >= 4
                and (
                    EXPERIENCE.search(line)
                    or any(p.search(line) for p in ISSUE_PATTERNS.values())
                )
                and any(p.search(line) for p in PATTERNS.values())
            )
        ):
            continue
        if grouped:
            pending.append(line)
        else:
            yield line, _likes(line)


def _likes(text: str) -> int | None:
    match = LIKES.search(text)
    if match and len(match[1] or match[2]) <= 9:
        return int(match[1] or match[2])
    return None


def analyze_voc(
    env: LocalIsolatedEnv, records: Iterable[EvidenceRecord]
) -> dict[str, Any]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:
        if (
            rec.source_type not in {"ecommerce_review", "community_post"}
            or rec.capture_status == "failed"
        ):
            continue
        try:
            raw = env.read_text(rec.plain_text_path)
        except FileNotFoundError:
            continue
        for text, likes in _samples(raw):
            key = re.sub(r"[\W_]+", "", LIKES.sub("", text).casefold())
            identity = (rec.sku_name.casefold(), key)
            previous = unique.get(identity)
            if not key or (
                previous
                and (
                    likes is None
                    or (previous["likes"] is not None and previous["likes"] >= likes)
                )
            ):
                continue
            unique[identity] = dict(
                text=text, likes=likes, sku=rec.sku_name, source=rec.evidence_id
            )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    problems: dict[str, list[dict[str, Any]]] = defaultdict(list)
    phrases: Counter[str] = Counter()
    pairs: Counter[tuple[str, ...]] = Counter()
    for sample in unique.values():
        topics = []
        for name, pattern in PATTERNS.items():
            words = sorted(set(pattern.findall(sample["text"])))
            if words:
                phrases.update(words)
                topics.append(name)
                groups[name].append(sample)
        for issue, regex in ISSUE_PATTERNS.items():
            if any(_issue_hit(regex, line) for line in sample["text"].splitlines()):
                problems[issue].append(sample)
        pairs.update(combinations(topics, 2))

    rows: list[dict[str, Any]] = []
    repeated = sorted(
        ((k, len(v)) for k, v in problems.items() if len(v) >= 2),
        key=lambda item: -item[1],
    )[:3]
    quotes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, samples in sorted(groups.items(), key=lambda item: -len(item[1]))[:6]:
        counts = [s["likes"] for s in samples if s["likes"] is not None]
        rows.append(
            dict(
                topic=name,
                count=len(samples),
                rated=len(counts),
                likes=sum(counts) if counts else None,
            )
        )
    selections = [(k, problems[k]) for k, _ in repeated[:2]] + [
        (r["topic"], groups[r["topic"]]) for r in rows
    ]
    for name, samples in selections:
        if len(quotes) >= 3:
            continue
        for s in sorted(
            samples,
            key=lambda x: (x["likes"] or 0, min(len(x["text"]), 100)),
            reverse=True,
        ):
            if s["text"] in seen:
                continue
            seen.add(s["text"])
            if name in ISSUE_PATTERNS:
                pattern = ISSUE_PATTERNS[name]
                line = next(
                    line for line in s["text"].splitlines() if _issue_hit(pattern, line)
                )
            else:
                pattern = PATTERNS[name]
                line = next(
                    line for line in s["text"].splitlines() if pattern.search(line)
                )
            hit = next(pattern.finditer(line))
            start = max(0, hit.start() - 45)
            quotes.append(
                dict(
                    s,
                    topic=name,
                    text=line[start : start + 110],
                    before=start > 0,
                    after=start + 110 < len(line),
                )
            )
            break
    summary = "暂无可识别的口碑主题，需补充评论原文。"
    if rows:
        summary = (
            f"去重后 {len(unique)} 条样本中，"
            + "、".join(f"{r['count']} 条提到{r['topic']}" for r in rows[:3])
            + "。"
        )
        for (a, b), count in pairs.most_common(1):
            if count >= 2:
                summary += f"其中 {count} 条同时提到{a}和{b}。"
    if repeated:
        summary += (
            " 重复出现的问题线索包括"
            + "、".join(f"{k}（{n} 条）" for k, n in repeated)
            + "。"
        )
    return dict(
        issues=repeated,
        total=len(unique),
        rows=rows,
        words=phrases.most_common(16),
        quotes=quotes,
        summary=summary,
    )
