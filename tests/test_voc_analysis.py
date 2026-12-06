from unittest.mock import Mock

from core.schemas import EvidenceRecord
from core.voc_analysis import analyze_voc


def record(sid: str) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=sid,
        source_type="community_post",
        sku_name="Test Phone",
        original_url="https://example.org/",
        captured_at="2026-12-06",
        sha256="1" * 64,
        plain_text_path=sid,
        snapshot_html_path=sid + ".html",
        sensitivity="public",
    )


def test_mentions_deduplicate_and_preserve_original_evidence() -> None:
    env = Mock()
    env.read_text.side_effect = [
        "优点：屏幕很好，屏幕很亮\n缺点：刷视频经常卡顿\n发表于：01月05日 03:59 赞 评论",
        "优点：屏幕很好，屏幕很亮\n缺点：刷视频经常卡顿\n发表于：01月05日 03:59 12赞 评论",
        "[author:a] 游戏卡顿，屏幕有点刺眼\n[author:b] 屏幕流畅，没有卡顿",
    ]
    result = analyze_voc(env, [record("a"), record("b"), record("c")])
    assert result["total"] == 3
    assert result["issues"] == [("卡顿掉帧", 2)]
    assert dict(result["words"])["屏幕"] == 3
    assert result["rows"][0] == dict(topic="流畅度", count=3, rated=1, likes=12)
    assert result["quotes"][0]["source"] == "b"
    assert result["quotes"][0]["text"] == "缺点：刷视频经常卡顿"
    assert "3 条同时提到" in result["summary"]


def test_unrated_and_zero_are_distinct() -> None:
    env = Mock()
    env.read_text.return_value = "缺点：发热严重\n发表于：01月05日 03:59 赞 评论\n优点：屏幕很好\n发表于：07:13 0赞 评论"
    data = analyze_voc(env, [record("a")])
    assert [r["likes"] for r in data["rows"]] == [None, 0]
    assert not data["issues"]


def test_no_fake_reviews_from_missing_pages_or_specs() -> None:
    env = Mock()
    env.read_text.side_effect = [
        FileNotFoundError(),
        "登录\n全部分类\n手机报价\n屏幕尺寸",
    ]
    result = analyze_voc(
        env,
        [
            record("a").model_copy(update={"source_type": "official_spec"}),
            record("b").model_copy(update={"capture_status": "failed"}),
            record("c"),
            record("d"),
        ],
    )
    assert env.read_text.call_count == 2
    assert result["total"] == 0
    assert not result["rows"] and not result["quotes"] and not result["words"]
