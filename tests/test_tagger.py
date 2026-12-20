import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.tagger import (
    build_prompt,
    call_lm_studio,
    generate_scene_plan,
    parse_plan_lines,
    tag_all_cuts,
)


def make_dummy_cuts():
    return [
        {
            "cut_id": "0001",
            "scene_index": 0,
            "plain_text": "最初は演技だよ。",
            "char_count": 8,
            "speaker": "ref41_01",
            "style_hint": "",
            "acting_notes": [],
        },
        {
            "cut_id": "0002",
            "scene_index": 0,
            "plain_text": "でも、今は本当かも。",
            "char_count": 10,
            "speaker": "ref41_01",
            "style_hint": "人間指定のスタイル",
            "acting_notes": [],
        },
        {
            "cut_id": "0003",
            "scene_index": 0,
            "plain_text": "なんちゃって！",
            "char_count": 7,
            "speaker": "ref41_01",
            "style_hint": "",
            "acting_notes": [],
        },
    ]


def test_sse_streaming_collects_content_and_strips_think():
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"思考中..."}}]}'.encode("utf-8"),
        'data: {"choices":[{"delta":{"content":"<think>内心の思考</think>{\\"tagged_text\\": "}}]}'.encode("utf-8"),
        'data: {"choices":[{"delta":{"content":"\\"[calm]…喘ぎ声？\\"}"}}]}'.encode("utf-8"),
        b"data: [DONE]",
    ]
    mock_resp = MagicMock()
    mock_resp.iter_lines.return_value = sse_lines
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_resp

    with patch("scripts.tagger.requests.post", return_value=mock_cm) as mp:
        out = call_lm_studio([{"role": "user", "content": "hi"}], idle_timeout=60)
        assert out == '{"tagged_text": "[calm]…喘ぎ声？"}'
        assert mp.call_args.kwargs["stream"] is True
        assert mp.call_args.kwargs["timeout"] == (15, 60)
        assert mock_resp.iter_lines.call_args.kwargs["decode_unicode"] is False


def test_pass1_recovers_missing_cut_and_preserves_explicit_style():
    cuts = make_dummy_cuts()
    # 1回目: 0002 が抜けている
    reply_1 = (
        "SUMMARY: 冗談から本音になり、最後にごまかす流れ。\n"
        "0001 | 序盤・余裕を見せてからかう | 軽い冗談口調\n"
        "0003 | 終盤・照れ隠しでおどける | 明るくごまかす\n"
    )
    # 2回目（不足分補完リトライ）: 0002 を返却
    reply_2 = "0002 | 中盤・本音が漏れて声が震える | AI案のスタイル\n"

    with patch("scripts.tagger.call_lm_studio", side_effect=[reply_1, reply_2]) as mc:
        plan = generate_scene_plan(cuts, max_retries=3)

    assert mc.call_count == 2
    assert plan["plan_complete"] is True
    assert "冗談から本音" in plan["overall_summary"]
    assert plan["cuts"]["0001"]["scene_emotion"] == "序盤・余裕を見せてからかう"
    assert plan["cuts"]["0002"]["scene_emotion"] == "中盤・本音が漏れて声が震える"
    # 人間指定のスタイルが優先保護されること
    assert plan["cuts"]["0002"]["style_caption"] == "人間指定のスタイル"
    assert plan["cuts"]["0003"]["scene_emotion"] == "終盤・照れ隠しでおどける"


def test_pass2_prompt_passes_prev_tagged_text_and_no_8_limit():
    cuts = make_dummy_cuts()
    prev_with_tag = dict(cuts[0])
    prev_with_tag["tagged_text"] = "[playful, teasing]最初は演技だよ。"
    plan = {
        "overall_summary": "全体の流れテスト",
        "cuts": {
            "0002": {"scene_emotion": "中盤の本音", "style_caption": "切ない小声"}
        },
    }
    msgs = build_prompt(
        cut=cuts[1],
        cut_index=1,
        total_cuts=3,
        prev_cuts=[prev_with_tag],
        next_cut=cuts[2],
        scene_plan=plan,
    )
    sys_content = msgs[0]["content"]
    user_content = msgs[1]["content"]
    # 8分類フィルタではなく全ジャンル語彙が含まれていること
    assert "narrative" in sys_content
    assert "gentle" in sys_content
    assert "soft" in sys_content
    assert "whimper" in sys_content
    assert "グラデーション遷移" in sys_content
    assert "サンプルのタグに引っ張られないこと" in sys_content
    # 直前カットに実際に付けたタグ付き結果が渡されていること
    assert "[playful, teasing]最初は演技だよ。" in user_content
    assert "全 3 カット中の 2 番目" in user_content
    assert "なんちゃって！" in user_content


def test_pass2_inherits_prev_tag_and_rejects_leakage(tmp_path: Path):
    cuts = make_dummy_cuts()
    cuts_path = tmp_path / "cuts.json"
    out_path = tmp_path / "tagged.json"
    cuts_path.write_text(json.dumps(cuts[:2], ensure_ascii=False), encoding="utf-8")

    plan_reply = (
        "SUMMARY: テストの流れ\n"
        "0001 | 導入・冗談 | 普通に\n"
        "0002 | 本音・小声 | 小声で\n"
    )
    ok_1 = json.dumps({"style_caption": "普通に", "tagged_text": "[casual, conversational]最初は演技だよ。"}, ensure_ascii=False)
    bad_2_leak = json.dumps({"style_caption": "小声で", "tagged_text": "[tender, breathy]最初は演技だよ。でも、今は本当かも。"}, ensure_ascii=False)
    ok_2 = json.dumps({"style_caption": "小声で", "tagged_text": "<soft>[tender, breathy]でも、今は本当かも。</soft>"}, ensure_ascii=False)

    with patch("scripts.tagger.call_lm_studio", side_effect=[plan_reply, ok_1, bad_2_leak, ok_2]) as mc:
        res = tag_all_cuts(cuts_path, out_path, max_retries=3, resume=False)

    # Pass 2 の2カット目(3回目・4回目の呼び出し)のプロンプトに 1カット目の付与済みタグが入っているか確認
    cut2_prompt = mc.call_args_list[2].args[0][1]["content"]
    assert "[casual, conversational]最初は演技だよ。" in cut2_prompt

    assert len(res) == 2
    assert res[1]["tag_status"] == "ok"
    assert res[1]["tag_attempts"] == 2
    assert res[1]["scene_emotion"] == "本音・小声"
    assert (tmp_path / "scene_plan.json").exists()

def test_pass1_four_column_bodily_reaction():
    cuts = make_dummy_cuts()[:2]
    reply = (
        "SUMMARY: 強がりから息が乱れて本音が漏れる流れ。\n"
        "0001 | 強気にからかう | 少し呼吸が浅く緊張している | 挑発的で近い距離感\n"
        "0002 | 本音が漏れる | 声が震え息切れが混じる | 小声で切なく\n"
    )
    with patch("scripts.tagger.call_lm_studio", return_value=reply):
        plan = generate_scene_plan(cuts, max_retries=1)
    assert plan["plan_complete"] is True
    assert "少し呼吸が浅く緊張している" in plan["cuts"]["0001"]["scene_emotion"]
    assert "声が震え息切れが混じる" in plan["cuts"]["0002"]["scene_emotion"]