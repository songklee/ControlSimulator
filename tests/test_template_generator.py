"""학생용 템플릿 생성기(template_generator.html)와 함께 내려가는 채점 가이드 확인."""
import importlib.util
import os
import re
import shutil
import subprocess
import zipfile

import pytest

import conftest as c

GENERATOR = os.path.join(c.PROJECT_DIR, "template_generator.html")
EMBED = os.path.join(c.PROJECT_DIR, "tools", "embed_grading_guide.py")


def _load_embed():
    spec = importlib.util.spec_from_file_location("embed_grading_guide", EMBED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_embedded_guide_matches_scoring_code():
    """가이드 점수표가 csim/engine.py 의 실제 채점과 같은지 (기준을 고치고 가이드를 안 고치면 실패)."""
    embed = _load_embed()
    html = open(GENERATOR, encoding="utf-8").read()
    block = embed.render_block(embed.build_guide_source())
    assert block in html, "채점 가이드가 최신이 아닙니다. python tools/embed_grading_guide.py 를 실행하세요."


def test_guide_covers_every_scenario_and_verdict():
    embed = _load_embed()
    text = embed.build_guide_source()
    for word in ("S1", "S2", "S3", "35점", "30점", "PASS", "WARN", "FAIL", "TIMEOUT", "ERROR", "±20 N", "65°", "1.2 m"):
        assert word in text, word


@pytest.mark.skipif(shutil.which("node") is None, reason="node 가 없어 생성기 스크립트를 실행하지 못함")
def test_zip_contains_personalized_guide(tmp_path):
    js = tmp_path / "t.js"
    out_zip = tmp_path / "out.zip"
    js.write_text(
        "const fs=require('fs');\n"
        "const src=fs.readFileSync(process.argv[2],'utf8');\n"
        "const m=src.match(/<script>([\\s\\S]*?)<\\/script>/);\n"
        "const mod={exports:{}};\n"
        "new Function('module','document','window',m[1])(mod,undefined,undefined);\n"
        "const g=mod.exports;\n"
        "const p=g.personalizedParamsForStudent('20261001');\n"
        "const f=g.generateTemplates('20261001','홍길동',p);\n"
        "fs.writeFileSync(process.argv[3],Buffer.from(g.buildZip([f.ss,f.rl,f.freq,f.guide])));\n",
        encoding="utf-8",
    )
    subprocess.run(["node", str(js), GENERATOR, str(out_zip)], check=True, timeout=60)
    with zipfile.ZipFile(out_zip) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert len(names) == 4
        guide_name = [n for n in names if n.endswith(".html")]
        assert len(guide_name) == 1
        guide = z.read(guide_name[0]).decode("utf-8")
    assert "20261001" in guide and "홍길동" in guide
    assert not re.findall(r"\{\{.*?\}\}", guide), "채우지 못한 자리표시자가 남아 있습니다"


def test_notice_section_only_appears_when_filled(tmp_path, monkeypatch):
    import json

    embed = _load_embed()
    notice = tmp_path / "notice.json"
    monkeypatch.setattr(embed, "NOTICE_SRC", str(notice))

    notice.write_text(json.dumps({"_설명": "x", "제출 마감": "", "문의처": ""}, ensure_ascii=False), encoding="utf-8")
    assert "교수자 공지" not in embed.build_guide_source()

    notice.write_text(json.dumps({"제출 마감": "12월 31일 <b>23:59</b>", "문의처": ""}, ensure_ascii=False), encoding="utf-8")
    text = embed.build_guide_source()
    assert "교수자 공지" in text and "12월 31일" in text
    assert "<b>23:59</b>" not in text  # 입력값은 HTML로 해석되지 않게 이스케이프
    assert "문의처" not in text
