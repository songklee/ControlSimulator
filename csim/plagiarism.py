"""배포 템플릿을 제외한 학생 수정 영역의 복사·유사도 검사 (정적 분석만, 코드 실행 없음)."""
import ast
import csv
import difflib
import os
import re

from .adapter import parse_student_meta_from_filename
from .engine import PROJECT_DIR
from .plant import compute_plant_token, normalize_student_id
from .reporting import safe_csv_row


class PlagiarismAnalyzer:
    """배포 템플릿을 제외한 학생 수정 영역과 설계 파라미터를 비교하여 복사 의심 쌍 탐지"""

    TEMPLATE_FILES = {
        "freq_domain": "template_bode.py",
        "root_locus": "template_rootlocus.py",
        "state_space": "template_ss.py",
    }

    CATEGORY_LABELS = {
        "freq_domain": "주파수응답",
        "root_locus": "근궤적",
        "state_space": "상태공간",
        "custom": "사용자정의",
    }

    PARAM_KEYS = {
        "freq_domain": (
            "phi_max_theta_deg", "w_m_theta", "K_dc_theta",
            "phi_max_x_deg", "w_m_x", "K_dc_x",
        ),
        "root_locus": (
            "z_theta", "p_theta", "K_theta",
            "z_x", "p_x", "K_x",
        ),
    }

    def __init__(self, template_dir=None):
        self.template_dir = template_dir or PROJECT_DIR
        self.templates = self._load_templates()

    def _load_templates(self):
        loaded = {}
        for cat, fname in self.TEMPLATE_FILES.items():
            fpath = os.path.join(self.template_dir, fname)
            if os.path.isfile(fpath):
                with open(fpath, "r", encoding="utf-8-sig", errors="replace") as f:
                    loaded[cat] = self._strip_id_lines(f.read().splitlines())
            else:
                loaded[cat] = []
        return loaded

    @staticmethod
    def _strip_id_lines(lines):
        return [
            ln for ln in lines
            if not (ln.strip().startswith("STUDENT_ID") or ln.strip().startswith("STUDENT_NAME"))
        ]

    @staticmethod
    def _normalize_ws_lines(lines):
        return [re.sub(r"\s+", " ", ln.strip()) for ln in lines]

    @staticmethod
    def classify_file(text, filename):
        if "FrequencyDesignParams" in text or "freq_domain" in filename.lower():
            return "freq_domain"
        if "RootLocusDesignParams" in text or "root_locus" in filename.lower():
            return "root_locus"
        if "StateSpaceDesignParams" in text or "state_space" in filename.lower():
            return "state_space"
        return "custom"

    @staticmethod
    def _eval_ast_value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp):
            val = PlagiarismAnalyzer._eval_ast_value(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
        if isinstance(node, ast.BinOp):
            left = PlagiarismAnalyzer._eval_ast_value(node.left)
            right = PlagiarismAnalyzer._eval_ast_value(node.right)
            # 숫자 연산만 허용 ([0] * 10**9 같은 식으로 메모리를 소진시키지 못하게 함)
            if not all(isinstance(v, (int, float, complex)) for v in (left, right)):
                raise ValueError("Unsupported operand")
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        if isinstance(node, (ast.List, ast.Tuple)):
            return [PlagiarismAnalyzer._eval_ast_value(elt) for elt in node.elts]
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "array" and node.args:
                return PlagiarismAnalyzer._eval_ast_value(node.args[0])
        raise ValueError("Unsupported AST node")

    @classmethod
    def _parse_expr_text(cls, expr_str):
        cleaned = expr_str.split("#")[0].strip().rstrip(",")
        if not cleaned or cleaned == "None":
            return None
        try:
            tree = ast.parse(cleaned, mode="eval")
            return cls._eval_ast_value(tree.body)
        except Exception:
            return None

    @classmethod
    def _extract_params(cls, text, category):
        params = {}
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    name = node.targets[0].id
                    try:
                        params[name] = cls._eval_ast_value(node.value)
                    except Exception:
                        pass
        except SyntaxError:
            pass

        if category in cls.PARAM_KEYS:
            for key in cls.PARAM_KEYS[category]:
                if key not in params:
                    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*(.+)$", text, re.MULTILINE)
                    if m:
                        params[key] = cls._parse_expr_text(m.group(1))
        elif category == "state_space":
            if "desired_poles" not in params:
                m = re.search(r"desired_poles\s*=\s*(\[[^\]]*\])", text, re.DOTALL)
                if m:
                    params["desired_poles"] = cls._parse_expr_text(m.group(1))
            for mat_name in ("A", "B"):
                if mat_name not in params:
                    m = re.search(
                        rf"^\s*{mat_name}\s*=\s*np\.array\s*\(\s*(\[[\s\S]*?\])\s*(?:,\s*dtype\s*=\s*\w+)?\s*\)",
                        text,
                        re.MULTILINE,
                    )
                    if m:
                        params[mat_name] = cls._parse_expr_text(m.group(1))

        return params

    @classmethod
    def _values_close(cls, v1, v2):
        if v1 is None or v2 is None:
            return False
        if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)):
            if len(v1) != len(v2):
                return False
            return all(cls._values_close(x, y) for x, y in zip(v1, v2))
        if isinstance(v1, (int, float, complex)) and isinstance(v2, (int, float, complex)):
            if isinstance(v1, bool) or isinstance(v2, bool):
                return v1 == v2
            c1, c2 = complex(v1), complex(v2)
            return abs(c1 - c2) <= 1e-6 * max(1.0, abs(c1), abs(c2))
        return v1 == v2

    @classmethod
    def _count_pole_matches(cls, poles1, poles2):
        if not isinstance(poles1, (list, tuple)) or not isinstance(poles2, (list, tuple)):
            return 0, 4
        valid1 = [p for p in poles1 if isinstance(p, (int, float, complex)) and not isinstance(p, bool)]
        valid2 = [p for p in poles2 if isinstance(p, (int, float, complex)) and not isinstance(p, bool)]
        if not valid1 or not valid2:
            return 0, max(len(poles1), len(poles2), 4)
        used = set()
        matches = 0
        for p1 in valid1:
            for idx, p2 in enumerate(valid2):
                if idx not in used and cls._values_close(p1, p2):
                    used.add(idx)
                    matches += 1
                    break
        total = max(len(valid1), len(valid2))
        return matches, total

    @staticmethod
    def _is_nonzero_matrix(mat):
        if not isinstance(mat, (list, tuple)):
            return False
        for row in mat:
            if isinstance(row, (list, tuple)):
                for val in row:
                    if isinstance(val, (int, float, complex)) and not isinstance(val, bool) and abs(val) > 1e-12:
                        return True
        return False

    @classmethod
    def _compare_params(cls, category, p1, p2, personalized_pair=False, diff_student=False):
        ab_note = ""
        illegal_ab = False
        if category in cls.PARAM_KEYS:
            keys = cls.PARAM_KEYS[category]
            matches = sum(1 for k in keys if cls._values_close(p1.get(k), p2.get(k)))
            return matches, len(keys), ab_note, illegal_ab

        if category == "state_space":
            matches, total = cls._count_pole_matches(p1.get("desired_poles"), p2.get("desired_poles"))
            a_same = cls._values_close(p1.get("A"), p2.get("A"))
            b_same = cls._values_close(p1.get("B"), p2.get("B"))
            if a_same and b_same:
                if personalized_pair and diff_student and cls._is_nonzero_matrix(p1.get("A")) and cls._is_nonzero_matrix(p1.get("B")):
                    ab_note = "개인화 A·B 행렬 불법 일치(타 학번 모델 복사)"
                    illegal_ab = True
                else:
                    ab_note = "A·B 수치 동일(표준정답)"
            return matches, total, ab_note, illegal_ab

        return 0, 0, ab_note, illegal_ab

    def _prepare_record(self, fpath, root_folder):
        fname = os.path.basename(fpath)
        rel_path = os.path.relpath(fpath, root_folder) if root_folder else fname
        with open(fpath, "r", encoding="utf-8-sig", errors="replace") as f:
            text = f.read()

        try:
            ast.parse(text)
        except SyntaxError as e:
            return None, {
                "filename": fname,
                "rel_path": rel_path,
                "filepath": fpath,
                "reason": f"SyntaxError: {e.msg} (line {e.lineno})",
            }

        lines_no_id = self._strip_id_lines(text.splitlines())
        ws_lines = self._normalize_ws_lines(lines_no_id)
        category = self.classify_file(text, fname)
        tmpl = self.templates.get(category, [])

        if tmpl:
            edit_lines = [
                ln[2:] for ln in difflib.ndiff(tmpl, lines_no_id) if ln.startswith("+ ")
            ]
            edit_ws_lines = [re.sub(r"\s+", " ", ln.strip()) for ln in edit_lines if ln.strip()]
        else:
            edit_ws_lines = [ln for ln in ws_lines if ln]

        sid = ""
        sname = ""
        m_id = re.search(r'^\s*STUDENT_ID\s*=\s*["\']([^"\']*)["\']', text, re.MULTILINE)
        m_nm = re.search(r'^\s*STUDENT_NAME\s*=\s*["\']([^"\']*)["\']', text, re.MULTILINE)
        if m_id:
            sid = m_id.group(1).strip()
        if m_nm:
            sname = m_nm.group(1).strip()
        parsed_id, parsed_name = parse_student_meta_from_filename(fname)
        sid = sid or parsed_id or "미기재"
        sname = sname or parsed_name

        m_tok = re.search(r'^\s*PLANT_TOKEN\s*=\s*["\']([^"\']*)["\']', text, re.MULTILINE)
        plant_token = m_tok.group(1).strip().upper() if m_tok else ""
        target_sid = normalize_student_id(parsed_id) or normalize_student_id(sid)
        expected_token = compute_plant_token(target_sid)

        return {
            "filename": fname,
            "rel_path": rel_path,
            "filepath": fpath,
            "student_id": sid,
            "student_name": sname,
            "filename_student_id": parsed_id,
            "target_sid": target_sid,
            "plant_token": plant_token,
            "expected_token": expected_token,
            "category": category,
            "lines_no_id": lines_no_id,
            "ws_lines": ws_lines,
            "edit_ws_lines": edit_ws_lines,
            "params": self._extract_params(text, category),
            "mtime": os.path.getmtime(fpath),
        }, None

    def analyze_files(self, filepaths, root_folder=""):
        """파일 목록에서 동일 카테고리 쌍을 전수 비교하여 유사도/복사 판정 리스트 반환"""
        prepared = []
        syntax_errors = []
        for fpath in filepaths:
            item, err = self._prepare_record(fpath, root_folder)
            if err is not None:
                syntax_errors.append(err)
            else:
                prepared.append(item)

        pairs = []
        for i in range(len(prepared)):
            for j in range(i + 1, len(prepared)):
                a = prepared[i]
                b = prepared[j]
                if a["category"] != b["category"]:
                    continue

                cat = a["category"]
                exact_body = (a["lines_no_id"] == b["lines_no_id"])
                ws_norm_body = (a["ws_lines"] == b["ws_lines"])
                edit_sim = difflib.SequenceMatcher(None, a["edit_ws_lines"], b["edit_ws_lines"]).ratio()
                a_sid = a.get("target_sid", "")
                b_sid = b.get("target_sid", "")
                diff_student = bool(a_sid and b_sid and a_sid != b_sid)
                tok_a = a.get("plant_token", "")
                tok_b = b.get("plant_token", "")
                exp_a = a.get("expected_token", "")
                exp_b = b.get("expected_token", "")
                personalized_pair = bool(tok_a or tok_b)
                token_stolen = diff_student and (
                    (tok_a and tok_b and tok_a == tok_b)
                    or (tok_a and exp_b and tok_a == exp_b)
                    or (tok_b and exp_a and tok_b == exp_a)
                )

                param_matches, param_total, ab_note, illegal_ab = self._compare_params(
                    cat, a["params"], b["params"],
                    personalized_pair=personalized_pair, diff_student=diff_student,
                )
                param_ratio = (param_matches / param_total) if param_total > 0 else 0.0

                if exact_body or ws_norm_body or token_stolen or illegal_ab or (param_total > 0 and param_matches == param_total):
                    severity = 3
                    verdict = "복사 확정(100%)"
                elif param_ratio >= 0.75 or edit_sim >= 0.75:
                    severity = 2
                    verdict = "복사 의심(높음)"
                elif param_ratio >= 0.50 or edit_sim >= 0.50:
                    severity = 1
                    verdict = "부분 유사(참고)"
                else:
                    severity = 0
                    verdict = "독립 작성"

                dt_mtime = abs(a["mtime"] - b["mtime"])
                if dt_mtime < 5.0:
                    origin_hint = "파일시각 동일(LMS 제출시각 확인 필요)"
                else:
                    earlier = a["filename"] if a["mtime"] < b["mtime"] else b["filename"]
                    origin_hint = f"참고(로컬 선행): {earlier}"

                notes = []
                if token_stolen:
                    notes.append("발급 토큰 일치(타 학번 개인화 템플릿 복사)")
                if exact_body:
                    notes.append("학번/성명 제외 100% 바이트 일치")
                elif ws_norm_body:
                    notes.append("학번/성명 제외 공백정규화 100% 일치")
                if param_total > 0:
                    notes.append(f"핵심 파라미터 {param_matches}/{param_total} 일치")
                if ab_note:
                    notes.append(ab_note)

                pairs.append({
                    "severity": severity,
                    "verdict": verdict,
                    "category": cat,
                    "category_label": self.CATEGORY_LABELS.get(cat, cat),
                    "file_a": a["filename"],
                    "rel_a": a["rel_path"],
                    "student_a": f"{a['student_id']} {a['student_name']}",
                    "file_b": b["filename"],
                    "rel_b": b["rel_path"],
                    "student_b": f"{b['student_id']} {b['student_name']}",
                    "exact_body": exact_body,
                    "ws_norm_body": ws_norm_body,
                    "edit_sim": round(edit_sim * 100.0, 1),
                    "param_matches": param_matches,
                    "param_total": param_total,
                    "param_str": f"{param_matches}/{param_total}" if param_total > 0 else "-",
                    "origin_hint": origin_hint,
                    "remarks": ", ".join(notes) if notes else "특이사항 없음",
                    "item_a": a,
                    "item_b": b,
                })

        pairs.sort(key=lambda p: (-p["severity"], -p["edit_sim"], -p["param_matches"], p["file_a"], p["file_b"]))
        return pairs, syntax_errors

    def build_pair_diff_text(self, pair):
        a = pair["item_a"]
        b = pair["item_b"]
        cat = pair["category"]
        lines = [
            "=" * 78,
            f" [{pair['verdict']}] {pair['category_label']} 비교 상세 리포트",
            "=" * 78,
            f" • 파일 A   : {a['rel_path']} ({pair['student_a']})",
            f" • 파일 B   : {b['rel_path']} ({pair['student_b']})",
            f" • 본문 일치: {'예 (100% 동일)' if pair['exact_body'] else ('예 (공백 무시 동일)' if pair['ws_norm_body'] else '아니오')}",
            f" • 수정부 유사도: {pair['edit_sim']:.1f}% | 핵심 파라미터 일치: {pair['param_str']}",
        ]
        if a.get("plant_token") or b.get("plant_token"):
            tok_a = a.get("plant_token") or "-"
            tok_b = b.get("plant_token") or "-"
            tok_mark = "일치 (주의)" if (tok_a != "-" and tok_a == tok_b) else "다름"
            lines.append(f" • PLANT_TOKEN: A={tok_a} | B={tok_b} ({tok_mark})")
        lines += [
            f" • 원본 참고: {pair['origin_hint']}",
            f" • 판정 비고: {pair['remarks']}",
            "-" * 78,
            " [설계 파라미터 대조표]",
        ]

        if cat in self.PARAM_KEYS:
            for key in self.PARAM_KEYS[cat]:
                va = a["params"].get(key)
                vb = b["params"].get(key)
                same_mark = "==" if self._values_close(va, vb) else "!="
                lines.append(f"   {key:<18}: A={va!r:<18} {same_mark}  B={vb!r}")
        elif cat == "state_space":
            lines.append(f"   desired_poles A: {a['params'].get('desired_poles')!r}")
            lines.append(f"   desired_poles B: {b['params'].get('desired_poles')!r}")
            lines.append(f"   A 행렬 일치: {self._values_close(a['params'].get('A'), b['params'].get('A'))} | B 행렬 일치: {self._values_close(a['params'].get('B'), b['params'].get('B'))}")

        lines.append("-" * 78)
        lines.append(" [학번·성명 제외 본문 Unified Diff (A vs B)]")
        diff_lines = list(difflib.unified_diff(
            a["lines_no_id"], b["lines_no_id"],
            fromfile=a["filename"], tofile=b["filename"], n=1, lineterm="",
        ))
        if not diff_lines:
            lines.append("   (학번·성명 줄을 제외한 전체 본문이 100% 동일합니다.)")
        else:
            lines.extend("   " + d for d in diff_lines[:160])
            if len(diff_lines) > 160:
                lines.append(f"   ... ({len(diff_lines) - 160}줄 생략)")

        return "\n".join(lines)

    @staticmethod
    def save_csv(pairs, filepath):
        headers = [
            "판정", "유형", "파일A", "학번/성명A", "파일B", "학번/성명B",
            "본문100%일치", "수정부유사도(%)", "파라미터일치", "원본참고", "비고",
        ]
        with open(filepath, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for p in pairs:
                writer.writerow(safe_csv_row([
                    p["verdict"], p["category_label"],
                    p["file_a"], p["student_a"],
                    p["file_b"], p["student_b"],
                    "Y" if (p["exact_body"] or p["ws_norm_body"]) else "N",
                    p["edit_sim"], p["param_str"], p["origin_hint"], p["remarks"],
                ]))
