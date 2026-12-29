"""matplotlib 한글 폰트 설정."""
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 앞에 있을수록 먼저 씁니다. Windows·macOS·Linux 어디서 실행해도 한글이 깨지지 않게 설치된 것을 고릅니다.
KOREAN_FONT_CANDIDATES = (
    "Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "WenQuanYi Zen Hei",
)


def pick_korean_font() -> str | None:
    """설치된 한글 폰트 이름을 반환. 하나도 없으면 None."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in KOREAN_FONT_CANDIDATES:
        if name in installed:
            return name
    return None


def configure_matplotlib_fonts():
    """한글 폰트 및 마이너스 기호 깨짐 방지 설정"""
    name = pick_korean_font()
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
